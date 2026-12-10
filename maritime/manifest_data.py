"""Verified datasets; leakage groups are separate from sampling units."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import WeightedRandomSampler, Sampler

from maritime.seg_data import LaRSSegmentation

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class ManifestSegmentation(LaRSSegmentation):
    """Uses the same pair loading/augmentation as the original LaRS dataset."""

    def __init__(self, manifest, split, size, *, kind=None, augment=False, root=ROOT):
        self.manifest = Path(manifest)
        self.manifest_sha256 = sha256(self.manifest)
        payload = json.loads(self.manifest.read_text(encoding='utf-8'))
        if payload.get('schema_version') != 1 or payload.get('split') != split:
            raise ValueError('Manifest schema/split mismatch.')
        if payload.get('path_base') != 'repository root':
            raise ValueError('Manifest paths must be relative to repository root.')
        if split not in ('train', 'val') or (augment and split != 'train'):
            raise ValueError('Invalid split/augmentation combination.')
        if min(size) < 8 or any(v % 8 for v in size):
            raise ValueError('Input dimensions must be positive multiples of eight.')
        root = Path(root).resolve()
        self.records, self.pairs = [], []
        seen = set()
        for record in payload['samples']:
            if record.get('source_split') != split or record.get('kind') not in ('full', 'buoy_crop'):
                raise ValueError('Invalid sample split or kind.')
            if not record.get('source_group') or not record.get('parent_image'):
                raise ValueError('Missing source provenance.')
            if kind is not None and record['kind'] != kind:
                continue
            paths = []
            for key in ('image', 'mask'):
                relative = Path(record[key])
                path = (root / relative).resolve()
                if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f'Invalid package path: {record[key]}')
                expected = record.get(f'{key}_sha256') if record['kind'] == 'buoy_crop' else record.get(f'source_{key}_sha256')
                if not expected or sha256(path) != expected:
                    raise ValueError(f'Package file hash mismatch: {record[key]}')
                paths.append(path)
            if paths[0] in seen:
                raise ValueError('Repeated sample image path in manifest.')
            seen.add(paths[0])
            self.records.append(record)
            self.pairs.append((paths[1], paths[0]))
        if not self.records:
            raise ValueError('Manifest selection is empty.')
        self.size, self.augment = tuple(size), augment


def validate_split_separation(train, *validation):
    records = [r for dataset in validation for r in dataset.records]
    if {r['source_group'] for r in train.records} & {r['source_group'] for r in records}:
        raise ValueError('Source group leakage between train and validation.')
    # Check both parent files and actual cropped/full sample content.
    for source in (True, False):
        def hashes(items):
            return {r['source_image_sha256'] if source or r['kind'] == 'full' else r['image_sha256'] for r in items}
        if hashes(train.records) & hashes(records):
            raise ValueError('Image content leakage between train and validation.')


def sampling_weights(dataset, crop_probability=0.25, crop_sampling='parent_image'):
    if not 0 < crop_probability < 1:
        raise ValueError('Crop probability must be between zero and one.')
    full_count = sum(r['kind'] == 'full' for r in dataset.records)
    if crop_sampling not in ('parent_image', 'legacy_source_group'):
        raise ValueError('Unknown crop sampling policy.')
    key = 'parent_image' if crop_sampling == 'parent_image' else 'source_group'
    groups = Counter(r[key] for r in dataset.records if r['kind'] == 'buoy_crop')
    if not full_count or not groups:
        raise ValueError('Balanced training requires both full frames and crops.')
    weights = [(1 - crop_probability) / full_count if r['kind'] == 'full'
               else crop_probability / (len(groups) * groups[r[key]]) for r in dataset.records]
    return torch.tensor(weights, dtype=torch.double)


def sampling_distribution(dataset, weights):
    """Analytic draw probabilities; describes weighting, not model improvement."""
    total = float(weights.sum())
    kinds = Counter(); source_probabilities = {}
    for record, weight in zip(dataset.records, weights.tolist()):
        probability = weight / total
        kinds[record['kind']] += probability
        group = source_probabilities.setdefault(record['source_group'], {'full': 0., 'buoy_crop': 0., 'crop_count': 0})
        group[record['kind']] += probability
        group['crop_count'] += int(record['kind'] == 'buoy_crop')
    return {'expected_kind_probabilities': dict(kinds), 'source_groups': source_probabilities,
            'note': 'source_group is retained for leakage guards and reporting, not used as a sampling unit in parent_image mode.'}


def balanced_sampler(dataset, seed, crop_probability=0.25, crop_sampling='parent_image'):
    weights = sampling_weights(dataset, crop_probability, crop_sampling)
    return WeightedRandomSampler(weights, len(weights),
                                 replacement=True, generator=torch.Generator().manual_seed(seed))


class QuotaSampler(Sampler):
    """Fixed pool quotas and balanced parent exposure, shuffled each epoch."""

    def __init__(self, dataset, plan, seed):
        if plan.get('schema_version') != 1 or plan.get('train_manifest_sha256') != dataset.manifest_sha256:
            raise ValueError('Sampling plan schema or manifest hash mismatch.')
        hard = plan.get('hard_parent_images', [])
        if not hard or len(set(hard)) != len(hard):
            raise ValueError('Hard parents must be nonempty and unique.')
        hard = set(hard)
        present = {r['parent_image'] for r in dataset.records}
        if not hard <= present:
            raise ValueError('Unknown hard parent.')
        keys = ('base_full', 'base_crop', 'hard_full', 'hard_crop')
        shares = plan.get('pool_probabilities', {})
        if set(shares) != set(keys) or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in shares.values()) or not math.isclose(sum(shares.values()), 1., abs_tol=1e-9):
            raise ValueError('Invalid sampling pool probabilities.')
        self.units = {k: {} for k in keys}
        for i, r in enumerate(dataset.records):
            key = ('hard_' if r['parent_image'] in hard else 'base_') + ('full' if r['kind']=='full' else 'crop')
            self.units[key].setdefault(r['parent_image'], []).append(i)
        if any(not units for units in self.units.values()):
            raise ValueError('Every sampling pool must be nonempty.')
        if set(self.units['hard_full']) != hard or set(self.units['hard_crop']) != hard:
            raise ValueError('Every hard parent requires full and crop views.')
        self.count = len(dataset)
        exact = {k: shares[k]*self.count for k in keys}
        self.quotas = {k: math.floor(exact[k]) for k in keys}
        for k in sorted(keys, key=lambda k: -(exact[k]-self.quotas[k]))[:self.count-sum(self.quotas.values())]:
            self.quotas[k] += 1
        if any(self.quotas[k] < len(self.units[k]) for k in ('hard_full', 'hard_crop')):
            raise ValueError('Hard quotas must cover every hard parent each epoch.')
        self.weights = torch.zeros(self.count, dtype=torch.double)
        for key, units in self.units.items():
            for indices in units.values():
                self.weights[indices] = self.quotas[key]/self.count/len(units)/len(indices)
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.count

    def __iter__(self):
        selected = []
        for key, units in self.units.items():
            parents = list(units.values()); remaining = self.quotas[key]
            while remaining:
                # Each complete cycle sees every parent once before repeating.
                order = torch.randperm(len(parents), generator=self.generator).tolist()[:remaining]
                for j in order:
                    indices = parents[j]
                    selected.append(indices[int(torch.randint(len(indices), (1,), generator=self.generator))])
                remaining -= len(order)
        order = torch.randperm(len(selected), generator=self.generator).tolist()
        return iter([selected[j] for j in order])
