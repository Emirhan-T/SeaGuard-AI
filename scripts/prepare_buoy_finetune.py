"""Prepare LaRS buoy fine-tuning manifests and crops; never starts training."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def source_group(filename):
    stem = Path(filename).stem
    if stem.startswith('mastr'):
        return 'mastr_family'
    youtube = re.match(r'yt\d+', stem)
    return youtube.group() if youtube else stem.rsplit('_', 1)[0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def prepare(output):
    output = output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Output must be inside the repository.')
    if output.exists():
        raise FileExistsError('Use a new output directory; existing data is protected.')
    original = json.loads((ROOT / 'reports/data_manifest.json').read_text())['files']
    checkpoint = ROOT / 'runs/segmentation/lars_v1/best.pt'
    model_hash = digest(checkpoint)
    data = {}
    for split in ('train', 'val'):
        base = ROOT / 'Data/lars_v1.0.0_annotations' / split
        payload = json.loads((base / 'panoptic_annotations.json').read_text())
        assert digest(base / 'panoptic_annotations.json') == original[(base / 'panoptic_annotations.json').relative_to(ROOT).as_posix()]
        data[split] = {i['file_name']: {'image': i} for i in payload['images']}
        ids = {i['id']: i['file_name'] for i in payload['images']}
        for annotation in payload['annotations']:
            data[split][ids[annotation['image_id']]]['annotation'] = annotation
    groups = {s: {source_group(n) for n in data[s]} for s in data}
    shared = groups['train'] & groups['val']
    excluded = sorted(n for n in data['train'] if source_group(n) in shared)
    output.mkdir(parents=True)
    manifests = {}; previews = {}; all_hashes = {}
    for split in ('train', 'val'):
        samples = []; targets = []; preview_candidates = []
        for k, (name, entry) in enumerate(sorted(data[split].items())):
            if split == 'train' and name in excluded:
                continue
            image_path = ROOT / 'Data/lars_v1.0.0_images' / split / 'images' / name
            mask_path = ROOT / 'Data/lars_v1.0.0_annotations' / split / 'semantic_masks' / (Path(name).stem + '.png')
            paths = [image_path, mask_path]
            hashes = [digest(p) for p in paths]
            for path, sha in zip(paths, hashes):
                assert sha == original[path.relative_to(ROOT).as_posix()], f'Source modified: {path}'
            all_hashes[(split, name)] = hashes[0]
            with Image.open(image_path) as handle:
                image = handle.convert('RGB')
            with Image.open(mask_path) as handle:
                mask = handle.copy()
            assert image.size == mask.size
            assert set(np.unique(np.asarray(mask))).issubset({0, 1, 2, 255})
            info = {'parent_image': name, 'source_split': split, 'source_group': source_group(name),
                    'source_image_sha256': hashes[0], 'source_mask_sha256': hashes[1]}
            samples.append({**info, 'kind': 'full', 'image': image_path.relative_to(ROOT).as_posix(),
                            'mask': mask_path.relative_to(ROOT).as_posix()})
            buoys = [s for s in entry['annotation']['segments_info'] if s['category_id'] == 14 and not s['iscrowd']]
            targets.extend({**info, 'instance_id': s['id'], 'bbox': s['bbox'], 'area': s['area']} for s in buoys)
            eligible = sorted((s for s in buoys if min(s['bbox'][2:]) >= 16), key=lambda s: (-s['area'], s['id']))[:3]
            if eligible:
                panoptic_path = ROOT / 'Data/lars_v1.0.0_annotations' / split / 'panoptic_masks' / entry['annotation']['file_name']
                assert digest(panoptic_path) == original[panoptic_path.relative_to(ROOT).as_posix()]
                rgb = np.asarray(Image.open(panoptic_path).convert('RGB'), dtype=np.int32)
                instance_ids = rgb[:, :, 0] + 256 * rgb[:, :, 1] + 65536 * rgb[:, :, 2]
            for segment in eligible:
                x, y, w, h = segment['bbox']; side = max(64, math.ceil(max(w, h) * 4))
                cx, cy = x + w / 2, y + h / 2
                box = (max(0, math.floor(cx - side / 2)), max(0, math.floor(cy - side / 2)),
                       min(image.width, math.ceil(cx + side / 2)), min(image.height, math.ceil(cy + side / 2)))
                x1, y1, x2, y2 = box
                target = instance_ids == segment['id']
                assert int(target[y1:y2, x1:x2].sum()) == int(target.sum()) > 0
                assert np.all(np.asarray(mask)[target] == 0)
                crop_image, crop_mask = image.crop(box), mask.crop(box)
                identifier = f'{Path(name).stem}__buoy_{segment["id"]}'
                destinations = [output / split / 'images' / (identifier + '.png'), output / split / 'masks' / (identifier + '.png')]
                for destination, value in zip(destinations, [crop_image, crop_mask]):
                    destination.parent.mkdir(parents=True, exist_ok=True); value.save(destination)
                assert crop_image.size == crop_mask.size
                samples.append({**info, 'kind': 'buoy_crop', 'image': destinations[0].relative_to(ROOT).as_posix(),
                                'mask': destinations[1].relative_to(ROOT).as_posix(), 'crop_xyxy': box,
                                'instance_id': segment['id'], 'native_bbox': segment['bbox'],
                                'image_sha256': digest(destinations[0]), 'mask_sha256': digest(destinations[1])})
                # Pick previews before looking at model output; no inference is performed.
                preview_candidates.append((min(w, h), name, identifier, crop_image, crop_mask))
            if k % 200 == 0:
                print(split, k, '/', len(data[split]), 'checked', flush=True)
        manifest = {'schema_version': 1, 'path_base': 'repository root', 'split': split, 'samples': samples,
                    'buoy_targets': targets, 'note': 'Full frames and crops are related views, not independent observations.'}
        manifests[split] = manifest
        write_json(output / f'{split}_manifest.json', manifest)
        # Inspect a size-spread sample, rather than the same source's largest crops only.
        candidates = sorted(preview_candidates, key=lambda c: (c[0], c[1], c[2]))
        picks = sorted(set(round(i * (len(candidates) - 1) / min(23, len(candidates) - 1)) for i in range(min(24, len(candidates))))) if len(candidates) > 1 else list(range(len(candidates)))
        sheet = Image.new('RGB', (1200, math.ceil(len(picks) / 4) * 230), (20, 25, 30))
        from_palette = np.array([[235, 70, 70], [30, 135, 240], [175, 135, 230]], dtype=np.uint8)
        for j, index in enumerate(picks):
            _, name, identifier, image, mask = candidates[index]
            arr = np.asarray(image); labels = np.asarray(mask); colors = from_palette[np.minimum(labels, 2)]
            painted = ((arr * .6) + colors * .4).astype(np.uint8); painted[labels == 255] = [120, 120, 120]
            for col, preview in enumerate([image, Image.fromarray(painted)]):
                preview = preview.copy(); preview.thumbnail((145, 195)); sheet.paste(preview, ((j % 4) * 300 + col * 150, (j // 4) * 230 + 25))
            ImageDraw.Draw(sheet).text(((j % 4) * 300 + 3, (j // 4) * 230 + 5), name[:37], fill='white')
        sheet.save(output / f'{split}_preview.jpg')
        previews[split] = [candidates[i][2] for i in picks]
    train_groups = {s['source_group'] for s in manifests['train']['samples']}
    val_groups = {s['source_group'] for s in manifests['val']['samples']}
    assert not train_groups & val_groups
    assert not {v for (s, _), v in all_hashes.items() if s == 'train'} & {v for (s, _), v in all_hashes.items() if s == 'val'}
    sample_hashes = {s: {x.get('image_sha256', x['source_image_sha256']) for x in manifests[s]['samples']} for s in manifests}
    assert not sample_hashes['train'] & sample_hashes['val']
    assert digest(checkpoint) == model_hash
    summary = {'training_started': False, 'checkpoint_sha256_unchanged': model_hash,
               'selection': 'LaRS original train/val; exclude shared source-prefix families from train only; no MODD2 or hand-labelled demo data.',
               'source_group_policy': 'All mastr together; yt video number together; others filename minus final frame token. Conservative heuristic, not verified filming IDs.',
               'shared_groups_excluded_from_train': sorted(shared), 'excluded_train_images': excluded,
               'crop_policy': 'Non-crowd buoy shortest original side >=16px, top 3 by area per image; context square 4x longest bbox side (min64), clipped to image; no resizing or augmentation saved.',
               'counts': {s: dict(Counter(x['kind'] for x in manifests[s]['samples'])) for s in manifests},
               'buoy_instances_in_full_frames': {s: len(manifests[s]['buoy_targets']) for s in manifests},
               'preview_crop_ids': previews,
               'checks': {'source_hashes_match_training_manifest': True, 'same_group_cross_split': 0, 'exact_image_hash_cross_split': 0, 'all_pair_shapes_and_mask_ids_valid': True, 'crop_keeps_complete_target': True},
               'limitations': ['Validation was already used to select best.pt; not a fresh independent benchmark.', 'Filename grouping does not establish filming independence.', 'Crops add scale exposure, not new source diversity or new dark ribbed buoy appearances.', 'Semantic labels reused unchanged; visual spot checks are not complete expert annotation review.']}
    write_json(output / 'preparation_report.json', summary)
    write_json(output / 'sampling_recipe.json', {'status': 'proposal_for_future_trainer_not_executed', 'train_full_probability': .75, 'train_buoy_crop_probability': .25,
               'crop_sampling': 'uniform parent image, then uniform crop within that image; source_group remains leakage-only', 'validation': 'Evaluate original full val once; report focused crops separately, never combine as independent images.',
               'manifests_require_loader_support': False, 'no_training_command_run': True,
               'cli': {'crop_probability': .25, 'crop_sampling': 'parent_image'},
               'note': 'Old packages are immutable historical records. Actual trainer choices and analytic probabilities are recorded in each run config.'})
    print(json.dumps({k: summary[k] for k in ['training_started', 'counts', 'buoy_instances_in_full_frames', 'checks']}, indent=2), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/buoy_finetune_v1')
    args = parser.parse_args()
    prepare(args.output)
