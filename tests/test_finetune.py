import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from maritime.manifest_data import ManifestSegmentation, QuotaSampler, balanced_sampler, sampling_weights, sampling_distribution, sha256, validate_split_separation
from maritime.segmentation import MarineSegNet, ARCHITECTURE, CLASSES, load_checkpoint

spec = importlib.util.spec_from_file_location('finetune', Path(__file__).resolve().parents[1] / 'scripts/finetune_segmentation.py')
finetune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finetune)


class FineTuneTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.records = {}
        for split, kinds in [('train', [('full', 'a'), ('full', 'b'), ('buoy_crop', 'a'), ('buoy_crop', 'a'), ('buoy_crop', 'b')]),
                             ('val', [('full', 'v'), ('buoy_crop', 'v')])]:
            records = []
            for i, (kind, group) in enumerate(kinds):
                image = self.root / f'{split}_{i}.png'
                mask = self.root / f'{split}_{i}_mask.png'
                Image.new('RGB', (24, 16), (20 + i * 20, 40 if split == 'train' else 200, 80)).save(image)
                Image.new('L', (24, 16), 0).save(mask)
                row = {'source_split': split, 'kind': kind, 'source_group': group, 'parent_image': f'{split}_parent_{i}',
                       'image': image.name, 'mask': mask.name, 'source_image_sha256': sha256(image), 'source_mask_sha256': sha256(mask)}
                if kind == 'buoy_crop':
                    row.update(image_sha256=sha256(image), mask_sha256=sha256(mask))
                records.append(row)
            self.records[split] = records
            self.write_manifest(split)
        self.model_path = self.root / 'parent.pt'
        torch.save({'architecture': ARCHITECTURE, 'classes': CLASSES, 'base_channels': 4,
                    'input_size': [16, 24], 'integration_only': False, 'epoch': 37,
                    'model_state': MarineSegNet(4).state_dict()}, self.model_path)

    def write_manifest(self, split):
        (self.root / f'{split}_manifest.json').write_text(json.dumps({'schema_version': 1, 'path_base': 'repository root',
            'split': split, 'samples': self.records[split]}))

    def dataset(self, split, **kwargs):
        return ManifestSegmentation(self.root / f'{split}_manifest.json', split, (16, 24), root=self.root, **kwargs)

    def test_legacy_sampling_can_reproduce_previous_experiment(self):
        data = self.dataset('train')
        sampler = balanced_sampler(data, 42, .5, 'legacy_source_group')
        self.assertTrue(torch.allclose(sampler.weights, torch.tensor([.25, .25, .125, .125, .25], dtype=torch.double)))
        self.assertEqual(list(sampler), list(balanced_sampler(data, 42, .5, 'legacy_source_group')))

    def test_coarse_leakage_group_no_longer_collapses_distinct_parent_images(self):
        data = self.dataset('train')
        weights = sampling_weights(data)
        self.assertTrue(torch.allclose(weights, torch.tensor([.375, .375, 1/12, 1/12, 1/12], dtype=torch.double)))
        # Combining separate images into one conservative leakage family cannot change their weights.
        for r in data.records:
            r['source_group'] = 'all_one_family'
        self.assertTrue(torch.equal(weights, sampling_weights(data)))
        report = sampling_distribution(data, weights)
        self.assertAlmostEqual(report['expected_kind_probabilities']['full'], .75)
        self.assertAlmostEqual(report['expected_kind_probabilities']['buoy_crop'], .25)

    def test_multiple_crops_from_one_parent_share_one_parent_probability(self):
        data = self.dataset('train')
        data.records[3]['parent_image'] = data.records[2]['parent_image']
        weights = sampling_weights(data, .25)
        self.assertTrue(torch.allclose(weights, torch.tensor([.375, .375, .0625, .0625, .125], dtype=torch.double)))
        self.assertEqual(list(balanced_sampler(data, 42)), list(balanced_sampler(data, 42)))

    def test_invalid_sampling_policy_or_fraction_is_rejected(self):
        data = self.dataset('train')
        for fraction in [0, 1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                sampling_weights(data, fraction)
        with self.assertRaises(ValueError):
            sampling_weights(data, .25, 'unrecognised')

    def quota_fixture(self):
        data = self.dataset('train')
        for i in (0, 2, 3):
            data.records[i]['parent_image'] = 'hard_parent'
        plan = {'schema_version': 1, 'train_manifest_sha256': data.manifest_sha256,
                'hard_parent_images': ['hard_parent'],
                'pool_probabilities': {'base_full': .2, 'base_crop': .2, 'hard_full': .4, 'hard_crop': .2}}
        return data, plan

    def test_quota_sampler_guarantees_pool_counts_and_hard_exposure(self):
        data, plan = self.quota_fixture()
        a, b = QuotaSampler(data, plan, 42), QuotaSampler(data, plan, 42)
        self.assertAlmostEqual(float(a.weights.sum()), 1.)
        for _ in range(8):
            draws = list(a)
            self.assertEqual(draws, list(b))
            self.assertEqual(len(draws), len(data))
            self.assertEqual(draws.count(0), 2)
            self.assertEqual(draws.count(1), 1)
            self.assertEqual(draws.count(4), 1)
            self.assertEqual(sum(draws.count(i) for i in (2, 3)), 1)

    def test_quota_plan_rejects_stale_manifest_unknown_parents_and_missing_views(self):
        data, plan = self.quota_fixture()
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            QuotaSampler(data, {**plan, 'train_manifest_sha256': 'stale'}, 42)
        with self.assertRaisesRegex(ValueError, 'Unknown hard parent'):
            QuotaSampler(data, {**plan, 'hard_parent_images': ['unknown']}, 42)
        data.records[2]['parent_image'] = 'base'
        data.records[3]['parent_image'] = 'base'
        with self.assertRaises(ValueError):
            QuotaSampler(data, plan, 42)

    def test_tampered_file_rejected(self):
        Image.new('RGB', (24, 16), 'white').save(self.root / self.records['train'][0]['image'])
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.dataset('train')

    def test_group_and_parent_content_leakage_are_both_rejected(self):
        train, val = self.dataset('train'), self.dataset('val')
        validate_split_separation(train, val)
        val.records[0]['source_group'] = 'a'
        with self.assertRaisesRegex(ValueError, 'group leakage'):
            validate_split_separation(train, val)
        val.records[0]['source_group'] = 'v'
        val.records[0]['source_image_sha256'] = train.records[0]['source_image_sha256']
        with self.assertRaisesRegex(ValueError, 'content leakage'):
            validate_split_separation(train, val)

    def test_validation_views_remain_separate_and_unaugmented(self):
        full, crops = self.dataset('val', kind='full'), self.dataset('val', kind='buoy_crop')
        self.assertEqual([r['kind'] for r in full.records], ['full'])
        self.assertEqual([r['kind'] for r in crops.records], ['buoy_crop'])
        with self.assertRaises(ValueError):
            self.dataset('val', augment=True)
        image, mask = full[0]
        self.assertEqual(tuple(image.shape), (3, 16, 24))
        self.assertEqual(set(mask.unique().tolist()), {0})

    def test_path_escape_and_mislabeled_split_rejected(self):
        self.records['train'][0]['image'] = '../escape.png'
        self.write_manifest('train')
        with self.assertRaisesRegex(ValueError, 'Invalid package path'):
            self.dataset('train')
        with self.assertRaises(ValueError):
            ManifestSegmentation(self.root / 'val_manifest.json', 'train', (16, 24), root=self.root)

    def test_dry_run_loads_parent_architecture_without_optimizer_or_weight_updates(self):
        args = finetune.parser().parse_args(['--package', str(self.root), '--model', str(self.model_path),
            '--output', str(self.root / 'check'), '--device', 'cpu', '--dry-run'])
        model, parent = load_checkpoint(self.model_path)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        def dataset(manifest, split, size, **kwargs):
            return ManifestSegmentation(manifest, split, size, root=self.root, **kwargs)
        with patch.object(finetune, 'ManifestSegmentation', side_effect=dataset), \
             patch.object(finetune, 'load_checkpoint', return_value=(model, parent)), \
             patch.object(finetune.torch.optim, 'AdamW', side_effect=AssertionError('Dry run must not create optimizer')):
            report = finetune.run(args)
        self.assertFalse(report['training_started'])
        self.assertEqual(report['optimizer_steps'], 0)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
        self.assertFalse(list(args.output.glob('*.pt')))
        self.assertFalse((args.output / 'history.jsonl').exists())
        self.assertEqual(report['config']['base_channels'], 4)
        self.assertEqual(report['config']['input_size'], [16, 24])
        with self.assertRaises(FileExistsError):
            finetune.run(args)

    def test_smoke_checkpoint_is_rejected_before_output_creation(self):
        checkpoint = torch.load(self.model_path, weights_only=True)
        checkpoint['integration_only'] = True
        torch.save(checkpoint, self.model_path)
        args = finetune.parser().parse_args(['--model', str(self.model_path), '--output', str(self.root / 'rejected'), '--dry-run'])
        with self.assertRaisesRegex(ValueError, 'full-training checkpoint'):
            finetune.run(args)
        self.assertFalse(args.output.exists())


if __name__ == '__main__':
    unittest.main()
