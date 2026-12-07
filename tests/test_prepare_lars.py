"""Etiket koordinatları ve veri kaybını önleyen davranışlar için kontroller."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import json

spec = importlib.util.spec_from_file_location('prepare', Path(__file__).resolve().parents[1] / 'scripts/prepare_lars.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class ConversionTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(prepare.yolo_box([10, 20, 40, 20], 100, 100), (0.3, 0.3, 0.4, 0.2))

    def test_boundary_box(self):
        self.assertEqual(prepare.yolo_box([0, 0, 100, 50], 100, 50), (0.5, 0.5, 1, 1))

    def test_invalid_boxes_rejected(self):
        for box in ([0, 0, 0, 1], [-1, 0, 2, 2], [99, 0, 2, 1]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                prepare.yolo_box(box, 100, 100)

    def test_existing_output_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                prepare.prepare(Path('unused'), Path(tmp))

    def test_cross_split_duplicate_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ('train', 'val'):
                images = root / 'lars_v1.0.0_images' / split / 'images'
                images.mkdir(parents=True)
                (images / 'sample.jpg').write_bytes(b'identical image data')
                annotations = root / 'lars_v1.0.0_annotations' / split
                annotations.mkdir(parents=True)
                payload = {'categories': [{'id': c, 'isthing': 1} for c in prepare.CATEGORIES],
                           'images': [{'id': 1, 'file_name': 'sample.jpg', 'width': 100, 'height': 100}],
                           'annotations': [{'image_id': 1, 'segments_info': []}]}
                (annotations / 'panoptic_annotations.json').write_text(json.dumps(payload))
            output = root / 'output'
            with self.assertRaisesRegex(ValueError, 'Kümeler arası'):
                prepare.prepare(root, output)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
