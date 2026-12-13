"""Rank existing V3-train buoy/float/other labels by water confusion.

This is an error-analysis aid, not a training-data selector. It uses the
original LaRS checkpoint on full frames and panoptic instance masks; it never
updates model weights or admits samples to any manifest.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from maritime.segmentation import choose_device, load_checkpoint
from maritime.seg_inference import overlay, predict_probabilities

NAMES = {14: 'buoy', 17: 'float', 19: 'other'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT/'runs/segmentation/lars_v1/best.pt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new output directory; existing analysis is preserved.')

    manifest_path = ROOT/'datasets/buoy_finetune_v3/train_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    allowed = {Path(r['parent_image']).name: r for r in manifest['samples'] if r['kind'] == 'full'}
    panoptic_path = ROOT/'Data/lars_v1.0.0_annotations/train/panoptic_annotations.json'
    panoptic = json.loads(panoptic_path.read_text(encoding='utf-8'))
    by_name = {row['file_name']: row for row in panoptic['annotations']}
    candidates = []
    for filename, source in sorted(allowed.items()):
        annotation = by_name.get(filename.replace('.jpg', '.png'))
        if annotation is None:
            continue
        image_path = ROOT/source['image']
        panoptic_mask_path = ROOT/'Data/lars_v1.0.0_annotations/train/panoptic_masks'/annotation['file_name']
        for segment in annotation['segments_info']:
            x, y, w, h = map(int, segment['bbox'])
            if (segment['category_id'] not in NAMES or segment.get('iscrowd')
                    or min(w, h) < 40 or max(w, h) < 80):
                continue
            candidates.append({
                'id': f'{Path(filename).stem}__{segment["id"]}',
                'parent_image': filename, 'source_group': source['source_group'],
                'category_id': segment['category_id'], 'category': NAMES[segment['category_id']],
                'instance_id': segment['id'], 'bbox_xywh': [x, y, w, h],
                'source_image': source['image'],
                'semantic_mask': source['mask'],
                'panoptic_mask': panoptic_mask_path.relative_to(ROOT).as_posix(),
                'source_image_sha256': source['source_image_sha256'],
            })
    if len(candidates) != 86:
        raise ValueError(f'Frozen candidate definition expected 86 records; found {len(candidates)}')

    device = choose_device(args.device)
    model_before = sha256(args.model)
    model, checkpoint = load_checkpoint(args.model, device)
    predictions = {}
    rows = []
    for index, record in enumerate(candidates, 1):
        image_path = ROOT/record['source_image']
        image = Image.open(image_path).convert('RGB')
        if record['parent_image'] not in predictions:
            probabilities = predict_probabilities(model, image, checkpoint['input_size'], device)
            predictions[record['parent_image']] = probabilities.argmax(0).astype(np.uint8)
        prediction = predictions[record['parent_image']]
        pan_rgb = np.asarray(Image.open(ROOT/record['panoptic_mask']).convert('RGB'), dtype=np.int32)
        instance_ids = pan_rgb[:, :, 0] + 256*pan_rgb[:, :, 1] + 65536*pan_rgb[:, :, 2]
        target = instance_ids == record['instance_id']
        if not target.any():
            raise ValueError(f'Empty panoptic instance mask: {record["id"]}')
        semantic = np.asarray(Image.open(ROOT/record['semantic_mask']).convert('L'))
        missed = target & (prediction == 1)
        x, y, w, h = record['bbox_xywh']
        pad = round(max(w, h)*.35)
        x0, y0 = max(0, x-pad), max(0, y-pad)
        x1, y1 = min(image.width, x+w+pad), min(image.height, y+h+pad)
        roi = np.zeros(semantic.shape, dtype=bool)
        roi[y0:y1, x0:x1] = True
        # Exclude the complete target box, not only the instance pixels, so
        # its interior reflections do not contaminate the adjacent-water rate.
        roi[y:y+h, x:x+w] = False
        reviewed_water = roi & (semantic == 1)
        water_false = reviewed_water & (prediction == 0)
        count_body = int(target.sum())
        count_water = int(reviewed_water.sum())
        row = {
            **record,
            'body_pixels': count_body,
            'body_predicted_water_pixels': int(missed.sum()),
            'body_missed_as_water_percent': 100*float(missed.sum())/count_body,
            'reviewed_local_water_pixels': count_water,
            'reviewed_local_water_predicted_obstacle_pixels': int(water_false.sum()),
            'reviewed_local_water_false_obstacle_percent': 100*float(water_false.sum())/count_water if count_water else None,
            'context_roi_xyxy': [x0, y0, x1, y1],
        }
        rows.append(row)
        if index % 20 == 0:
            print(f'Analyzed {index}/{len(candidates)} candidate instances', flush=True)

    rows.sort(key=lambda row: (row['body_missed_as_water_percent'],
                               row['reviewed_local_water_false_obstacle_percent'] or 0), reverse=True)
    args.output.mkdir(parents=True)
    (args.output/'candidates.json').write_text(json.dumps({
        'model_sha256': model_before, 'checkpoint_epoch': checkpoint['epoch'],
        'train_manifest_sha256': sha256(manifest_path), 'device': device,
        'candidate_definition': 'V3 train parents only; LaRS panoptic categories 14/17/19; non-crowd; short bbox side >=40 and long side >=80; 86 instances.',
        'method': 'Original full-frame prediction. Body denominator is the exact panoptic instance mask; missed-as-water counts only predicted class 1. Local water is semantic water in the bbox plus 35% context, outside the target instance. This shortlist is exploratory, not an independent benchmark.',
        'training_started': False, 'optimizer_created': False, 'rows': rows,
    }, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

    panel_dir = args.output/'panels'
    panel_dir.mkdir()
    chosen = []
    seen = set()
    for row in rows:
        if row['id'] in seen:
            continue
        seen.add(row['id'])
        if len(chosen) < 24 or (row['category_id'] == 14 and not row['source_group'].startswith('mastr')):
            chosen.append(row)
    # Render only the ranked and cross-family buoy review set.
    for row in chosen:
        image = Image.open(ROOT/row['source_image']).convert('RGB')
        x0, y0, x1, y1 = row['context_roi_xyxy']
        crop = image.crop((x0, y0, x1, y1))
        prediction = predictions[row['parent_image']][y0:y1, x0:x1]
        pan_rgb = np.asarray(Image.open(ROOT/row['panoptic_mask']).convert('RGB'), dtype=np.int32)
        ids = pan_rgb[:, :, 0] + 256*pan_rgb[:, :, 1] + 65536*pan_rgb[:, :, 2]
        body = ids[y0:y1, x0:x1] == row['instance_id']
        gt_view = np.full(body.shape, 2, dtype=np.uint8)
        gt_view[np.asarray(Image.open(ROOT/row['semantic_mask']).convert('L'))[y0:y1, x0:x1] == 1] = 1
        gt_view[body] = 0
        gt_overlay = overlay(crop, gt_view, .42)
        pred_overlay = overlay(crop, prediction, .42)
        panel = Image.new('RGB', (900, 390), '#17212b')
        draw = ImageDraw.Draw(panel)
        draw.text((6, 5), f'{row["id"]} | {row["category"]} | body water {row["body_missed_as_water_percent"]:.1f}% | local water FP {row["reviewed_local_water_false_obstacle_percent"] if row["reviewed_local_water_false_obstacle_percent"] is not None else 0:.1f}%', fill='white')
        for x, view, label in ((0, crop, 'SOURCE'), (300, gt_overlay, 'INSTANCE GT'), (600, pred_overlay, 'MODEL')):
            view.thumbnail((295, 340))
            panel.paste(view, (x+(300-view.width)//2, 35))
            draw.text((x+5, 365), label, fill='white')
        panel.save(panel_dir/f'{row["id"]}.jpg', quality=92)
    if sha256(args.model) != model_before:
        raise AssertionError('Model checkpoint changed during read-only inference.')
    print(f'Wrote {len(rows)} records; review panels={len(chosen)}; model unchanged.', flush=True)


if __name__ == '__main__':
    main()
