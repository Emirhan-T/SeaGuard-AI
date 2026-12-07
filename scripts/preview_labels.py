"""Üç doğrulama görüntüsünde gerçek kutuları çizerek dönüşümü gözle kontrol et."""
import json
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['boat_ship', 'row_boat', 'paddle_board', 'buoy', 'swimmer', 'animal', 'float', 'other']
COLORS = ['#f97316', '#eab308', '#a855f7', '#22d3ee', '#22c55e', '#ec4899', '#ffffff', '#f87171']


def main():
    data = json.loads((ROOT / 'Data/lars_v1.0.0_annotations/val/panoptic_annotations.json').read_text())
    images = {im['id']: im for im in data['images']}
    eligible = [a for a in data['annotations']
                if (ROOT / 'datasets/lars_detection/labels/val' / (Path(images[a['image_id']]['file_name']).stem + '.txt')).exists()]
    selected = []
    for category in (15, 14, 11):
        candidates = [a for a in eligible if any(s['category_id'] == category for s in a['segments_info'])
                      and a['image_id'] not in selected]
        best = max(candidates, key=lambda a: max(s['area'] for s in a['segments_info'] if s['category_id'] == category))
        selected.append(best['image_id'])
    destination = ROOT / 'reports/label_preview'
    destination.mkdir(exist_ok=True, parents=True)
    (ROOT / 'reports/smoke_inputs').mkdir(exist_ok=True)
    for image_id in selected:
        info = images[image_id]
        source = ROOT / 'datasets/lars_detection/images/val' / info['file_name']
        image = Image.open(source).convert('RGB')
        image.save(ROOT / 'reports/smoke_inputs' / info['file_name'])
        draw = ImageDraw.Draw(image)
        label_path = ROOT / 'datasets/lars_detection/labels/val' / (Path(info['file_name']).stem + '.txt')
        for line in label_path.read_text().splitlines():
            c, cx, cy, w, h = map(float, line.split())
            c = int(c)
            x1, y1 = (cx - w / 2) * image.width, (cy - h / 2) * image.height
            x2, y2 = (cx + w / 2) * image.width, (cy + h / 2) * image.height
            draw.rectangle((x1, y1, x2, y2), outline=COLORS[c], width=3)
            draw.text((max(0, x1), max(0, y1 - 15)), CLASSES[c], fill=COLORS[c], stroke_width=1, stroke_fill='black')
        image.thumbnail((1000, 700))
        image.save(destination / info['file_name'])
        print(destination / info['file_name'])


if __name__ == '__main__':
    main()
