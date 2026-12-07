"""LaRS panoptic JSON kutularını YOLO detection biçimine dönüştürür.

Orijinal train/val ayrımı korunur. Test için etiket uydurulmaz.
Yalnızca standart Python kütüphanesi gerektirir.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {11: 'boat_ship', 12: 'row_boat', 13: 'paddle_board',
              14: 'buoy', 15: 'swimmer', 16: 'animal', 17: 'float', 19: 'other'}
CLASS_IDS = {category: index for index, category in enumerate(CATEGORIES)}


def yolo_box(bbox, width, height):
    """COCO x,y,w,h -> normalize merkez x,y,w,h; bozuk kutuyu reddet."""
    x, y, w, h = bbox
    if not (width > 0 and height > 0 and w > 0 and h > 0
            and x >= 0 and y >= 0 and x + w <= width and y + h <= height):
        raise ValueError(f'Geçersiz kutu: {bbox}, görüntü: {width}x{height}')
    return ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)


def prepare(data_root, output):
    if output.exists():
        raise FileExistsError(f'{output} zaten var. Üzerine yazılmadı; yeni --output seç.')
    prepared = {}
    seen_hashes = {}
    summaries = {}
    for split in ('train', 'val'):
        annotations = data_root / 'lars_v1.0.0_annotations' / split / 'panoptic_annotations.json'
        data = json.loads(annotations.read_text())
        images = {im['id']: im for im in data['images']}
        if len(images) != len(data['images']):
            raise ValueError('Yinelenen image ID')
        instance_categories = {c['id'] for c in data['categories'] if c['isthing']}
        if instance_categories != set(CATEGORIES):
            raise ValueError(f'Beklenmeyen nesne sınıfları: {instance_categories}')
        counts, small, image_counts = Counter(), Counter(), Counter()
        records, annotated_ids, names = [], set(), set()
        empty = 0
        excluded_crowd = []
        for annotation in data['annotations']:
            image_id = annotation['image_id']
            if image_id in annotated_ids:
                raise ValueError(f'Yinelenen annotation: {image_id}')
            annotated_ids.add(image_id)
            image = images[image_id]
            name = image['file_name']
            if Path(name).name != name or name in names:
                raise ValueError(f'Geçersiz veya yinelenen dosya adı: {name}')
            names.add(name)
            source = data_root / 'lars_v1.0.0_images' / split / 'images' / name
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest in seen_hashes and seen_hashes[digest][0] != split:
                raise ValueError(f'Kümeler arası aynı görüntü: {source}, {seen_hashes[digest]}')
            seen_hashes[digest] = (split, name)
            if any(s.get('iscrowd', 0) and s['category_id'] in CLASS_IDS
                   for s in annotation['segments_info']):
                # Crowd tek nesne değildir. Etiketi atıp görüntüyü bırakmak
                # görünür nesneleri yanlışlıkla arka plan yapardı.
                excluded_crowd.append(name)
                continue
            lines, present = [], set()
            for segment in annotation['segments_info']:
                category = segment['category_id']
                if category not in CLASS_IDS:
                    continue  # Su, gökyüzü ve statik bölgeler nesne sınıfı değildir.
                if segment.get('iscrowd', 0):
                    raise ValueError(f'Crowd etiketi için özel işlem gerekli: {name}')
                box = yolo_box(segment['bbox'], image['width'], image['height'])
                lines.append(f'{CLASS_IDS[category]} ' + ' '.join(f'{v:.8f}' for v in box))
                label = CATEGORIES[category]
                counts[label] += 1
                present.add(label)
                if segment['bbox'][2] < 16 or segment['bbox'][3] < 16:
                    small[label] += 1
            image_counts.update(present)
            empty += not lines
            records.append((source, name, lines))
        if annotated_ids != set(images):
            raise ValueError(f'{split}: bazı görüntülerin annotation kaydı yok')
        prepared[split] = records
        summaries[split] = {'source_images': len(images), 'images': len(records), 'empty_images': empty,
                            'excluded_crowd_images': excluded_crowd,
                            'instances': dict(counts), 'images_per_class': dict(image_counts),
                            'boxes_with_side_under_16px': dict(small)}
    # Tüm girdiler doğrulandıktan sonra yeni çıktı klasörü oluşturulur.
    for split, records in prepared.items():
        image_dir = output / 'images' / split
        label_dir = output / 'labels' / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for source, name, lines in records:
            shutil.copy2(source, image_dir / name)
            (label_dir / (Path(name).stem + '.txt')).write_text(
                '\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    config = ('# prepare_lars.py tarafından üretildi; diğer bilgisayarda yeniden üretin.\n'
              f'path: {json.dumps(str(output.resolve()), ensure_ascii=False)}\n'
              'train: images/train\nval: images/val\nnames:\n')
    config += ''.join(f'  {i}: {name}\n' for i, name in enumerate(CATEGORIES.values()))
    (output / 'data.yaml').write_text(config, encoding='utf-8')
    report = {'classes': list(CATEGORIES.values()), 'splits': summaries,
              'cross_split_identical_images': 0,
              'split_policy': 'Official train/val membership preserved, crowd frames excluded entirely. Custom filtered detection evaluation, not official LaRS benchmark. SHA256 checked; same-source scene independence not asserted.',
              'test': 'Images available, detection ground truth unavailable locally. Not exported as negative labels.'}
    reports = ROOT / 'reports'
    reports.mkdir(exist_ok=True)
    (reports / 'data_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'YOLO veri ayarı: {output / "data.yaml"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'Data')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets' / 'lars_detection')
    args = parser.parse_args()
    prepare(args.data_root.resolve(), args.output.resolve())
