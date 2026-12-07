"""Bir görüntü, görüntü klasörü veya videoda tespit yapıp sonuçları kaydeder."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs/matplotlib'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--model', default=str(ROOT / 'models/yolo11n.pt'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', default=960, type=int)
    parser.add_argument('--conf', default=0.25, type=float)
    parser.add_argument('--name', default='prediction')
    args = parser.parse_args()
    if not args.source.exists():
        parser.error(f'Kaynak bulunamadı: {args.source}')
    from ultralytics import YOLO
    model = YOLO(args.model)
    print('Model sınıfları:', model.names)
    names = model.names.values() if isinstance(model.names, dict) else model.names
    if 'swimmer' not in names:
        print('Bu modelde swimmer sınıfı yok; COCO person sınıfı LaRS swimmer etiketiyle aynı değildir.')
    count = 0
    for result in model.predict(source=str(args.source.resolve()), device=args.device,
                                imgsz=args.imgsz, conf=args.conf, stream=True,
                                save=True, save_txt=True, save_conf=True,
                                project=str(ROOT / 'runs/predict'), name=args.name,
                                exist_ok=False):
        count += 1
    print(f'İşlenen görüntü/kare: {count}')


if __name__ == '__main__':
    main()
