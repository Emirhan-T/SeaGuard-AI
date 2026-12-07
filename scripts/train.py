"""CUDA üzerinde LaRS detection eğitimi; ilk aşama için küçük YOLO11 modeli."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs/matplotlib'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/lars_detection/data.yaml')
    parser.add_argument('--model', default=str(ROOT / 'models/yolo11n.pt'))
    parser.add_argument('--device', default='0', help='RTX: 0, Mac: mps, işlemci: cpu')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--fraction', type=float, default=1.0, help='Hızlı eğitim kontrolü için örn. 0.02; asıl eğitimde 1.0')
    parser.add_argument('--name', default='lars_yolo11n')
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error('--fraction 0 ile 1 arasında olmalı (1 dahil).')
    if not args.data.is_file():
        parser.error('Önce scripts/prepare_lars.py çalıştırılmalı.')
    from ultralytics import YOLO
    YOLO(args.model).train(data=str(args.data.resolve()), device=args.device,
                          epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                          project=str(ROOT / 'runs/train'), name=args.name,
                          workers=0, seed=42, patience=12, cache=False, exist_ok=False,
                          fraction=args.fraction)


if __name__ == '__main__':
    main()  # Windows multiprocessing için giriş koruması.
