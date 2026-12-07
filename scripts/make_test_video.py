"""Tek kareyi tekrar ederek teknik test videosu üretir; gerçek hareket içermez."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from maritime.video import VideoWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/synthetic_test.mp4')
    args = parser.parse_args()
    source = ROOT/'reports/smoke_inputs/inhouse_seq_260_00029.jpg'
    if args.output.exists():
        parser.error('Mevcut video üzerine yazılmaz; yeni --output seç.')
    image = cv2.imread(str(source))
    if image is None:
        parser.error('Önce scripts/preview_labels.py çalıştırın.')
    image = cv2.resize(image,(960,540))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    writer = VideoWriter(args.output,960,540,12)
    try:
        for i in range(48):
            frame = image.copy() if 12 <= i < 36 else np.full_like(image,30)
            cv2.putText(frame,'SYNTHETIC TEST: repeated still, NOT real motion',(12,70),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,220,255),1,cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.close()
    metadata = {'synthetic_test':True,'source_still':str(source),'fps':12,'frames':48,
                'phases':'0-11 blank, 12-35 repeated still, 36-47 blank',
                'purpose':'Only video IO/tracker/alert integration. Not a tracking or detection accuracy benchmark.'}
    args.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
