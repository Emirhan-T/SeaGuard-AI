"""Tüm LaRS semantic maskelerini, boyutlarını ve piksel ID'lerini doğrular."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from PIL import Image
import numpy as np
from maritime.seg_data import LaRSSegmentation


def main():
    report={'classes':{'0':'obstacle','1':'water','2':'sky','255':'ignore'},'splits':{},
            'policy':'Original semantic train/val, including crowd frames. Ignore=255. No test labels used.'}
    for split in ('train','val'):
        dataset=LaRSSegmentation(ROOT/'Data',split)
        counts=np.zeros(256,dtype=np.int64)
        for mask_path,image_path in dataset.pairs:
            with Image.open(mask_path) as mask,Image.open(image_path) as image:
                if mask.size!=image.size or mask.mode!='L':
                    raise ValueError(f'Geçersiz boyut/maske: {mask_path}')
                histogram=np.bincount(np.asarray(mask).reshape(-1),minlength=256)
                if any(histogram[i] for i in range(256) if i not in (0,1,2,255)):
                    raise ValueError(f'Geçersiz piksel ID: {mask_path}')
                counts+=histogram
        report['splits'][split]={'images':len(dataset),'pixels':{str(i):int(counts[i]) for i in (0,1,2,255)}}
        print(split,len(dataset),'maske/görüntü doğrulandı.',flush=True)
    (ROOT/'reports/segmentation_audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
