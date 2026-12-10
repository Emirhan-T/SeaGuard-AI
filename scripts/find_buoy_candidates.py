"""Find existing dark maritime object candidates for HUMAN review; no training."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/data_audit/dark_buoys_01')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    allowed = {r['parent_image'] for r in json.loads((ROOT/'datasets/buoy_finetune_v1/train_manifest.json').read_text())['samples']}
    candidates = []
    names = {14: 'buoy', 17: 'float', 19: 'other'}
    for split in ('train', 'val'):
        base = ROOT/'Data/lars_v1.0.0_annotations'/split
        data = json.loads((base/'panoptic_annotations.json').read_text())
        images = {i['id']: i for i in data['images']}
        for index, ann in enumerate(data['annotations']):
            segments = [s for s in ann['segments_info'] if s['category_id'] in names and not s.get('iscrowd')
                        and min(s['bbox'][2:]) >= 8 and .8 <= s['bbox'][3]/s['bbox'][2] <= 4]
            if not segments:
                continue
            info = images[ann['image_id']]
            path = ROOT/'Data/lars_v1.0.0_images'/split/'images'/info['file_name']
            image = Image.open(path).convert('RGB')
            rgb = np.asarray(Image.open(base/'panoptic_masks'/ann['file_name']).convert('RGB'), dtype=np.int32)
            ids = rgb[:, :, 0] + rgb[:, :, 1]*256 + rgb[:, :, 2]*65536
            for s in segments:
                x, y, w, h = map(int, s['bbox'])
                pixels = np.asarray(image.crop((x, y, x+w, y+h)))[ids[y:y+h, x:x+w] == s['id']]
                if not len(pixels):
                    continue
                value = float(np.median(pixels.max(axis=1)))
                if value > 140:
                    continue
                identifier = f'{split}_{Path(info["file_name"]).stem}_{s["id"]}'
                crop = image.crop((max(0,x-5), max(0,y-5), min(image.width,x+w+5), min(image.height,y+h+5)))
                (out/'crops').mkdir(exist_ok=True)
                crop.save(out/'crops'/f'{identifier}.png')
                candidates.append({'id':identifier, 'dataset':'LaRS', 'split':split, 'category':names[s['category_id']],
                                   'file':info['file_name'], 'source_image':path.relative_to(ROOT).as_posix(),
                                   'instance_id':s['id'], 'bbox':s['bbox'], 'median_value':value,
                                   'training_source_allowed':split=='train' and info['file_name'] in allowed,
                                   'review':'unreviewed; darkness is not a ribbed-body label',
                                   'native_short_side':min(w,h), 'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            if index % 200 == 0:
                print(split, index, 'images processed', flush=True)
    candidates.sort(key=lambda c:(c['category']!='buoy', -c['native_short_side'], c['median_value']))
    for page in range((len(candidates)+47)//48):
        group = candidates[page*48:(page+1)*48]
        sheet=Image.new('RGB',(1440,((len(group)+7)//8)*200),(20,25,30));draw=ImageDraw.Draw(sheet)
        for j,c in enumerate(group):
            im=Image.open(out/'crops'/f'{c["id"]}.png');scale=min(174/im.width,155/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)))
            x=(j%8)*180;y=(j//8)*200;sheet.paste(im,(x,y+35));draw.text((x+3,y+2),f'{page*48+j}: {c["split"]} {c["category"]}',fill='white');draw.text((x+3,y+18),c['file'][:23],fill='white')
        sheet.save(out/f'lars_page_{page+1}.jpg')
    # Contact-sheet frames span each existing MODD2 sequence. All kope81 recordings are held out.
    modd=[]
    for seq in sorted((ROOT/'Data/modd2/video_data').iterdir()):
        files=sorted((seq/'frames').glob('*L.jpg'))
        if not files:
            continue
        for fraction in (0., .5, 1.):
            file=files[round(fraction*(len(files)-1))]
            modd.append({'dataset':'MODD2','scene':seq.name,'source_image':file.relative_to(ROOT).as_posix(),
                         'recording_group':seq.name.split('-')[0], 'held_out_recording':seq.name.startswith('kope81-'),
                         'training_source_allowed':False,'reason':'Discovery only; no dense semantic body mask or approved recording split yet.'})
    (out/'candidates.json').write_text(json.dumps({'method':'Color/size shortlist only. Manual visual review required; no automatic ribbed detection or dataset inclusion.',
                                                'lars_candidates':candidates,'modd2_overview':modd},indent=2))
    print('LaRS dark candidates',len(candidates),'pages',(len(candidates)+47)//48,flush=True)


if __name__=='__main__':
    main()
