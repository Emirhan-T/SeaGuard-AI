"""Mine existing TRAIN-only LaRS buoy labels using frozen baseline inference."""
from pathlib import Path
import json
import sys
import math
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from maritime.segmentation import load_checkpoint
from maritime.seg_inference import predict_probabilities
from maritime.manifest_data import sha256


def main():
    out = ROOT/'runs/data_audit/hard_buoys_v3_01'
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT/'datasets/buoy_finetune_v2/train_manifest.json').read_text())
    allowed = {r['parent_image']: r for r in manifest['samples'] if r['kind']=='full' and not r.get('partial_semantic')}
    payload = json.loads((ROOT/'Data/lars_v1.0.0_annotations/train/panoptic_annotations.json').read_text())
    names = {i['id']: i['file_name'] for i in payload['images']}
    modelpath = ROOT/'runs/segmentation/lars_v1/best.pt'; digest = sha256(modelpath)
    model, cp = load_checkpoint(modelpath, 'cuda'); model.eval()
    rows = []; n = 0
    for ann in payload['annotations']:
        name = names[ann['image_id']]
        segments = [s for s in ann['segments_info'] if s['category_id']==14 and not s.get('iscrowd') and min(s['bbox'][2:])>=16 and s['area']>=150]
        if name not in allowed or not segments: continue
        image = Image.open(ROOT/allowed[name]['image']).convert('RGB')
        pred = predict_probabilities(model, image, cp['input_size'], 'cuda').argmax(0)
        rgb = np.asarray(Image.open(ROOT/'Data/lars_v1.0.0_annotations/train/panoptic_masks'/ann['file_name']).convert('RGB'), dtype=np.int32)
        ids = rgb[:,:,0]+256*rgb[:,:,1]+65536*rgb[:,:,2]
        semantic = np.asarray(Image.open(ROOT/allowed[name]['mask']))
        for s in segments:
            body = ids==s['id']; core = cv2.erode(body.astype(np.uint8),np.ones((3,3),np.uint8))>0
            if core.sum()<80: continue
            assert np.all(semantic[body]==0)
            miss = float((pred[core]!=0).mean())
            if miss < .20: continue
            x,y,w,h = map(int,s['bbox']); pad=max(12,round(max(w,h)*.35))
            box=[max(0,x-pad),max(0,y-pad),min(image.width,x+w+pad),min(image.height,y+h+pad)]
            identifier=f'{Path(name).stem}__{s["id"]}'
            paint=np.asarray(image).copy();paint[core&(pred==0)]=[40,220,70];paint[core&(pred!=0)]=[255,40,60]
            panel=Image.new('RGB',(400,230),'#18212b');draw=ImageDraw.Draw(panel)
            for j,im in enumerate([image.crop(box),Image.fromarray(paint).crop(box)]):
                im.thumbnail((195,190));panel.paste(im,(j*200+(200-im.width)//2,35))
            draw.text((3,4),f'{identifier[:42]} miss={miss:.0%}',fill='white')
            (out/'previews').mkdir(exist_ok=True);panel.save(out/'previews'/f'{identifier}.png')
            rows.append({'id':identifier,'parent_image':name,'source_group':allowed[name]['source_group'],
                         'instance_id':s['id'],'bbox':s['bbox'],'body_pixels':int(body.sum()),'core_pixels':int(core.sum()),
                         'missed_core_fraction':miss,'missed_core_pixels':int(((pred!=0)&core).sum()),
                         'panoptic_path':f'Data/lars_v1.0.0_annotations/train/panoptic_masks/{ann["file_name"]}',
                         'panoptic_sha256':sha256(ROOT/'Data/lars_v1.0.0_annotations/train/panoptic_masks'/ann['file_name']),
                         'source_image_sha256':allowed[name]['source_image_sha256'],'review':'pending visual review'})
        n+=1
        if n%30==0: print('Images inferred',n,'hard candidates',len(rows),flush=True)
    rows.sort(key=lambda r:(-r['missed_core_fraction'],-r['core_pixels'],r['id']))
    # Ranked shortlist, capped to two distinct parent images per conservative source family.
    shortlist=[]; parents=set(); groups={}
    for r in rows:
        if r['parent_image'] in parents or groups.get(r['source_group'],0)>=2: continue
        shortlist.append(r['id']);parents.add(r['parent_image']);groups[r['source_group']]=groups.get(r['source_group'],0)+1
        if len(shortlist)==40: break
    for page in range(math.ceil(len(shortlist)/12)):
        subset=shortlist[page*12:(page+1)*12]
        sheet=Image.new('RGB',(1200,math.ceil(len(subset)/3)*255),'#18212b');draw=ImageDraw.Draw(sheet)
        for j,identifier in enumerate(subset):
            panel=Image.open(out/'previews'/f'{identifier}.png');x=(j%3)*400;y=(j//3)*255
            sheet.paste(panel,(x,y+25));draw.text((x+4,y+4),f'Candidate {page*12+j}: {identifier}',fill='white')
        sheet.save(out/f'shortlist_{page+1}.jpg')
    assert sha256(modelpath)==digest
    (out/'candidates.json').write_text(json.dumps({'checkpoint_sha256':digest,'train_manifest_sha256':sha256(ROOT/'datasets/buoy_finetune_v2/train_manifest.json'),
        'images_inferred':n,'method':'LaRS training-allowed, category14, short side>=16px, eroded core>=80px; baseline misses>=20%. No validation/kope81 inference or inclusion. Shortlist max2 distinct parents per source family.',
        'shortlist':shortlist,'candidates':rows,'training_started':False},indent=2))
    print('DONE',n,len(rows),'shortlisted',len(shortlist),flush=True)


if __name__=='__main__': main()
