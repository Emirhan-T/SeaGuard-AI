"""Freeze a visually reviewed MODS annotation queue, not a training package.

Requires local discovery sources in Data/mods_discovery_01. No model is
loaded and no masks are inferred from boxes. Existing train/val is untouched.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from PIL import Image, ImageDraw

SELECTION = {
    'kope103-00028030-00030100__00028700L': ('medium_dark_upright', 'Clear dark ribbed body; native short side 51px, supplementary scale only.'),
    'kope103-00028030-00030100__00029650L': ('dark_horizontal', 'Dark ribbed horizontal body, glare; 61px native short side. Not independent of its recording family.'),
    'kope104-00022710-00023880__00023090L': ('large_brown_upright', 'Weathered brown/dark ribbed body, complete visible silhouette; soft waterline.'),
    'stru02-00108720-00109150__00108850L': ('large_brown_upright', 'Ribbed body with marine growth; different view in same recording.'),
    'stru02-00108720-00109150__00109090L': ('large_brown_tilted', 'Ribbed tilted body; water reflection and marine growth require manual separation.'),
    'stru02-00108720-00109150__00109110L': ('large_brown_tilted', 'Largest complete brown ribbed target selected; nearby views are correlated.'),
    'stru02-00108720-00109150__00109120L': ('large_brown_tilted', 'Another image position/view; adjacent frame, not independent evidence.'),
    'stru02-00099710-00099970__00099960L': ('large_dark_clipped', 'Dark ribbed body clipped at right boundary; score/label visible portion only, auxiliary case.'),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def phash(image):
    gray=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2GRAY)
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    low=cv2.dct(small)[:8,:8].reshape(-1)
    bits=low>np.median(low[1:]);bits[0]=False
    return int.from_bytes(np.packbits(bits).tobytes(),'big')


def main():
    source=ROOT/'Data/mods_discovery_01'
    audit=ROOT/'runs/data_audit/large_ribbed_buoys_01'
    out=ROOT/'datasets/buoy_large_review_v1'
    if out.exists():raise FileExistsError('Review package already exists; preserve it.')
    audit.mkdir(parents=True,exist_ok=True)
    source_manifest=source/'source_manifest.json'
    if source_manifest.exists():
        source_metadata=json.loads(source_manifest.read_text(encoding='utf-8'))
        available={r['id']:r for r in source_metadata['records']}
    else:
        source_metadata=None
        available={r['id']:r for name in ('discovery.json','expanded_discovery.json','extra_discovery.json')
                   for r in json.loads((source/name).read_text(encoding='utf-8'))['records']}
    selected=[]
    for identifier,(tag,note) in SELECTION.items():
        r=dict(available[identifier]);path=ROOT/r['source_image']
        assert digest(path)==r['source_sha256']
        assert r['source_group']!='kope81'
        r.update(appearance=tag,visual_review=note,source_url='https://data.lmi.link/datasets/mods.zip',
                 source_page='https://github.com/bborja/mods_evaluation',
                 role='quarantine_unassigned',training_inclusion=False,mask=None,
                 annotation_status='manual_visible_body_and_local_water_required',
                 review_quality='assistant visual screening; not independent expert verification')
        selected.append(r)
    # Compare to original LaRS train/val, including excluded training families.
    # pHash is only a near-duplicate flag, not proof of filming independence.
    fingerprints=[]
    for split in ('train','val'):
        paths=sorted((ROOT/f'Data/lars_v1.0.0_images/{split}/images').glob('*.jpg'))
        for i,path in enumerate(paths):
            with Image.open(path) as im:value=phash(im)
            fingerprints.append((str(path.relative_to(ROOT)),split,value))
            if (i+1)%600==0:print('Fingerprint scan',split,i+1,flush=True)
    old_train=json.loads((ROOT/'datasets/buoy_finetune_v3/train_manifest.json').read_text())['samples']
    val=json.loads((ROOT/'datasets/buoy_finetune_v3/val_manifest.json').read_text())['samples']
    existing_hashes={r['source_image_sha256'] for r in old_train+val}
    for r in selected:
        with Image.open(ROOT/r['source_image']) as im:value=phash(im)
        nearest=sorted(fingerprints,key=lambda item:(item[2]^value).bit_count())[:3]
        r['overlap_check']={'exact_source_hash_in_existing_train_val':r['source_sha256'] in existing_hashes,
                            'nearest_lars_phash':[{'image':p,'split':s,'hamming_distance':(v^value).bit_count()} for p,s,v in nearest],
                            'near_duplicate_flag':(nearest[0][2]^value).bit_count()<=8,
                            'filming_independence':'unresolved; hashes do not establish recording/site/object independence'}
        assert not r['overlap_check']['exact_source_hash_in_existing_train_val']
    out.mkdir(parents=True)
    # Preserve only reference/source metadata. No fake rectangular body masks.
    with (out/'annotation_queue.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=['id','source_group','source_image','bbox_xywh','appearance','mask','role','review'])
        writer.writeheader()
        for r in selected:writer.writerow({'id':r['id'],'source_group':r['source_group'],'source_image':r['source_image'],
                                          'bbox_xywh':json.dumps(r['bbox']),'appearance':r['appearance'],'mask':'PENDING',
                                          'role':r['role'],'review':r['visual_review']})
    metadata_hash=(digest(source/'mods.json') if (source/'mods.json').exists()
                   else source_metadata['metadata_sha256'])
    package={'schema_version':1,'purpose':'annotation_review_queue_not_training_manifest','prepared_date':'2026-12-13',
             'training_started':False,'optimizer_created':False,'training_manifest_changed':False,
             'source_page':'https://github.com/bborja/mods_evaluation','annotations_sha256':metadata_hash,
             'label_policy':{'0':'visible physical body only','1':'manually reviewed local water','255':'outside reviewed ROI, ambiguous edges/waterline, uncertain openings'},
             'split_policy':'Keep entire recording families together; no train/val assignment until overlap review. All kope81 excluded. Inspected MODS sources are development data, not a fresh blind test.',
             'samples':selected,'lars_original_train_val_images_fingerprinted':len(fingerprints),
             'limitations':['8 views from 3 filename recording families and 4 sequences; not 8 independent buoys.',
                            '6 views meet native short>=64 and long>=96; one is clipped. Two supplementary views are narrower.',
                            'Most complete large views are brown/weathered; additional large black examples remain needed.',
                            'Bounding boxes are not masks. No new trainable V4 package has been generated.']}
    (out/'selection.json').write_text(json.dumps(package,indent=2),encoding='utf-8')
    (out/'README.md').write_text('# Annotation queue only\n\nEight visually reviewed views, not a trainable dataset. Source images remain in Data/mods_discovery_01/images. All masks are pending. Preserve whole recording families; never mix neighbouring frames across splits. Review annotation_queue.csv and selection.json before labelling. Do not replace V3 or start training from this queue.\n',encoding='utf-8')
    html='<meta charset="utf-8"><title>Large ribbed buoy review</title><style>body{font:17px system-ui;max-width:1250px;margin:30px auto}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}img{max-width:100%}a{color:#167}</style><h1>Large ribbed buoy annotation queue</h1><p>8 views / 3 recording families / 4 sequences. Five complete large views, one clipped large view, two narrower supplementary views. Brown/weathered and dark appearances. No masks yet, no training split assigned, no training or push.</p><div class="grid">'
    sheet=Image.new('RGB',(1200,math.ceil(len(selected)/4)*290),'#18212b');draw=ImageDraw.Draw(sheet)
    for j,r in enumerate(selected):
        crop_path=audit/'mods_crops'/(r['id']+'.png')
        if not crop_path.exists():
            image=Image.open(ROOT/r['source_image']).convert('RGB')
            x0,y0,w,h=r['bbox'];pad=round(max(w,h)*.2)
            image.crop((max(0,x0-pad),max(0,y0-pad),min(image.width,x0+w+pad),min(image.height,y0+h+pad))).save(crop_path)
        crop=Image.open(crop_path);crop.thumbnail((290,230));x=j%4*300;y=j//4*290
        sheet.paste(crop,(x+(300-crop.width)//2,y+55));draw.text((x+3,y+3),r['source_group']+' '+r['frame'],fill='white');draw.text((x+3,y+20),f'{r["bbox"][2]}x{r["bbox"][3]} '+r['appearance'],fill='white')
        html+=f'<section><h3>{r["id"]}</h3><img src="mods_crops/{r["id"]}.png"><p>{r["visual_review"]}</p><p>Nearest LaRS pHash distance: {r["overlap_check"]["nearest_lars_phash"][0]["hamming_distance"]}; filming overlap unresolved.</p></section>'
    sheet.save(audit/'selected_ribbed.jpg')
    html+='</div><p>86 large eligible LaRS train objects visually reviewed: no new confirmed target matching large dark ribbed appearance. Existing kope71 images were not counted as new data. Original and existing fine-tuned models unchanged.</p>'
    (audit/'report.html').write_text(html,encoding='utf-8')
    print('Prepared annotation queue:',len(selected),'views. Nearest LaRS distances:',[r['overlap_check']['nearest_lars_phash'][0]['hamming_distance'] for r in selected],flush=True)


if __name__=='__main__': main()
