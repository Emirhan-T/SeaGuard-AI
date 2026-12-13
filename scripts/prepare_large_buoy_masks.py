"""Render hand-traced partial labels and recording-level manifests; no training."""
from pathlib import Path
import hashlib
import json
import sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image,ImageDraw
from maritime.manifest_data import ManifestSegmentation,validate_split_separation,sha256


def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def main():
    out=ROOT/'datasets/large_buoy_annotations_v1'
    if out.exists():raise FileExistsError('Existing annotations protected; use a new version.')
    selection=ROOT/'datasets/buoy_large_review_v1/selection.json'
    sources={r['id']:r for r in json.loads(selection.read_text())['samples']}
    specs_path=ROOT/'configs/large_buoy_masks_v1.json'
    split_path=ROOT/'configs/large_buoy_split_v1.json'
    specs=json.loads(specs_path.read_text())['records'];policy=json.loads(split_path.read_text())
    assert len(specs)==len(sources)==8 and {s['id'] for s in specs}==set(sources)
    existing={name:sha256(ROOT/'datasets/buoy_finetune_v3'/name) for name in ('train_manifest.json','val_manifest.json','diagnostic_manifest.json')}
    out.mkdir(parents=True)
    for sub in ('masks','scoring_masks','outlines','images','crop_masks','reviews'):(out/sub).mkdir()
    records={'train':[],'val':[]};annotations=[]
    for a in specs:
        r=sources[a['id']];identifier=r['id'];path=ROOT/r['source_image']
        assert sha256(path)==a['source_sha256']==r['source_sha256']
        image=Image.open(path).convert('RGB');w,h=image.size;assert (w,h)==(1278,958)
        x1,y1,x2,y2=a['roi'];rh,rw=y2-y1,x2-x1
        polygon=np.asarray(a['outline'],dtype=np.int32)+[x1,y1]
        body=np.zeros((h,w),np.uint8);cv2.fillPoly(body,[polygon],1)
        semantic=np.full((h,w),255,np.uint8)
        for rect in a['water_rects']:
            rx1,ry1,rx2,ry2=rect
            assert 0<=rx1<rx2<=rw and 0<=ry1<ry2<=rh
            semantic[y1+ry1:y1+ry2,x1+rx1:x1+rx2]=1
        # Water rectangles were reviewed separately and must not cross the outline.
        assert not np.any((semantic==1)&(body==1)),identifier
        kernel=np.ones((2*a['boundary_px']+1,)*2,np.uint8)
        core=cv2.erode(body,kernel)
        semantic[core==1]=0
        border=cv2.dilate(body,kernel)-core;semantic[border>0]=255
        for rect in a.get('ignore_rects',[]):
            rx1,ry1,rx2,ry2=rect
            # Explicit uncertainty may meet the ROI boundary.
            rx1,ry1=max(0,rx1),max(0,ry1);rx2,ry2=min(rw,rx2),min(rh,ry2)
            semantic[y1+ry1:y1+ry2,x1+rx1:x1+rx2]=255
        for points in a.get('ignore_polygons',[]):
            mask=np.zeros_like(body);cv2.fillPoly(mask,[np.asarray(points,dtype=np.int32)+[x1,y1]],1)
            semantic[mask>0]=255
        if a['clipped']:semantic[:,-2:]=255
        assert set(np.unique(semantic))=={0,1,255}
        assert np.all(body[semantic==0]==1)
        mp=out/'masks'/(identifier+'.png');Image.fromarray(semantic).save(mp)
        scoring=np.where(semantic==0,0,255).astype(np.uint8)
        Image.fromarray(scoring).save(out/'scoring_masks'/(identifier+'.png'))
        Image.fromarray(body*255).save(out/'outlines'/(identifier+'.png'))
        ip=out/'images'/(identifier+'.png');cm=out/'crop_masks'/(identifier+'.png')
        image.crop(a['roi']).save(ip);Image.fromarray(semantic).crop(a['roi']).save(cm)
        role='train' if r['source_group']=='stru02' else 'val'
        unit=policy['recording_group_units']['MODS_'+r['source_group']]
        common={'parent_image':identifier+'.jpg','source_split':role,'source_group':unit,
                'recording_group':r['source_group'],'scene':r['scene'],'origin_dataset':'MODS',
                'source_image_sha256':sha256(path),'source_mask_sha256':sha256(mp),
                'partial_semantic':True,'annotation_quality':'assistant hand-traced draft; visually checked; not expert verified',
                'clipped':a['clipped']}
        records[role].append({**common,'kind':'full','image':r['source_image'],'mask':mp.relative_to(ROOT).as_posix()})
        records[role].append({**common,'kind':'buoy_crop','image':ip.relative_to(ROOT).as_posix(),
                              'mask':cm.relative_to(ROOT).as_posix(),'crop_xyxy':a['roi'],
                              'image_sha256':sha256(ip),'mask_sha256':sha256(cm)})
        counts={str(v):int((semantic==v).sum()) for v in (0,1,255)}
        annotations.append({**r,'role':role,'source_group_for_split':unit,'annotation_spec':a,
                            'source_outline_xy':polygon.tolist(),'mask':mp.relative_to(ROOT).as_posix(),
                            'mask_sha256':sha256(mp),'label_counts':counts})
        rgb=np.asarray(image);paint=rgb.copy()
        for value,color in [(0,[40,220,70]),(1,[40,150,240]),(255,[110,110,110])]:
            area=semantic==value;paint[area]=(rgb[area]*.4+np.array(color)*.6).astype(np.uint8)
        sheet=Image.new('RGB',(1000,410),'#18212b');draw=ImageDraw.Draw(sheet)
        views=[('SOURCE',image.crop(a['roi'])),('GREEN body / BLUE water / GREY ignore',Image.fromarray(paint).crop(a['roi'])),('WHITE = SCORED BODY CORE',Image.fromarray((semantic==0).astype(np.uint8)*255).crop(a['roi']))]
        for j,(title,view) in enumerate(views):
            scale=min(325/view.width,350/view.height);view=view.resize((round(view.width*scale),round(view.height*scale)),Image.Resampling.NEAREST)
            sheet.paste(view,(j*333+(333-view.width)//2,45));draw.text((j*333+3,12),title,fill='white')
        sheet.save(out/'reviews'/(identifier+'.png'))
    for role in records:write(out/f'{role}_manifest.json',{'schema_version':1,'path_base':'repository root','split':role,'samples':records[role],
        'note':'Standalone partial-mask preparation; not merged into V3. Full and crop are related views. Validation is development-only, not full-scene IoU selection.'})
    train=ManifestSegmentation(out/'train_manifest.json','train',(512,896))
    val=ManifestSegmentation(out/'val_manifest.json','val',(512,896));validate_split_separation(train,val)
    full_val=ManifestSegmentation(ROOT/'datasets/buoy_finetune_v3/val_manifest.json','val',(512,896))
    diagnostic=ManifestSegmentation(ROOT/'datasets/buoy_finetune_v3/diagnostic_manifest.json','val',(512,896))
    validate_split_separation(train,full_val,diagnostic)
    counts=[]
    for ds in (train,val):
        for i,record in enumerate(ds.records):
            x,y=ds[i]
            assert set(y.unique().tolist())=={0,1,255}
            expected_image=Image.open(ROOT/record['image']).convert('RGB')
            expected_mask=Image.open(ROOT/record['mask']).convert('L')
            assert expected_image.size==expected_mask.size
            if record['kind']=='buoy_crop':
                parent=next(r for r in ds.records if r['kind']=='full' and r['parent_image']==record['parent_image'])
                assert np.array_equal(expected_mask,Image.open(ROOT/parent['mask']).crop(record['crop_xyxy']))
                assert np.array_equal(expected_image,Image.open(ROOT/parent['image']).convert('RGB').crop(record['crop_xyxy']))
            counts.append({'image':record['image'],'split':record['source_split'],'kind':record['kind'],
                           'input_label_counts':{str(v):int((y==v).sum()) for v in (0,1,255)}})
    assert all(sha256(ROOT/'datasets/buoy_finetune_v3'/name)==value for name,value in existing.items())
    write(out/'annotations.json',{'coordinate_basis':'source pixels, hand traced from original 4x ROI views','annotations':annotations})
    write(out/'split_policy.json',policy)
    report={'training_started':False,'optimizer_created':False,'push_performed':False,
            'source_roles':{'train_parents':5,'development_val_parents':3},'train_views':len(train),'val_views':len(val),
            'checks':{'new_split_source_groups_and_exact_hashes_disjoint':True,'train_vs_existing_val_and_diagnostic_disjoint':True,
                      'all_16_views_loaded_with_preserved_labels':True,'crop_pairs_exact_match':True,'existing_v3_manifests_unchanged':True},
            'existing_v3_manifest_hashes':existing,'spec_sha256':sha256(specs_path),'split_spec_sha256':sha256(split_path),
            'loader_checks':counts,'label_counts_by_source':[{'id':a['id'],'role':a['role'],**a['label_counts']} for a in annotations],
            'limits':'Manual draft cores deliberately exclude uncertain borders/holes/waterline/reflection. Recording-family separation does not prove cross-dataset filming independence. Not merged with V3, no sampling plan or training command.'}
    write(out/'preparation_report.json',report)
    html='<meta charset="utf-8"><title>Large buoy masks and split</title><style>body{font:17px system-ui;max-width:1200px;margin:30px auto}img{max-width:100%}td,th{padding:8px;border:1px solid #aaa}table{border-collapse:collapse}</style><h1>Eight manual buoy masks / fixed recording split</h1><p>Train: five stru02 views. Development validation: three kope103/104 views, kept together. Not an independent blind benchmark. Manual draft labels, not expert ground truth. Green = clear body; blue = reviewed water; grey = ignored. White = scoring core. No training or push.</p><table><tr><th>Source</th><th>Role</th><th>Scored body px</th><th>Reviewed water px</th></tr>'
    for a in annotations:html+=f'<tr><td>{a["id"]}</td><td>{a["role"]}</td><td>{a["label_counts"]["0"]}</td><td>{a["label_counts"]["1"]}</td></tr>'
    html+='</table>'
    for a in annotations:html+=f'<h2>{a["role"]}: {a["id"]}</h2><img src="reviews/{a["id"]}.png">'
    html+='<p><a href="preparation_report.json">Checks</a> / <a href="annotations.json">Polygon and provenance records</a></p>'
    (out/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('loader_checks','existing_v3_manifest_hashes')},indent=2),flush=True)


if __name__=='__main__':main()
