"""Measure full-frame inference on partial manual buoy masks; no training."""
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw
import torch
from maritime.manifest_data import ManifestSegmentation,sha256,validate_split_separation
from maritime.segmentation import load_checkpoint,choose_device
from maritime.seg_inference import predict_probabilities


def measure(pred,target):
    body=target==0;water=target==1
    bn,wn=int(body.sum()),int(water.sum())
    if not bn or not wn:raise ValueError('Both reviewed body and water required.')
    bc=[int(((pred==v)&body).sum()) for v in range(3)]
    wc=[int(((pred==v)&water).sum()) for v in range(3)]
    assert sum(bc)==bn and sum(wc)==wn
    return {'body_pixels':bn,'missed_body_pixels':bc[1]+bc[2],
            'body_predicted_water_pixels':bc[1],'body_predicted_sky_pixels':bc[2],
            'missed_body_fraction':(bc[1]+bc[2])/bn,
            'reviewed_water_pixels':wn,'water_as_obstacle_pixels':wc[0],
            'water_as_obstacle_fraction':wc[0]/wn,'water_as_sky_pixels':wc[2]}


def aggregate(rows):
    body=sum(r['body_pixels'] for r in rows);miss=sum(r['missed_body_pixels'] for r in rows)
    water=sum(r['reviewed_water_pixels'] for r in rows);false=sum(r['water_as_obstacle_pixels'] for r in rows)
    return {'image_count':len(rows),'body_pixels':body,'missed_body_pixels':miss,
            'pixel_weighted_missed_body_fraction':miss/body,
            'mean_image_missed_body_fraction':float(np.mean([r['missed_body_fraction'] for r in rows])),
            'reviewed_water_pixels':water,'water_as_obstacle_pixels':false,
            'pixel_weighted_water_as_obstacle_fraction':false/water,
            'mean_image_water_as_obstacle_fraction':float(np.mean([r['water_as_obstacle_fraction'] for r in rows]))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'runs/segmentation/lars_v1/best.pt')
    parser.add_argument('--package',type=Path,default=ROOT/'datasets/large_buoy_annotations_v1')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Use a new output directory.')
    device=choose_device(args.device);before=sha256(args.model)
    model,cp=load_checkpoint(args.model,device);model.eval()
    size=cp['input_size']
    datasets={s:ManifestSegmentation(args.package/f'{s}_manifest.json',s,size,kind='full') for s in ('train','val')}
    validate_split_separation(datasets['train'],datasets['val'])
    annotations=json.loads((args.package/'annotations.json').read_text(encoding='utf-8'))['annotations']
    ann={r['id']:r for r in annotations}
    assert len(ann)==sum(len(ds) for ds in datasets.values())==8
    protected={p:sha256(p) for p in [args.package/'annotations.json',args.package/'train_manifest.json',args.package/'val_manifest.json']}
    args.output.mkdir(parents=True)
    rows=[]
    with torch.inference_mode():
        for split,ds in datasets.items():
            for record in ds.records:
                identifier=Path(record['image']).stem;spec=ann[identifier]['annotation_spec']
                image=Image.open(ROOT/record['image']).convert('RGB')
                target=np.asarray(Image.open(ROOT/record['mask']).convert('L'))
                assert image.size==(target.shape[1],target.shape[0])
                assert sha256(ROOT/record['image'])==ann[identifier]['source_sha256']
                assert sha256(ROOT/record['mask'])==ann[identifier]['mask_sha256']
                prediction=predict_probabilities(model,image,size,device).argmax(0).astype(np.uint8)
                assert not model.training and not torch.is_grad_enabled()
                row={'id':identifier,'role':'train_prepared' if split=='train' else 'development_val',
                     'recording_group':record['recording_group'],'clipped':record['clipped'],
                     'image':record['image'],'image_sha256':sha256(ROOT/record['image']),
                     'mask':record['mask'],'mask_sha256':sha256(ROOT/record['mask']),**measure(prediction,target)}
                rows.append(row)
                Image.fromarray(prediction).save(args.output/f'prediction_{identifier}.png')
                rgb=np.asarray(image);ref=rgb.copy();errors=rgb.copy()
                # Paint only evaluated pixels; ignored pixels are grey tinted.
                for paint in (ref,errors):paint[target==255]=(paint[target==255]*.4+90).astype(np.uint8)
                ref[target==0]=[40,220,70];ref[target==1]=[40,150,240]
                errors[(target==0)&(prediction==0)]=[40,220,70]
                errors[(target==0)&(prediction!=0)]=[255,45,60]
                errors[(target==1)&(prediction==0)]=[255,160,20]
                errors[(target==1)&(prediction==1)]=[40,150,240]
                errors[(target==1)&(prediction==2)]=[180,90,220]
                sheet=Image.new('RGB',(1200,460),'#18212b');draw=ImageDraw.Draw(sheet)
                titles=['SOURCE','REFERENCE: body green / water blue',f'Miss {row["missed_body_fraction"]:.2%} | water FP {row["water_as_obstacle_fraction"]:.2%}']
                for j,(title,view) in enumerate(zip(titles,[image,Image.fromarray(ref),Image.fromarray(errors)])):
                    crop=view.crop(spec['roi']);scale=min(390/crop.width,390/crop.height)
                    crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.NEAREST)
                    sheet.paste(crop,(j*400+(400-crop.width)//2,50));draw.text((j*400+5,15),title,fill='white')
                sheet.save(args.output/f'comparison_{identifier}.png')
                print(identifier,f"body miss={row['missed_body_fraction']:.2%}, local water FP={row['water_as_obstacle_fraction']:.2%}",flush=True)
    assert sha256(args.model)==before
    assert all(sha256(p)==value for p,value in protected.items())
    groups={role:aggregate([r for r in rows if r['role']==role]) for role in ('train_prepared','development_val')}
    report={'model':str(args.model),'model_sha256':before,'checkpoint_epoch':cp['epoch'],
            'finetune_epoch':cp.get('finetune_epoch',0),'input_size':size,'device':device,
            'training_started':False,'optimizer_created':False,'checkpoint_and_package_unchanged':True,
            'method':'Full source RGB frames, aspect-preserving model letterbox, logits restored to native coordinates, 3-class argmax; no ROI crop inference, no threshold changes. Only manual mask0/1 evaluated; mask255 ignored. Body miss=pred!=0 on label0; water false obstacle=pred0 on label1.',
            'limits':'Manual clear-core draft labels; limited reviewed local water only. Correlated views; development validation, not blind independent test. Pixel-weighted and mean-image rates are separate summaries; no official LaRS full-scene metric.',
            'measurements':rows,'summaries_by_role':groups,
            'manifest_hashes':{split:ds.manifest_sha256 for split,ds in datasets.items()}}
    (args.output/'measurements.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (args.output/'measurements.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Original model on eight manually labelled views','',report['method'],'',report['limits'],'',
           '| Source | Role | Missed body % | Local water as obstacle % |','|---|---|---:|---:|']
    for r in rows:lines.append(f"| {r['id']} | {r['role']} | {r['missed_body_fraction']*100:.2f} | {r['water_as_obstacle_fraction']*100:.2f} |")
    lines+=['','## Separate role summaries','']
    for role,s in groups.items():
        lines.append(f"{role}: pixel-weighted body miss {s['pixel_weighted_missed_body_fraction']:.2%}, local-water FP {s['pixel_weighted_water_as_obstacle_fraction']:.2%}; equal-image means {s['mean_image_missed_body_fraction']:.2%} and {s['mean_image_water_as_obstacle_fraction']:.2%}.")
    lines+=['','No training, optimizer, checkpoint modifications, commit or push.']
    (args.output/'review.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    html='<meta charset="utf-8"><title>Original model: eight buoy masks</title><style>body{font:17px system-ui;max-width:1250px;margin:30px auto}img{max-width:100%}td,th{border:1px solid #aaa;padding:9px}table{border-collapse:collapse}</style><h1>Original model: body miss and reviewed local-water errors</h1><p>Full-frame inference, native-coordinate scoring. Green=correct body, red=missed body, orange=reviewed water predicted obstacle, blue=correct water, purple=water predicted sky, grey=ignored. Manual draft core masks; not a blind test. No training or push.</p><table><tr><th>Source</th><th>Role</th><th>Body miss %</th><th>Local water FP %</th></tr>'
    for r in rows:html+=f'<tr><td>{r["id"]}</td><td>{r["role"]}</td><td>{100*r["missed_body_fraction"]:.2f}</td><td>{100*r["water_as_obstacle_fraction"]:.2f}</td></tr>'
    html+='</table>'
    for r in rows:html+=f'<h2>{r["id"]}</h2><img src="comparison_{r["id"]}.png">'
    html+='<p><a href="measurements.json">Counts and summaries</a> / <a href="review.md">Summary</a></p>'
    (args.output/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps(groups,indent=2),flush=True)


if __name__=='__main__':main()
