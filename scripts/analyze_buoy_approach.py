"""Dense visual approach audit plus unchanged-mask spatial scores. No training."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image,ImageDraw
import torch
from maritime.manifest_data import sha256
from maritime.segmentation import load_checkpoint,choose_device
from maritime.seg_inference import predict_probabilities,PALETTE
from maritime.video import VideoWriter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    out=args.output
    if out.exists():raise FileExistsError('Use a new output directory.')
    source=ROOT/'Data/videos/obstacle.mp4';checkpoint=ROOT/'runs/segmentation/lars_v1/best.pt'
    refs=ROOT/'runs/segmentation/buoy_body_measurement_01'
    frozen=ROOT/'runs/segmentation/resolution_comparison_01'
    protected=[checkpoint,source,refs/'measurements.json']+[refs/f'{kind}_{i}.png' for i in (100,120,140,160) for kind in ('body','scoring_mask')]
    hashes={str(p):sha256(p) for p in protected}
    assert hashes[str(checkpoint)]=='348b018dfe97f17e171a0ce8105bb8d2771b318a7dafb6c4e6dfa5def82b5e50'
    original_refs=json.loads((refs/'measurements.json').read_text())['annotations']
    # Crop keypoints guide viewing only. They are not propagated masks or labels.
    boxes={80:[465,620,506,685],90:[585,618,628,689],110:[777,608,832,700],130:[808,625,874,745],150:[744,640,856,850]}
    for index in (100,120,140,160):
        silhouette=np.asarray(Image.open(refs/f'body_{index}.png'))>0;y,x=np.where(silhouette)
        boxes[index]=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
    keyframes=sorted(boxes)
    def crop_box(index):
        b=np.array([np.interp(index,keyframes,[boxes[k][d] for k in keyframes]) for d in range(4)])
        x1,y1,x2,y2=b;pad=max(28,round((y2-y1)*.2))
        return [max(0,round(x1-pad)),max(0,round(y1-pad)),min(1278,round(x2+pad)),min(958,round(y2+pad))]
    device=choose_device(args.device);model,cp=load_checkpoint(checkpoint,device);model.eval()
    assert cp['epoch']==37
    out.mkdir(parents=True)
    for name in ('predictions','source_frames','panels'):(out/name).mkdir()
    capture=cv2.VideoCapture(str(source));fps=capture.get(cv2.CAP_PROP_FPS)
    assert fps==10 and capture.get(cv2.CAP_PROP_FRAME_COUNT)==161
    writer=VideoWriter(out/'approach_zoom.mp4',1000,490,fps)
    measurements=[];sampled=[];index=-1;processed=0
    try:
        with torch.inference_mode():
            while True:
                ok,bgr=capture.read()
                if not ok:break
                index+=1
                if index<80:continue
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);image=Image.fromarray(rgb)
                probs=predict_probabilities(model,image,cp['input_size'],device)
                pred=probs.argmax(0).astype(np.uint8)
                assert not model.training and not torch.is_grad_enabled()
                Image.fromarray(pred).save(out/'predictions'/f'{index:03d}.png')
                box=crop_box(index)
                painted=Image.fromarray((rgb*.45+PALETTE[pred]*.55).astype(np.uint8))
                # Keep aspect ratio and use the identical crop on source/prediction.
                panel=Image.new('RGB',(1000,490),'#18212b');draw=ImageDraw.Draw(panel)
                for j,(title,view) in enumerate([('SOURCE',image),('PREDICTION: obstacle red / water blue',painted)]):
                    crop=view.crop(box);scale=min(490/crop.width,425/crop.height)
                    crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.NEAREST)
                    panel.paste(crop,(j*500+(500-crop.width)//2,55));draw.text((j*500+8,10),f'{index/fps:.1f}s / frame {index} - {title}',fill='white')
                draw.text((8,468),'Viewing crop only. No new body labels or per-frame coverage scores.',fill='white')
                writer.write(cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGB2BGR))
                if index%5==0:
                    panel.save(out/'panels'/f'{index:03d}.png');image.save(out/'source_frames'/f'{index:03d}.png')
                    sampled.append({'frame':index,'time_s':index/fps,'crop_xyxy':box,'has_manual_reference':index in original_refs or str(index) in original_refs})
                if str(index) in original_refs:
                    assert np.array_equal(rgb,np.asarray(Image.open(frozen/f'source_{index}.png').convert('RGB')))
                    assert sha256(frozen/f'source_{index}.png')==original_refs[str(index)]['source_sha256']
                    core=np.asarray(Image.open(refs/f'scoring_mask_{index}.png'))==0
                    silhouette=np.asarray(Image.open(refs/f'body_{index}.png'))>0
                    yy,xx=np.where(silhouette);y0,yend=int(yy.min()),int(yy.max())+1;x0,xend=int(xx.min()),int(xx.max())+1
                    gy,gx=np.indices(core.shape);gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
                    def metric(region):
                        n=int(region.sum());miss=region&(pred!=0);detected=region&(pred==0)
                        return {'scored_pixels':n,'missed_pixels':int(miss.sum()),'water_pixels':int((region&(pred==1)).sum()),
                                'sky_pixels':int((region&(pred==2)).sum()),'missed_fraction':float(miss.sum()/n),
                                'mean_water_probability':float(probs[1][region].mean()),
                                'missed_source_gray_mean':float(gray[miss].mean()) if miss.any() else None,
                                'detected_source_gray_mean':float(gray[detected].mean()) if detected.any() else None}
                    bands={};columns={}
                    for j,name in enumerate(('upper','middle','lower')):
                        bands[name]=metric(core&(gy>=y0+(yend-y0)*j/3)&(gy<y0+(yend-y0)*(j+1)/3))
                    for j,name in enumerate(('left','centre','right')):
                        columns[name]=metric(core&(gx>=x0+(xend-x0)*j/3)&(gx<x0+(xend-x0)*(j+1)/3))
                    total=metric(core);assert sum(v['scored_pixels'] for v in bands.values())==total['scored_pixels']
                    assert sum(v['missed_pixels'] for v in bands.values())==total['missed_pixels']
                    measurements.append({'frame':index,'time_s':index/fps,'body_bbox':boxes[index],'total':total,'vertical_thirds':bands,'horizontal_thirds':columns})
                    error=rgb.copy();error[core&(pred==0)]=[40,220,70];error[core&(pred!=0)]=[255,45,60]
                    label=Image.fromarray(error).crop(original_refs[str(index)]['crop'])
                    label=label.resize((label.width*3,label.height*3),Image.Resampling.NEAREST)
                    label.save(out/f'anchor_errors_{index}.png')
                processed+=1
                if processed%20==0:print('Approach frames inferred',processed,flush=True)
    finally:
        capture.release();writer.close()
    assert index==160 and processed==81 and len(sampled)==17 and len(measurements)==4
    for page in range(3):
        subset=sampled[page*6:(page+1)*6]
        if not subset:continue
        sheet=Image.new('RGB',(1500,490),'#18212b')
        for j,r in enumerate(subset):
            im=Image.open(out/'panels'/f'{r["frame"]:03d}.png').resize((500,245))
            sheet.paste(im,((j%3)*500,(j//3)*245))
        sheet.save(out/f'timeline_{page+1}.jpg')
    cap=cv2.VideoCapture(str(out/'approach_zoom.mp4'));n=0
    while True:
        ok,frame=cap.read()
        if not ok:break
        assert frame.shape[:2]==(490,1000);n+=1
    cap.release();assert n==81
    assert all(sha256(p)==value for p,value in hashes.items())
    report={'training_started':False,'optimizer_created':False,'checkpoint_source_reference_masks_unchanged':True,
            'model_sha256':hashes[str(checkpoint)],'source_video_sha256':hashes[str(source)],'input_size':cp['input_size'],
            'window_s':[8.,16.1],'inference_fps':fps,'inferred_frames':processed,'qualitative_panel_interval_s':.5,
            'view_crop_keypoints':boxes,'sampled_frames':sampled,'anchor_measurements':measurements,
            'method':'Original full-frame model inference at all 81 source frames, not cropped inference. Interpolated boxes only select a viewing crop. Numeric rates only on four unchanged manual core masks. Vertical/horizontal thirds use each visible silhouette bbox intersected with its scored core.',
            'limits':'No calibrated distance or physical band tracking. No new masks, no dense quantitative body-coverage timeline. Manual masks are draft development references. Grey intensity is image brightness, not calibrated illumination or proof of causality. No training or push.'}
    (out/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# Buoy approach: dense visual audit and fixed-mask band measurements','',report['method'],'',report['limits'],'',
           '| Time | Total missed % | Upper third % | Middle third % | Lower third % |','|---|---:|---:|---:|---:|']
    for m in measurements:
        lines.append(f"| {m['time_s']:g}s | {m['total']['missed_fraction']*100:.2f} | "+' | '.join(f"{m['vertical_thirds'][k]['missed_fraction']*100:.2f}" for k in ('upper','middle','lower'))+' |')
    (out/'review.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    html='<meta charset="utf-8"><title>Buoy approach audit</title><style>body{font:17px system-ui;max-width:1500px;margin:30px auto}img,video{max-width:100%}td,th{padding:9px;border:1px solid #aaa}table{border-collapse:collapse}</style><h1>Buoy approach 8.0–16.0s</h1><p>81 full-frame inference results, viewing panels every 0.5s. Red overlay=obstacle, blue=water. Numeric missed-body rates only at four existing manual references. Zoom is for viewing, not cropped inference. No training or push.</p><video controls src="approach_zoom.mp4"></video><p>Video begins at source 8.0s; embedded timestamps show original time.</p><table><tr><th>Time</th><th>Total missed</th><th>Upper</th><th>Middle</th><th>Lower</th></tr>'
    for m in measurements:html+=f'<tr><td>{m["time_s"]}s</td><td>{m["total"]["missed_fraction"]:.2%}</td>'+''.join(f'<td>{m["vertical_thirds"][k]["missed_fraction"]:.2%}</td>' for k in ('upper','middle','lower'))+'</tr>'
    html+='</table><p>Band denominators are scored body pixels within each vertical third, excluding uncertain pixels. Four rates are not a dense ground-truth timeline.</p>'
    for r in sampled:html+=f'<h2>{r["time_s"]:.1f}s / frame {r["frame"]}</h2><img src="panels/{r["frame"]:03d}.png">'
    html+='<p><a href="analysis.json">Source hashes and all band counts</a> / <a href="review.md">Summary</a></p>'
    (out/'report.html').write_text(html,encoding='utf-8')
    print('\n'.join(lines[6:]),flush=True)


if __name__=='__main__':main()
