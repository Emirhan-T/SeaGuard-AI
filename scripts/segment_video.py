"""Kendi ağımızla video segmentasyonu ve bölgesel engel uyarısı."""
import argparse
import html
import json
from pathlib import Path
import sys
import time
import math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image
from maritime.segmentation import load_checkpoint,choose_device
from maritime.seg_inference import predict_probabilities,PALETTE
from maritime.alerts import validate_polygon
from maritime.region_alarm import RegionAlarm
from maritime.video import VideoWriter


def run(args):
    device=choose_device(args.device)
    model,checkpoint=load_checkpoint(args.model,device)
    if checkpoint['integration_only'] and not args.allow_smoke_checkpoint:
        raise ValueError('Teknik kontrol checkpoint’i için --allow-smoke-checkpoint gerekli.')
    config=json.loads(args.config.read_text());validate_polygon(config['polygon'])
    if not 0<config['obstacle_probability']<=1 or config['min_pixels']<1 or not 0<=config['min_region_fraction']<=1:
        raise ValueError('Geçersiz uyarı eşikleri.')
    if args.max_frames is not None and args.max_frames<1:
        raise ValueError('Kare sınırı pozitif olmalı.')
    synthetic=False
    sidecar=args.source.with_suffix('.json')
    if sidecar.exists():
        synthetic=bool(json.loads(sidecar.read_text()).get('synthetic_test',False))
    capture=cv2.VideoCapture(str(args.source))
    fps=capture.get(cv2.CAP_PROP_FPS)
    ok,frame=capture.read()
    if not ok or not math.isfinite(fps) or fps<=0:
        capture.release();raise ValueError('Okunabilir sabit FPS video gerekli.')
    h,w=frame.shape[:2]
    points=np.array([(round(x*(w-1)),round(y*(h-1))) for x,y in config['polygon']],dtype=np.int32)
    zone=np.zeros((h,w),dtype=np.uint8);cv2.fillPoly(zone,[points],1);zone=zone.astype(bool)
    if not zone.any():
        capture.release();raise ValueError('Bölge bu çözünürlükte boş.')
    try:
        args.output.mkdir(parents=True,exist_ok=False)
    except Exception:
        capture.release();raise
    alarm=RegionAlarm(config['dwell_seconds'],config['min_observations'])
    writer=None;count=0;error=None;first_alert=False
    started=time.perf_counter()
    try:
        writer=VideoWriter(args.output/'annotated.mp4',w,h,fps)
        with (args.output/'frames.jsonl').open('w') as log:
            while ok and (args.max_frames is None or count<args.max_frames):
                probabilities=predict_probabilities(model,Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),checkpoint['input_size'],device)
                prediction=probabilities.argmax(0).astype(np.uint8)
                evidence=zone&(prediction==0)&(probabilities[0]>=config['obstacle_probability'])
                pixels=int(evidence.sum());fraction=pixels/int(zone.sum())
                present=pixels>=config['min_pixels'] and fraction>=config['min_region_fraction']
                state=alarm.update(count,count/fps,present)
                colors=PALETTE[prediction][:,:,::-1]
                annotated=cv2.addWeighted(frame,0.62,colors,0.38,0)
                cv2.polylines(annotated,[points],True,(0,230,255),2)
                cv2.rectangle(annotated,(0,0),(w,55),(20,24,30),-1)
                cv2.putText(annotated,f'ZONE: {state.upper()} | t={count/fps:.2f}s | obstacle={fraction:.3%}',(10,22),cv2.FONT_HERSHEY_SIMPLEX,0.5,(70,70,255) if state=='alert' else (255,255,255),1,cv2.LINE_AA)
                label='TECHNICAL TEST - unreliable predictions' if checkpoint['integration_only'] else 'MarineSegNet | red=obstacle blue=water purple=sky'
                if synthetic: label+=' | synthetic input'
                cv2.putText(annotated,label,(10,44),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,210,255),1,cv2.LINE_AA)
                writer.write(annotated)
                if count==0:
                    cv2.imwrite(str(args.output/'first_frame.jpg'),annotated)
                if state=='alert' and not first_alert:
                    cv2.imwrite(str(args.output/'alert_frame.jpg'),annotated);first_alert=True
                log.write(json.dumps({'frame':count,'video_time_s':count/fps,'state':state,
                                      'obstacle_pixels_in_zone':pixels,'obstacle_fraction':fraction})+'\n')
                count+=1
                if count%60==0: print(count,'kare işlendi.',flush=True)
                ok,frame=capture.read()
    except BaseException as exc:
        error=exc
    finally:
        capture.release()
        if writer:
            try: writer.close()
            except Exception as exc:
                if error is None: error=exc
    alarm.close(count/fps,'processing_error' if error else ('frame_limit' if ok else 'end_of_video'))
    elapsed=time.perf_counter()-started
    summary={'status':'failed' if error else 'completed','architecture':checkpoint['architecture'],
             'checkpoint':str(args.model.resolve()),'pretrained':False,'integration_only':checkpoint['integration_only'],
             'source':str(args.source.resolve()),'synthetic_input':synthetic,'device':device,
             'frames':count,'source_fps':fps,'time_basis':'frame_index/fps; constant FPS assumed',
             'wall_time_s':elapsed,'processing_fps':count/elapsed,'events':len(alarm.events),'config':config,
             'limitations':'Region persistence, not object identity, metric distance, safe route or collision probability. No audio retained.',
             'error':str(error) if error else None}
    (args.output/'events.json').write_text(json.dumps(alarm.events,indent=2)+'\n')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    title='MarineSegNet teknik kontrol' if checkpoint['integration_only'] else 'MarineSegNet video raporu'
    page=f'''<!doctype html><html lang="tr"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px system-ui;background:#101923;color:#edf3f9;max-width:1000px;margin:30px auto;padding:20px}}video{{width:100%}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}a{{color:#66d9ef}}</style>
<h1>{title}</h1><p>Görüntü bölgesinde engel uyarısı; mesafe ve nesne kimliği ölçülmez.</p>
<p>{'Bu model yalnızca yazılım kontrolü için birkaç görüntüyle eğitildi. Tahminleri başarı örneği değildir.' if checkpoint['integration_only'] else 'Tahminler gerçek videolarda ayrıca değerlendirilmelidir.'}</p>
<video controls src="annotated.mp4"></video><p><a href="events.json">Olaylar</a> · <a href="frames.jsonl">Kare kayıtları</a></p>
<pre>{html.escape(json.dumps(summary,indent=2,ensure_ascii=False))}</pre></html>'''
    (args.output/'report.html').write_text(page,encoding='utf-8')
    if error: raise error
    print('Tamamlandı:',args.output/'report.html')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/segmentation_alert.json')
    p.add_argument('--device',default='auto')
    p.add_argument('--max-frames',type=int)
    p.add_argument('--allow-smoke-checkpoint',action='store_true')
    args=p.parse_args()
    try: run(args)
    except (ValueError,FileExistsError) as exc: p.exit(2,f'Hata: {exc}\n')


if __name__=='__main__':
    main()
