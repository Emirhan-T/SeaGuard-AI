"""Yerel videoda YOLO + ByteTrack + bölge uyarısı; MP4/JSONL/olay raporu üretir."""
import argparse
from dataclasses import asdict
import html
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs/matplotlib'))
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

import cv2
import numpy as np
from maritime.alerts import AlertEngine, Detection
from maritime.video import VideoWriter

TARGETS = {'person', 'boat', 'boat_ship', 'row_boat', 'paddle_board', 'buoy', 'swimmer', 'animal', 'float', 'other'}


def draw(frame, detections, statuses, polygon, timestamp, synthetic):
    h, w = frame.shape[:2]
    points = np.array([(round(x*(w-1)), round(y*(h-1))) for x,y in polygon], dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [points], (20, 120, 160))
    cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, frame)
    cv2.polylines(frame, [points], True, (0, 210, 255), 2)
    active = sum(s['state'] == 'alert' for s in statuses.values())
    for d in detections:
        state = statuses[d.track_id]['state']
        color = {'alert': (70,70,255), 'pending': (0,210,255), 'outside': (100,230,100), 'low_confidence': (160,160,160)}[state]
        x1,y1,x2,y2 = map(round, d.bbox)
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        text = f'#{d.track_id} {d.label} {d.confidence:.2f} {state}'
        cv2.putText(frame, text, (max(0,x1), max(65,y1-7)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        ax, ay = statuses[d.track_id]['anchor']
        cv2.circle(frame, (round(ax*w), round(ay*h)), 3, color, -1)
    cv2.rectangle(frame, (0,0), (w,54), (18,23,32), -1)
    text = f't={timestamp:.2f}s | Tracks: {len(detections)} | Zone alerts: {active}'
    cv2.putText(frame, text, (12,22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80,100,255) if active else (255,255,255), 1, cv2.LINE_AA)
    subtitle = 'SYNTHETIC TEST - repeated still image' if synthetic else 'IMAGE REGION WARNING - distance/collision not measured'
    cv2.putText(frame, subtitle, (12,44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0,210,255), 1, cv2.LINE_AA)
    return active


def write_report(output, summary, events):
    rows = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(e.get(k)))}</td>' for k in
                   ('event_id','track_id','label','confirmed_s','ended_s','end_reason')) + '</tr>' for e in events)
    heading = 'Sentetik teknik test' if summary['synthetic_test'] else 'Video işleme raporu'
    page = f'''<!doctype html><html lang="tr"><meta charset="utf-8"><title>{heading}</title>
<style>body{{font:16px system-ui;background:#101923;color:#edf3f9;max-width:1050px;margin:40px auto;padding:20px}}video{{width:100%;border-radius:12px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#1b2836;padding:16px}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #476}}a{{color:#66d9ef}}</style>
<h1>{heading}</h1><p>Görüntü bölgesi uyarısıdır. Mesafe veya çarpışma olasılığı ölçülmez.</p>
<p>{'Tek bir gerçek görüntü tekrar edilmiştir. Gerçek hareket, takip başarısı veya model doğruluğu kanıtı değildir.' if summary['synthetic_test'] else 'Nesneler ve ID’ler model/takip çıktısıdır. Kaçırılan nesneler ve ID değişimleri ayrıca incelenmelidir.'}</p>
<video controls preload="metadata" src="annotated.mp4"></video>
<h2>Doğrulanan bölge olayları</h2><table><tr><th>Olay</th><th>Takip ID</th><th>Sınıf</th><th>Onay (s)</th><th>Bitiş (s)</th><th>Bitiş nedeni</th></tr>{rows}</table>
<p><a href="events.json">Olay kaydı</a> · <a href="frames.jsonl">Kare kayıtları</a> · <a href="summary.json">Çalıştırma bilgileri</a></p>
<h2>Çalıştırma bilgileri</h2><pre>{html.escape(json.dumps(summary, indent=2, ensure_ascii=False))}</pre></html>'''
    (output / 'report.html').write_text(page, encoding='utf-8')


def run(args):
    from ultralytics import YOLO
    if not args.source.is_file() or not args.model.is_file():
        raise ValueError('Yerel video ve model dosyaları bulunmalı.')
    if not 0 < args.conf < 1 or args.imgsz < 32 or (args.max_frames is not None and args.max_frames < 1):
        raise ValueError('conf 0–1 arasında, imgsz >=32, max-frames pozitif olmalı.')
    config = json.loads(args.config.read_text())
    engine = AlertEngine(config['polygon'], config['dwell_seconds'], config['min_observations'],config.get('min_confidence',0.25))
    sidecar = args.source.with_suffix('.json')
    if sidecar.exists():
        try:
            args.synthetic_test = args.synthetic_test or bool(json.loads(sidecar.read_text()).get('synthetic_test',False))
        except (json.JSONDecodeError,AttributeError):
            pass
    model = YOLO(str(args.model))
    class_ids = [i for i,name in model.names.items() if name in TARGETS]
    if not class_ids:
        raise ValueError('Bu modelin sınıfları deniz demosuyla uyumlu değil.')
    capture = cv2.VideoCapture(str(args.source))
    if not capture.isOpened():
        raise ValueError('Video açılamadı.')
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError('Video FPS bilgisi geçersiz; zaman ölçümü için sabit FPS video gerekli.')
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise ValueError('Videoda okunabilir kare yok.')
    h,w = frame.shape[:2]
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except Exception:
        capture.release()
        raise
    count, alerted_frames, max_tracks = 0,0,0
    inference_ms = []
    first_alert_saved = False
    writer = None
    error = None
    started = time.perf_counter()
    try:
        writer = VideoWriter(args.output/'annotated.mp4', w,h,fps)
        with (args.output/'frames.jsonl').open('w', encoding='utf-8') as log:
            while ok and (args.max_frames is None or count < args.max_frames):
                t = count/fps
                tick = time.perf_counter()
                result = model.track(frame, persist=True, tracker=str(ROOT/'configs/bytetrack.yaml'),
                                     device=args.device, imgsz=args.imgsz, conf=args.conf,
                                     classes=class_ids, verbose=False)[0]
                inference_ms.append((time.perf_counter()-tick)*1000)
                detections = []
                if result.boxes is not None and result.boxes.is_track:
                    boxes = result.boxes
                    for box, identity, confidence, category in zip(boxes.xyxy.cpu().tolist(), boxes.id.cpu().tolist(),
                                                                 boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()):
                        detections.append(Detection(int(identity), model.names[int(category)], float(confidence), tuple(box)))
                statuses = engine.update(count,t,detections,w,h)
                active = draw(frame,detections,statuses,config['polygon'],t,args.synthetic_test)
                writer.write(frame)
                if count == 0:
                    cv2.imwrite(str(args.output/'first_frame.jpg'),frame)
                if active and not first_alert_saved:
                    cv2.imwrite(str(args.output/'alert_frame.jpg'),frame)
                    first_alert_saved = True
                log.write(json.dumps({'frame':count,'video_time_s':t,'active_alerts':active,
                                      'detections':[dict(asdict(d),**statuses[d.track_id]) for d in detections]})+'\n')
                alerted_frames += bool(active)
                max_tracks = max(max_tracks,len(detections))
                count += 1
                if count % 60 == 0:
                    print(f'{count} kare işlendi; video zamanı {t:.1f}s; olay sayısı {len(engine.events)}', flush=True)
                ok,frame = capture.read()
    except BaseException as exc:
        error = exc
    finally:
        capture.release()
        if writer is not None:
            try:
                writer.close()
            except Exception as exc:
                if error is None:
                    error = exc
    elapsed = time.perf_counter()-started
    reason = 'processing_error' if error else ('frame_limit' if ok else 'end_of_video')
    engine.close(count/fps,reason)
    summary = {'status':'failed' if error else 'completed','source':str(args.source.resolve()),
               'model':str(args.model.resolve()),'device':args.device,'synthetic_test':args.synthetic_test,
               'time_basis':'frame_index / source_fps (constant FPS assumed)',
               'source_fps':fps,'source_size':[w,h],'processed_frames':count,'processed_duration_s':count/fps,
               'wall_time_s':elapsed,'processing_fps':count/elapsed if elapsed else 0,
               'mean_detection_tracking_ms':sum(inference_ms)/len(inference_ms) if inference_ms else None,
               'alerted_frames':alerted_frames,'events':len(engine.events),'max_simultaneous_tracks':max_tracks,
               'configuration':config,'confidence_threshold':args.conf,'imgsz':args.imgsz,
               'tracker':'ByteTrack; no camera motion compensation',
               'tracked_classes':[model.names[i] for i in class_ids],
               'limitations':['Image region is not metric distance or collision prediction.',
                              'No audio retained. No accuracy/FPS generalization from a synthetic test.',
                              'Missing detection resets dwell time; ID changes may split events.'],
               'error':str(error) if error else None}
    for filename, payload in [('summary.json',summary),('events.json',engine.events)]:
        (args.output/filename).write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    write_report(args.output,summary,engine.events)
    if error:
        raise error
    print(f'Tamamlandı: {count} kare, {len(engine.events)} olay. Rapor: {args.output/"report.html"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=ROOT/'models/yolo11n.pt')
    parser.add_argument('--output',type=Path,required=True,help='Yeni ve henüz var olmayan çıktı klasörü')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/alert.json')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--conf',type=float,default=0.1,help='ByteTrack düşük güvenli eşleştirmeleri de kullanır.')
    parser.add_argument('--max-frames',type=int)
    parser.add_argument('--synthetic-test',action='store_true',help='Teknik test girdisini görüntü ve raporda açıkça işaretler.')
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, FileExistsError) as exc:
        parser.exit(2,f'Hata: {exc}\n')


if __name__ == '__main__':
    main()
