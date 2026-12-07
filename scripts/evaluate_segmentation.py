"""Orijinal çözünürlükte piksel metrikleri ve küçük nesne kapsama ölçümü.

Küçük nesne ölçümü özel bir tanı ölçümüdür; resmî MODS F1 değildir.
Yanlış alarm sayısı için olay etiketli bağımsız video ayrıca gerekir.
"""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageDraw
from maritime.segmentation import load_checkpoint,choose_device
from maritime.seg_data import LaRSSegmentation
from maritime.seg_inference import predict_probabilities,overlay
from maritime.seg_metrics import confusion_matrix,summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=ROOT/'Data')
    p.add_argument('--device',default='auto')
    p.add_argument('--limit',type=int)
    p.add_argument('--allow-smoke-checkpoint',action='store_true')
    args=p.parse_args()
    device=choose_device(args.device)
    model,checkpoint=load_checkpoint(args.model,device)
    if checkpoint['integration_only'] and not args.allow_smoke_checkpoint:
        p.error('Bu yalnızca teknik kontrol modeli. --allow-smoke-checkpoint gerekli.')
    data=LaRSSegmentation(args.data_root,'val',tuple(checkpoint['input_size']),limit=args.limit)
    panoptic_root=args.data_root/'lars_v1.0.0_annotations/val'
    annotations=json.loads((panoptic_root/'panoptic_annotations.json').read_text())
    image_names={im['id']:im['file_name'] for im in annotations['images']}
    segments={image_names[a['image_id']]:a for a in annotations['annotations']}
    args.output.mkdir(parents=True,exist_ok=False)
    matrix=np.zeros((3,3),dtype=np.int64)
    small_total,small_covered=0,0
    started=time.perf_counter()
    for index,(mask_path,image_path) in enumerate(data.pairs):
        with Image.open(image_path) as handle:
            image=handle.convert('RGB')
        with Image.open(mask_path) as handle:
            truth=np.asarray(handle).copy()
        probabilities=predict_probabilities(model,image,checkpoint['input_size'],device)
        prediction=probabilities.argmax(0).astype(np.uint8)
        matrix+=confusion_matrix(prediction,truth)
        ann=segments[image_path.name]
        small=[s for s in ann['segments_info'] if s['category_id'] in (11,12,13,14,15,16,17,19)
               and not s.get('iscrowd',0) and min(s['bbox'][2:])<16]
        if small:
            with Image.open(panoptic_root/'panoptic_masks'/ann['file_name']) as handle:
                rgb=np.asarray(handle.convert('RGB')).astype(np.int32)
            ids=rgb[:,:,0]+rgb[:,:,1]*256+rgb[:,:,2]*65536
            for segment in small:
                valid=(ids==segment['id'])&(truth!=255)
                if valid.any():
                    small_total+=1
                    small_covered+=float((prediction[valid]==0).mean())>=0.5
        if index<3:
            canvas=Image.new('RGB',(image.width*2,image.height+40),(20,25,35))
            canvas.paste(overlay(image,np.where(truth==255,2,truth)),(0,40))
            canvas.paste(overlay(image,prediction),(image.width,40))
            # Ignore bölgeleri gri göster; gökyüzü gibi sunma.
            pixels=np.asarray(canvas).copy()
            pixels[40:,:image.width][truth==255]=[120,120,120]
            canvas=Image.fromarray(pixels)
            draw=ImageDraw.Draw(canvas)
            draw.text((12,12),'GROUND TRUTH | gray=ignore',fill='white')
            draw.text((image.width+12,12),'PREDICTION | TECHNICAL TEST ONLY' if checkpoint['integration_only'] else 'PREDICTION',fill='white')
            canvas.thumbnail((1600,800));canvas.save(args.output/f'preview_{index+1}.jpg')
        if (index+1)%25==0:
            print(f'{index+1}/{len(data)} görüntü değerlendirildi.',flush=True)
    seconds=time.perf_counter()-started
    report={**summarize(matrix),'integration_only':checkpoint['integration_only'],
            'partial_evaluation':args.limit is not None,'images':len(data),'device':device,
            'input_size':checkpoint['input_size'],'evaluation_resolution':'original image; ignore pixels excluded',
            'small_instance_coverage':{'definition':'Dynamic non-crowd instances with shortest original bbox side <16px; covered if >=50% of valid instance pixels predicted obstacle.',
                                       'total':small_total,'covered':int(small_covered),
                                       'recall':small_covered/small_total if small_total else None,
                                       'warning':'Custom diagnostic; not object detection AP or official MODS recall. All-obstacle prediction can achieve 100% here; examine obstacle precision too.'},
            'wall_time_s':seconds,'end_to_end_images_per_s':len(data)/seconds,
            'speed_note':'Includes IO, metrics and previews; not isolated network inference speed.',
            'video_false_alarm_rate':'Not measured; requires annotated independent video.'}
    (args.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Kaydedildi:',args.output/'evaluation.json')


if __name__=='__main__':
    main()
