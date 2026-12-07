"""Eğitilmiş LaRS modelini doğrular; COCO/LaRS sınıf karışıklığını reddeder."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR',str(ROOT/'.ultralytics'))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'runs/matplotlib'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=ROOT/'datasets/lars_detection/data.yaml')
    parser.add_argument('--output',type=Path,required=True,help='Yeni çıktı klasörü')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--imgsz',type=int,default=960)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--integration-only',action='store_true',help='Teknik kontrol modelinin sonuçlarını başarı iddiasından ayırır.')
    args = parser.parse_args()
    if not args.model.is_file() or not args.data.is_file():
        parser.error('Model ve data.yaml yerelde bulunmalı.')
    from ultralytics import YOLO
    from ultralytics.utils import YAML
    data = YAML.load(str(args.data))
    names = data['names']
    expected = dict(enumerate(names)) if isinstance(names,list) else names
    model = YOLO(str(args.model))
    if model.names != expected:
        parser.error(f'Model ve veri sınıfları eşleşmiyor. Model: {model.names}; veri: {expected}. COCO modeli doğrudan LaRS metrikleriyle değerlendirilemez.')
    if args.output.exists():
        parser.error('Çıktı klasörü zaten var; yeni --output seç.')
    if ('integration' in str(args.model) or 'smoke' in str(args.model)) and not args.integration_only:
        parser.error('Teknik kontrol modelinde --integration-only zorunlu; bu model başarı ölçümü için eğitilmedi.')
    args.output.mkdir(parents=True)
    metrics = model.val(data=str(args.data.resolve()),split='val',device=args.device,
                        imgsz=args.imgsz,batch=args.batch,workers=0,plots=True,
                        project=str(args.output.resolve().parent),name=args.output.name,exist_ok=True)
    payload = {'integration_only':args.integration_only,'model':str(args.model.resolve()),
               'split':'filtered LaRS val; not official benchmark',
               'metrics':{k:float(v) for k,v in metrics.results_dict.items()},
               'per_class':metrics.summary(),
               'note':'Technical test only; not a trained project result.' if args.integration_only else 'Validation set is used for model selection; independent video evaluation remains necessary.'}
    (args.output/'evaluation.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'Kaydedildi: {args.output/"evaluation.json"}')


if __name__ == '__main__':
    main()
