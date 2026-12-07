"""Paketleri ve aygıtları kontrol et; istenirse GPU zorunlu tut."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda',action='store_true')
    parser.add_argument('--require-mps',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    report = {'python':sys.version.split()[0],'system':platform.platform(),'architecture':platform.machine(),'packages':{}}
    print('Python:',report['python'],'| Sistem:',report['system'],report['architecture'])
    for package in ('ultralytics','torch','torchvision','opencv-python','lap','scipy','imageio-ffmpeg'):
        try:
            report['packages'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report['packages'][package] = None
        print(package,report['packages'][package] or 'KURULU DEĞİL')
    try:
        import torch
    except ImportError:
        raise SystemExit('Önce requirements.txt paketlerini kurun.')
    report['mps'] = torch.backends.mps.is_available()
    report['cuda'] = torch.cuda.is_available()
    print('Apple MPS:',report['mps'])
    print('CUDA:',report['cuda'])
    for device,available in [('cuda',report['cuda']),('mps',report['mps'])]:
        if available:
            if device == 'cuda':
                report['gpu_name'] = torch.cuda.get_device_name(0)
                print('GPU:',report['gpu_name'])
            x = torch.ones((64,64),device=device)
            value = (x @ x).mean().item()
            report[f'{device}_matrix_check'] = value
            print(f'{device.upper()} hesaplama kontrolü:',value)
            if value != 64.0:
                raise SystemExit('GPU hesaplama kontrolü beklenen değeri vermedi.')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    if args.require_cuda and not report['cuda']:
        raise SystemExit('CUDA gerekli fakat kullanılamıyor. Eğitim başlatılmadı.')
    if args.require_mps and not report['mps']:
        raise SystemExit('MPS gerekli fakat bu oturumda kullanılamıyor.')


if __name__ == '__main__':
    main()
