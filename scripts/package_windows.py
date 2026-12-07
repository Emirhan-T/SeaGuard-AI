"""Windows'a taşınacak kod/model paketini ve Data bütünlük listesini oluştur."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'dist/windows_segmentation_code.zip')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Paket zaten var; yeni --output seçin.')
    files = {}
    for path in sorted((ROOT/'Data').rglob('*')):
        if path.is_file() and path.name != '.DS_Store':
            files[str(path.relative_to(ROOT)).replace('\\','/')] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'algorithm':'sha256','file_count':len(files),'files':files,
                'note':'Data is NOT included in the code ZIP. Copy original Data separately, then verify.'}
    manifest_path = ROOT/'reports/data_manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    paths = [ROOT/name for name in ('README.md','requirements.txt','requirements-legacy.txt',
                                    'reports/data_manifest.json','reports/segmentation_audit.json')]
    for directory in ('scripts','maritime','configs','tests','docs'):
        paths.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path,path.relative_to(ROOT).as_posix())
    print(f'Kod/model paketi: {args.output}; {args.output.stat().st_size/1024**2:.1f} MB')
    print(f'Data dosyası: {len(files)}. Data klasörünü ayrıca taşıyın; ZIP içinde değildir.')


if __name__ == '__main__':
    main()
