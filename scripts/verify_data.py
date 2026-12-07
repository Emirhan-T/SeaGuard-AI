"""Windows'a taşınan Data dosyalarını SHA256 ile doğrula; modeli eğitmez."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'reports/data_manifest.json')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    errors = []
    for name,expected in manifest['files'].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            parser.error('Manifest proje dışı yol içeriyor.')
        if not path.is_file():
            errors.append(f'Eksik: {name}')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append(f'İçerik farklı: {name}')
    if errors:
        for error in errors[:20]:
            print(error)
        raise SystemExit(f'{len(errors)} dosya hatası. Eğitim başlatılmadı.')
    print(f"Doğrulandı: {len(manifest['files'])} Data dosyası.")


if __name__ == '__main__':
    main()
