"""Fetch the eight frozen MODS source frames used by the manual masks.

Only selected JPG members are read from the official archive using HTTP byte
ranges. The full 4.3 GB archive is never downloaded. Existing files are only
accepted when their SHA-256 matches the frozen mask configuration.
"""
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

from discover_large_buoys import RemoteZip, URL as ARCHIVE_URL

ROOT = Path(__file__).resolve().parents[1]
METADATA_URL = 'https://raw.githubusercontent.com/bborja/mods_evaluation/master/gt_data/mods.json'
METADATA_SHA256 = 'af4135e8e99b472365244ae592249b0723ddadb16811e3480fd6b665128f2cdd'
OUTPUT = ROOT / 'Data/mods_discovery_01'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    from PIL import Image
    config = json.loads((ROOT / 'configs/large_buoy_masks_v1.json').read_text(encoding='utf-8'))
    request = urllib.request.Request(METADATA_URL, headers={'User-Agent': 'SeaGuard-AI-source-fetch'})
    with urllib.request.urlopen(request, timeout=60) as response:
        metadata_bytes = response.read(30_000_001)
    if len(metadata_bytes) > 30_000_000:
        raise ValueError('MODS metadata exceeded the 30 MB safety limit.')
    metadata_hash = sha256(metadata_bytes)
    if metadata_hash != METADATA_SHA256:
        raise ValueError(f'MODS metadata SHA-256 changed: {metadata_hash}')
    payload = json.loads(metadata_bytes)

    wanted = {row['id']: row for row in config['records']}
    indexed = {}
    for sequence in payload['dataset']['sequences']:
        scene = sequence['path'].strip('/').split('/')[0]
        for frame in sequence['frames']:
            frame_name = frame['image_file_name']
            identifier = f'{scene}__{Path(frame_name).stem}'
            if identifier not in wanted:
                continue
            # A frame may contain many tiny MODS detections. Match the target
            # box against the manually frozen ROI instead of assuming a single
            # obstacle in the frame.
            rx1, ry1, rx2, ry2 = wanted[identifier]['roi']
            ranked = []
            for obstacle in frame['obstacles']:
                if obstacle['type'] != 'other':
                    continue
                x, y, w, h = obstacle['bbox']
                intersection = max(0, min(rx2, x+w)-max(rx1, x)) * max(0, min(ry2, y+h)-max(ry1, y))
                ranked.append((intersection / max(1, w*h), obstacle))
            ranked.sort(key=lambda item: item[0], reverse=True)
            if not ranked or ranked[0][0] < 0.95 or (len(ranked) > 1 and ranked[0][0] == ranked[1][0]):
                raise ValueError(f'{identifier}: could not uniquely match the selected box to its frozen ROI')
            obstacle = ranked[0][1]
            indexed[identifier] = {
                'id': identifier, 'scene': scene, 'source_group': scene.split('-')[0],
                'frame': frame_name, 'frame_id': frame['id'],
                'instance_id': obstacle['id'], 'bbox': obstacle['bbox'],
                'archive_suffix': f'{scene}/frames/{frame_name}',
            }
    if set(indexed) != set(wanted):
        raise ValueError(f'MODS metadata missing selected IDs: {sorted(set(wanted)-set(indexed))}')

    OUTPUT.mkdir(parents=True, exist_ok=True)
    image_dir = OUTPUT / 'images'
    image_dir.mkdir(exist_ok=True)
    archive = RemoteZip(ARCHIVE_URL)
    records = []
    with zipfile.ZipFile(archive) as zf:
        member_names = set(zf.namelist())
        for identifier, record in indexed.items():
            matches = [name for name in member_names if name.endswith(record['archive_suffix'])]
            if len(matches) != 1:
                raise ValueError(f'{identifier}: expected one archive member, got {len(matches)}')
            destination = image_dir / f'{identifier}.jpg'
            expected = wanted[identifier]['source_sha256']
            if destination.exists():
                data = destination.read_bytes()
            else:
                data = zf.read(matches[0])  # zipfile verifies the member CRC.
            actual = sha256(data)
            if actual != expected:
                raise ValueError(f'{identifier}: source SHA-256 mismatch: {actual}')
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.size != (1278, 958):
                    raise ValueError(f'{identifier}: unexpected source size {image.size}')
            if not destination.exists():
                destination.write_bytes(data)
            records.append({**record, 'source_image': destination.relative_to(ROOT).as_posix(),
                            'source_sha256': actual, 'archive_member': matches[0],
                            'role': 'quarantine_unassigned', 'training_inclusion': False})
            print(f'Verified {identifier} {actual}', flush=True)

    manifest = {
        'source_page': 'https://github.com/bborja/mods_evaluation',
        'metadata_url': METADATA_URL, 'metadata_sha256': metadata_hash,
        'archive_url': ARCHIVE_URL, 'archive_bytes': archive.size,
        'bytes_read_from_archive': archive.downloaded,
        'selected_count': len(records), 'training_started': False,
        'training_inclusion': False, 'records': records,
    }
    manifest_path = OUTPUT / 'source_manifest.json'
    encoded = json.dumps(manifest, indent=2, ensure_ascii=False) + '\n'
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding='utf-8'))
        old = {r['id']: (r['source_sha256'], r['archive_member']) for r in prior['records']}
        new = {r['id']: (r['source_sha256'], r['archive_member']) for r in records}
        if prior.get('metadata_sha256') != metadata_hash or old != new:
            raise FileExistsError(f'Existing source manifest differs; preserve it: {manifest_path}')
    else:
        manifest_path.write_text(encoded, encoding='utf-8')
    print(f'Verified {len(records)} selected source frames; range bytes={archive.downloaded}', flush=True)


if __name__ == '__main__':
    main()
