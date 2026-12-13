"""Download a small MODS discovery subset for visual review; never trains.

Source: https://github.com/bborja/mods_evaluation (official download link).
HTTP byte ranges avoid downloading the whole 4.3 GB ZIP. No images are
automatically admitted to training; labels are boxes, not body masks.
"""
import io
import json
import math
from pathlib import Path
import urllib.request
import zipfile
import hashlib
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://data.lmi.link/datasets/mods.zip'


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as response:
            self.size = int(response.headers['Content-Length'])
            if response.headers.get('Accept-Ranges') != 'bytes':
                raise ValueError('Server must support byte ranges.')
        self.position = 0
        self.downloaded = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if not 0 <= self.position <= self.size:
            raise ValueError('Invalid seek.')
        return self.position

    def tell(self):
        return self.position

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.position+n, self.size)
        if end <= self.position:
            return b''
        # A bounded range request must never fall back to a whole-archive read.
        if end-self.position > 30_000_000:
            raise ValueError('Unexpectedly large range; stopping discovery.')
        request = urllib.request.Request(self.url, headers={'Range': f'bytes={self.position}-{end-1}', 'User-Agent': 'SeaGuard-data-discovery'})
        with urllib.request.urlopen(request, timeout=40) as response:
            if response.status != 206:
                raise ValueError('Server ignored byte range; refusing full download.')
            data = response.read(end-self.position+1)
        if len(data) != end-self.position:
            raise ValueError('Incomplete archive range.')
        self.position = end
        self.downloaded += len(data)
        return data


def main():
    from PIL import Image, ImageDraw
    out = ROOT/'Data/mods_discovery_01'
    audit = ROOT/'runs/data_audit/large_ribbed_buoys_01'
    if (out/'discovery.json').exists():
        raise FileExistsError('Discovery output exists; existing sources are protected.')
    payload = json.loads((out/'mods.json').read_text())
    groups = defaultdict(list)
    for sequence in payload['dataset']['sequences']:
        scene = sequence['path'].strip('/').split('/')[0]
        group = scene.split('-')[0]
        if group == 'kope81':
            continue
        choices = []
        for frame in sequence['frames']:
            for obstacle in frame['obstacles']:
                x,y,w,h = obstacle['bbox']
                if obstacle['type'] == 'other' and min(w,h)>=64 and max(w,h)>=96 and .5 <= h/w <= 4:
                    choices.append({'scene': scene, 'source_group': group, 'frame': frame['image_file_name'],
                                    'frame_id':frame['id'], 'instance_id':obstacle['id'], 'bbox':obstacle['bbox'],
                                    'bbox_area':w*h, 'archive_suffix':f'{scene}/frames/{frame["image_file_name"]}'})
        if choices:
            groups[group].extend(sorted(choices,key=lambda x:-x['bbox_area'])[:1])
    selected = []
    for group, choices in sorted(groups.items()):
        # At most two different sequences from one recording family.
        selected.extend(sorted(choices,key=lambda x:-x['bbox_area'])[:2])
    remote = RemoteZip(URL)
    records = []
    with zipfile.ZipFile(remote) as archive:
        names = archive.namelist()
        (out/'archive_index.json').write_text(json.dumps({'url':URL,'archive_bytes':remote.size,'members':names},indent=2))
        print('Archive indexed:',len(names),'members; candidates:',len(selected),flush=True)
        for row in selected:
            matches = [name for name in names if name.endswith(row['archive_suffix'])]
            if len(matches)!=1:
                raise ValueError(f'Ambiguous member: {row["archive_suffix"]}')
            member = matches[0]
            data = archive.read(member)  # zipfile also verifies the entry CRC.
            identifier = row['scene']+'__'+Path(row['frame']).stem
            destination = out/'images'/(identifier+'.jpg')
            destination.parent.mkdir(exist_ok=True)
            if destination.exists():
                raise FileExistsError(destination)
            destination.write_bytes(data)
            image = Image.open(io.BytesIO(data)).convert('RGB');image.load()
            x,y,w,h = row['bbox'];pad=round(max(w,h)*.2)
            box=[max(0,x-pad),max(0,y-pad),min(image.width,x+w+pad),min(image.height,y+h+pad)]
            (audit/'mods_crops').mkdir(exist_ok=True)
            image.crop(box).save(audit/'mods_crops'/(identifier+'.png'))
            records.append({**row,'id':identifier,'source_image':destination.relative_to(ROOT).as_posix(),
                            'archive_member':member,'source_sha256':hashlib.sha256(data).hexdigest(),
                            'resolution':list(image.size),'review':'pending visual review; other includes non-buoys',
                            'role':'quarantine_unassigned','training_inclusion':False,
                            'annotation_status':'official bbox only; dense body mask required'})
            print('Downloaded',len(records),'/',len(selected),identifier,flush=True)
    for page in range(math.ceil(len(records)/12)):
        subset = records[page*12:(page+1)*12]
        sheet=Image.new('RGB',(1200,math.ceil(len(subset)/4)*275),'#18212b');draw=ImageDraw.Draw(sheet)
        for j,r in enumerate(subset):
            im=Image.open(audit/'mods_crops'/(r['id']+'.png'));im.thumbnail((290,220))
            x=j%4*300;y=j//4*275;sheet.paste(im,(x+(300-im.width)//2,y+50))
            draw.text((x+3,y+3),f'{page*12+j}: {r["scene"][:29]}',fill='white')
            draw.text((x+3,y+20),f'{r["frame"]} bbox {r["bbox"][2]}x{r["bbox"][3]}',fill='white')
        sheet.save(audit/f'mods_large_{page+1}.jpg')
    report={'source_page':'https://github.com/bborja/mods_evaluation','url':URL,
            'archive_bytes':remote.size,'bytes_read_from_archive':remote.downloaded,'training_started':False,
            'policy':'Discovery quarantine only. Exposed sources are development data, not a fresh blind benchmark. No train/val assignment until cross-dataset filming overlap reviewed. kope81 excluded.',
            'records':records}
    (out/'discovery.json').write_text(json.dumps(report,indent=2))
    print('DONE: selected files only; downloaded archive bytes',remote.downloaded,flush=True)


if __name__=='__main__': main()
