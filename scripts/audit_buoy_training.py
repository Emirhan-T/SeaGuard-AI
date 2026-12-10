"""Read-only checkpoint inference and label audit; never creates an optimizer."""
from pathlib import Path
import json
import sys
from collections import Counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageEnhance
import torch
from maritime.manifest_data import ManifestSegmentation, balanced_sampler, sha256
from maritime.seg_data import letterbox
from maritime.segmentation import load_checkpoint, segmentation_loss
from maritime.seg_inference import predict_probabilities


def metrics(pred, mask):
    body, water = mask == 0, mask == 1
    return {'body_pixels': int(body.sum()), 'water_pixels': int(water.sum()),
            'missed_body_fraction': float((pred[body] != 0).mean()),
            'water_as_obstacle_fraction': float((pred[water] == 0).mean())}


def main():
    out = ROOT / 'runs/experiments/buoy_training_audit_v2_3ep_01'
    if out.exists():
        raise FileExistsError(out)
    config = json.loads((ROOT/'runs/segmentation/buoy_finetune_v2_3ep_01/config.json').read_text())
    paths = {'old': ROOT/'runs/segmentation/lars_v1/best.pt',
             'last': ROOT/'runs/segmentation/buoy_finetune_v2_3ep_01/last.pt'}
    hashes = {k: sha256(p) for k, p in paths.items()}
    assert hashes['old'] == config['parent_checkpoint_sha256']
    ds = ManifestSegmentation(ROOT/'datasets/buoy_finetune_v2/train_manifest.json', 'train', config['input_size'])
    assert ds.manifest_sha256 == config['manifests']['train']
    selected = [i for i, r in enumerate(ds.records) if r['source_group'] == 'modd2_kope71']
    assert len(selected) == 6
    annotations = json.loads((ROOT/'datasets/dark_buoy_annotations_v1/annotations.json').read_text())['annotations']
    checks = []
    for i in selected:
        r = ds.records[i]
        im = Image.open(ROOT/r['image']).convert('RGB')
        mask = Image.open(ROOT/r['mask']).convert('L')
        stem = Path(r['image']).stem
        source = Image.open(ROOT/annotations[stem]['source_path']).convert('RGB')
        full_mask = Image.open(ROOT/f'datasets/dark_buoy_annotations_v1/masks/{stem}.png')
        assert sha256(ROOT/annotations[stem]['source_path']) == annotations[stem]['source_sha256']
        assert sha256(ROOT/f'datasets/dark_buoy_annotations_v1/masks/{stem}.png') == annotations[stem]['mask_sha256']
        if r['kind'] == 'buoy_crop':
            source = source.crop(r['crop_xyxy']); full_mask = full_mask.crop(r['crop_xyxy'])
        assert np.array_equal(im, source) and np.array_equal(mask, full_mask)
        x, y = ds[i]
        ex, ey, geom = letterbox(im, mask, config['input_size'])
        assert torch.equal(x, ex) and torch.equal(y, ey)
        assert set(y.unique().tolist()) <= {0, 1, 255}
        ds.augment = True
        with patch('maritime.seg_data.random.random', return_value=0.), patch('maritime.seg_data.random.uniform', return_value=1.1):
            ax, ay = ds[i]
        expected_x, expected_y, _ = letterbox(ImageEnhance.Brightness(ImageOps.mirror(im)).enhance(1.1), ImageOps.mirror(mask), config['input_size'])
        assert torch.equal(ax, expected_x) and torch.equal(ay, expected_y)
        ds.augment = False
        checks.append({'index': i, 'frame': stem, 'kind': r['kind'], 'image_mask_exact_match': True,
                       'loader_letterbox_exact_match': True, 'paired_augmentation_exact_match': True,
                       'geometry': geom, 'input_label_counts': {str(v): int((y==v).sum()) for v in (0, 1, 255)}})
    sampler = balanced_sampler(ds, config['seed'], config['crop_probability'], config['crop_sampling'])
    draws = [Counter(iter(sampler)) for _ in range(config['epochs'])]
    for c in checks:
        c['expected_draws_per_epoch'] = float(sampler.weights[c['index']]/sampler.weights.sum()*len(ds))
        c['replayed_sampler_draws_by_epoch'] = [d[c['index']] for d in draws]
    out.mkdir(parents=True)
    results, predictions = [], {}
    for label, path in paths.items():
        model, cp = load_checkpoint(path, 'cuda')
        model.eval()
        if label == 'last':
            assert cp['finetune_epoch'] == 3 and cp['train_manifest_sha256'] == ds.manifest_sha256
        with torch.inference_mode():
            for i in selected:
                r = ds.records[i]
                im = Image.open(ROOT/r['image']).convert('RGB'); mask = np.asarray(Image.open(ROOT/r['mask']))
                pred = predict_probabilities(model, im, cp['input_size'], 'cuda').argmax(0)
                predictions[label, i] = pred
                x, y = ds[i]; logits = model(x[None].cuda())
                assert not model.training and torch.isfinite(logits).all()
                loss = segmentation_loss(logits, y[None].cuda())
                results.append({'model': label, 'frame': Path(r['image']).stem, 'kind': r['kind'],
                                'native': metrics(pred, mask),
                                'training_input_grid': metrics(logits.argmax(1)[0].cpu().numpy(), y.numpy()),
                                'eval_loss': float(loss)})
        del model
        torch.cuda.empty_cache()
    html = '<!doctype html><meta charset="utf-8"><title>Buoy training audit</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto}img{max-width:100%}td,th{padding:8px;border:1px solid #aaa}table{border-collapse:collapse}</style><h1>Training image audit</h1><p>Inference only. Green = correctly detected body; red = missed body; orange = labelled water predicted obstacle; blue = correctly predicted water; grey tint = ignored/unlabelled. Manual draft labels, not an independent test.</p>'
    html += '<table><tr><th>Frame</th><th>View</th><th>Model</th><th>Missed body %</th><th>Water as obstacle %</th></tr>'
    for row in results:
        html += f'<tr><td>{row["frame"]}</td><td>{row["kind"]}</td><td>{row["model"]}</td><td>{100*row["native"]["missed_body_fraction"]:.2f}</td><td>{100*row["native"]["water_as_obstacle_fraction"]:.2f}</td></tr>'
    html += '</table>'
    for i in selected:
        r = ds.records[i]; stem = Path(r['image']).stem
        im = Image.open(ROOT/r['image']).convert('RGB'); rgb = np.asarray(im)
        mask = np.asarray(Image.open(ROOT/r['mask']))
        variants = [('SOURCE', im)]
        ref = rgb.copy(); ref[mask==0] = [40,220,70]; ref[mask==1] = [40,150,240]
        ref[mask==255] = (ref[mask==255]*.4+100).astype(np.uint8)
        variants.append(('LABEL: green body, blue water', Image.fromarray(ref)))
        for label in paths:
            pred = predictions[label, i]; paint = rgb.copy()
            paint[(mask==0)&(pred==0)] = [40,220,70]
            paint[(mask==0)&(pred!=0)] = [255,45,60]
            paint[(mask==1)&(pred==0)] = [255,160,20]
            paint[(mask==1)&(pred!=0)] = [40,150,240]
            paint[mask==255] = (paint[mask==255]*.4+100).astype(np.uint8)
            variants.append((label, Image.fromarray(paint)))
        sheet = Image.new('RGB', (1200, 400), '#18212b'); draw = ImageDraw.Draw(sheet)
        for j, (title, view) in enumerate(variants):
            if r['kind'] == 'full': view = view.crop(annotations[stem]['crop'])
            view.thumbnail((290,350), Image.Resampling.NEAREST)
            sheet.paste(view, (j*300+(300-view.width)//2,40)); draw.text((j*300+5,10), title, fill='white')
        filename = f'{stem}_{r["kind"]}.png'; sheet.save(out/filename)
        html += f'<h2>{stem} / {r["kind"]}</h2><img src="{filename}">'
    assert all(sha256(p)==hashes[k] for k,p in paths.items())
    report = {'training_started': False, 'optimizer_created': False, 'checkpoint_hashes_unchanged': hashes,
              'label_checks': checks, 'measurements': results,
              'sampler_note': 'Deterministic replay of the saved seed and current sampler, not a historical per-step training log.',
              'scope': 'Three training images in full and crop views. Water metric uses reviewed local water only; ignored pixels excluded. eval() inference, no optimizer/backward.'}
    (out/'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out/'report.html').write_text(html+'<p><a href="audit.json">Full checks and measurements</a></p>', encoding='utf-8')
    print(json.dumps({'measurements': results, 'checks': checks}, indent=2), flush=True)


if __name__ == '__main__':
    main()
