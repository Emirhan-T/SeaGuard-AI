"""Fine-tune an existing MarineSegNet checkpoint using a prepared manifest package."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from maritime.manifest_data import ManifestSegmentation, QuotaSampler, balanced_sampler, sampling_distribution, sha256, validate_split_separation
from maritime.segmentation import load_checkpoint, choose_device, segmentation_loss, CLASSES, ARCHITECTURE
from maritime.seg_metrics import confusion_matrix, summarize


def evaluate(model, dataset, batch, device):
    model.eval()
    matrix = np.zeros((3, 3), dtype=np.int64)
    total_loss = 0.
    with torch.inference_mode():
        for images, targets in DataLoader(dataset, batch_size=batch, num_workers=0):
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = segmentation_loss(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite evaluation loss.')
            total_loss += loss.item() * len(images)
            matrix += confusion_matrix(logits.argmax(1).cpu().numpy(), targets.cpu().numpy())
    return {'loss': total_loss / len(dataset), **summarize(matrix)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, default=ROOT / 'datasets/buoy_finetune_v1')
    p.add_argument('--model', type=Path, default=ROOT / 'runs/segmentation/lars_v1/best.pt')
    p.add_argument('--output', type=Path, required=True, help='A new directory; existing output is never overwritten.')
    p.add_argument('--epochs', type=int, default=10, help='Additional epochs, not total lifetime epochs.')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.0001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--crop-probability', type=float, default=0.25,
                   help='Expected crop share (default 25%%; remaining draws use full frames).')
    p.add_argument('--crop-sampling', choices=('parent_image', 'legacy_source_group'), default='parent_image',
                   help='Balance crops by parent image; legacy mode is only for reproducing the first experiment.')
    p.add_argument('--device', default='auto')
    p.add_argument('--sampling-plan', type=Path, help='Optional manifest-bound fixed pool quotas; replaces crop probability/sampling options.')
    p.add_argument('--dry-run', action='store_true', help='Verify files, sampler and forward passes; no optimizer or training.')
    return p


def run(args):
    if args.output.exists():
        raise FileExistsError('Output already exists; choose a new directory.')
    if min(args.epochs, args.batch) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError('Epochs, batch and learning rate must be positive and finite.')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = choose_device(args.device)
    model, parent = load_checkpoint(args.model, device)
    if parent.get('integration_only') is not False:
        raise ValueError('Fine-tuning requires a full-training checkpoint, not a smoke model.')
    size = tuple(parent['input_size'])
    parent_hash = sha256(args.model)
    print('Verifying package hashes and source separation...', flush=True)
    train = ManifestSegmentation(args.package / 'train_manifest.json', 'train', size)
    val = ManifestSegmentation(args.package / 'val_manifest.json', 'val', size, kind='full')
    focused_val = ManifestSegmentation(args.package / 'val_manifest.json', 'val', size, kind='buoy_crop')
    validate_split_separation(train, val, focused_val)
    plan = None
    if args.sampling_plan is not None:
        plan = json.loads(args.sampling_plan.read_text(encoding='utf-8'))
        sampler = QuotaSampler(train, plan, args.seed)
    else:
        sampler = balanced_sampler(train, args.seed, args.crop_probability, args.crop_sampling)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    configuration.update(architecture=ARCHITECTURE, classes=CLASSES, input_size=list(size),
                         base_channels=parent['base_channels'], device_used=device,
                         torch_version=str(torch.__version__), initialization='own_trained_checkpoint',
                         parent_checkpoint_sha256=parent_hash, parent_epoch=parent['epoch'],
                         optimizer_policy='new AdamW; parent optimizer is not restored (fine-tune, not exact resume)',
                         manifests={'train': train.manifest_sha256, 'val': val.manifest_sha256},
                         train_samples=dict(Counter(r['kind'] for r in train.records)),
                         validation_full_frames=len(val), validation_focused_crops=len(focused_val),
                         sampling=f'Expected {1-args.crop_probability:.0%} full frames, {args.crop_probability:.0%} crops; crop units={args.crop_sampling}; replacement; one epoch = len(train) draws.',
                         sampling_distribution=sampling_distribution(train, sampler.weights),
                         best_model_selection='full-frame val mean IoU; focused val reported separately; starting model retained if no improvement')
    if plan is not None:
        configuration.update(sampling='Fixed epoch pool quotas; balanced parent cycles within pools; all draws shuffled.',
                             sampling_plan_sha256=sha256(args.sampling_plan), sampling_plan=plan,
                             sampling_pool_quotas=sampler.quotas,
                             crop_options_overridden_by_sampling_plan=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'config.json').write_text(json.dumps(configuration, indent=2) + '\n')
    if args.dry_run:
        checks = []
        # No optimizer is created in this branch. Both train sample types and both val views are checked.
        cases = [(train, next(i for i, r in enumerate(train.records) if r['kind'] == kind), kind)
                 for kind in ('full', 'buoy_crop')] + [(val, 0, 'val_full'), (focused_val, 0, 'val_crop')]
        model.eval()
        with torch.inference_mode():
            for dataset, index, label in cases:
                image, target = dataset[index]
                logits = model(image[None].to(device))
                loss = segmentation_loss(logits, target[None].to(device))
                if logits.shape != (1, 3, *size) or not torch.isfinite(logits).all() or not torch.isfinite(loss):
                    raise RuntimeError('Dry-run forward check failed.')
                checks.append({'sample': label, 'logits_shape': list(logits.shape), 'loss': loss.item()})
        draws = list(iter(sampler))
        counts = Counter(train.records[i]['kind'] for i in draws)
        if sha256(args.model) != parent_hash:
            raise RuntimeError('Parent checkpoint changed.')
        report = {'training_started': False, 'optimizer_created': False, 'optimizer_steps': 0,
                  'parent_checkpoint_unchanged': True, 'forward_checks': checks,
                  'one_epoch_sampler_draw_counts': dict(counts), 'config': configuration}
        (args.output / 'dry_run.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: report[k] for k in ('training_started', 'optimizer_steps', 'forward_checks', 'one_epoch_sampler_draw_counts')}, indent=2), flush=True)
        return report
    # Only a non-dry-run invocation can enter the training branch below.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    baseline = {'full': evaluate(model, val, args.batch, device),
                'focused_crops': evaluate(model, focused_val, args.batch, device)}
    (args.output / 'baseline.json').write_text(json.dumps(baseline, indent=2) + '\n')
    best = baseline['full']['mean_iou']
    if best is None:
        raise RuntimeError('No valid full-frame baseline score.')

    def save_checkpoint(path, epoch, additional_epoch, metrics):
        checkpoint = {'architecture': ARCHITECTURE, 'classes': CLASSES,
                      'base_channels': parent['base_channels'], 'input_size': list(size),
                      'integration_only': False, 'epoch': epoch, 'finetune_epoch': additional_epoch,
                      'model_state': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                      'optimizer_state': optimizer.state_dict(), 'metrics': metrics,
                      'seed': args.seed, 'initialization': 'own_trained_checkpoint',
                      'parent_checkpoint_sha256': parent_hash, 'parent_epoch': parent['epoch'],
                      'train_manifest_sha256': train.manifest_sha256, 'val_manifest_sha256': val.manifest_sha256}
        torch.save(checkpoint, path)

    # Retain the starting model as best until full-frame validation actually improves.
    save_checkpoint(args.output / 'best.pt', parent['epoch'], 0, baseline['full'])
    train.augment = True
    loader = DataLoader(train, batch_size=args.batch, sampler=sampler, num_workers=0)
    started = time.perf_counter()
    for additional_epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = 0.
        for step, (images, targets) in enumerate(loader, 1):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), targets)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss.')
            loss.backward(); optimizer.step()
            loss_sum += loss.item() * len(images)
            if step % 25 == 0:
                print(f'fine-tune epoch {additional_epoch}/{args.epochs}, batch {step}/{len(loader)}, loss={loss.item():.4f}', flush=True)
        full = evaluate(model, val, args.batch, device)
        focused = evaluate(model, focused_val, args.batch, device)
        epoch = parent['epoch'] + additional_epoch
        row = {'epoch': epoch, 'finetune_epoch': additional_epoch, 'train_loss': loss_sum / len(sampler),
               'full_validation': full, 'focused_crop_validation': focused,
               'elapsed_s': time.perf_counter() - started}
        with (args.output / 'history.jsonl').open('a') as handle:
            handle.write(json.dumps(row) + '\n')
        save_checkpoint(args.output / 'last.pt', epoch, additional_epoch, full)
        if full['mean_iou'] is not None and full['mean_iou'] > best:
            best = full['mean_iou']
            save_checkpoint(args.output / 'best.pt', epoch, additional_epoch, full)
        print(f'fine-tune epoch={additional_epoch} full mIoU={full["mean_iou"]} focused mIoU={focused["mean_iou"]}', flush=True)
    return {'training_started': True, 'best_full_validation_miou': best}


if __name__ == '__main__':
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        p.exit(2, f'Error: {exc}\n')
