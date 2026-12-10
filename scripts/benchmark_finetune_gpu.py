"""Short disposable CUDA training-step benchmark; never saves model weights."""
import argparse
import gc
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset, Subset
from maritime.manifest_data import ManifestSegmentation, balanced_sampler, sha256, validate_split_separation
from maritime.segmentation import load_checkpoint, segmentation_loss
from maritime.seg_metrics import confusion_matrix, summarize


def measure_case(batch, args, train, validation):
    gc.collect(); torch.cuda.empty_cache()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    model, checkpoint = load_checkpoint(args.model, 'cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
    train.augment = True
    loader = iter(DataLoader(train, batch_size=batch, sampler=balanced_sampler(train, 42, args.crop_probability, args.crop_sampling), num_workers=0))
    times = []
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(args.warmup + args.steps):
        torch.cuda.synchronize(); start = time.perf_counter()
        images, targets = next(loader)
        images, targets = images.to('cuda'), targets.to('cuda')
        optimizer.zero_grad(set_to_none=True)
        loss = segmentation_loss(model(images), targets)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite benchmark loss.')
        loss.backward(); optimizer.step()
        torch.cuda.synchronize(); elapsed = time.perf_counter() - start
        if step >= args.warmup:
            times.append(elapsed)
        if (step + 1) % 10 == 0:
            print(f'batch={batch}, disposable step {step+1}/{args.warmup+args.steps}', flush=True)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    # Evenly spread validation samples include both original frames and focused crops.
    count = min(len(validation), batch * 12)
    indices = np.linspace(0, len(validation)-1, count, dtype=int).tolist()
    val_loader = DataLoader(Subset(validation, indices), batch_size=batch, num_workers=0)
    model.eval(); val_images = 0
    torch.cuda.synchronize(); start = time.perf_counter()
    with torch.inference_mode():
        for images, targets in val_loader:
            images, targets = images.to('cuda'), targets.to('cuda')
            logits = model(images)
            value = segmentation_loss(logits, targets)
            if not torch.isfinite(value):
                raise RuntimeError('Non-finite benchmark validation loss.')
            # Include CPU transfer and metric computation used by the real trainer.
            summarize(confusion_matrix(logits.argmax(1).cpu().numpy(), targets.cpu().numpy()))
            val_images += len(images)
    torch.cuda.synchronize(); validation_seconds = time.perf_counter() - start
    mean = statistics.mean(times)
    train_epoch = math.ceil(len(train)/batch) * mean
    val_pass = len(validation) * validation_seconds / val_images
    estimate = 10 * (train_epoch + val_pass) + val_pass
    result = {'batch': batch, 'status': 'passed', 'precision': 'float32; AMP disabled; same as current trainer',
              'warmup_steps': args.warmup, 'measured_steps': args.steps,
              'disposable_optimizer_steps': args.warmup + args.steps,
              'mean_step_s': mean, 'median_step_s': statistics.median(times),
              'min_step_s': min(times), 'max_step_s': max(times),
              'training_images_per_s': batch / mean,
              'peak_allocated_mib': allocated / 1024**2, 'peak_reserved_mib': reserved / 1024**2,
              'validation_sample_images': val_images, 'validation_images_per_s': val_images/validation_seconds,
              'estimated_training_epoch_s': train_epoch, 'estimated_full_plus_focused_val_s': val_pass,
              'estimated_10_epochs_with_initial_baseline_s': estimate,
              'estimate_note': 'Extrapolation from short samples, includes loading/transforms/transfers and metrics; excludes startup/hash checks and checkpoint IO. Thermal throttling, power mode, IO and other apps can change long-run speed.'}
    del model, optimizer, loader, images, targets, logits, loss
    gc.collect(); torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package', type=Path, default=ROOT/'datasets/buoy_finetune_v1')
    p.add_argument('--model', type=Path, default=ROOT/'runs/segmentation/lars_v1/best.pt')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=30)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--crop-probability', type=float, default=0.25)
    p.add_argument('--crop-sampling', choices=('parent_image', 'legacy_source_group'), default='parent_image')
    args = p.parse_args()
    if not 5 <= args.steps <= 100 or not 1 <= args.warmup <= 10:
        p.error('Use 5–100 measured steps and 1–10 warmup steps, never a full epoch.')
    if args.output.exists():
        p.error('Choose a new output directory.')
    if not torch.cuda.is_available():
        p.error('CUDA must be available; no CPU fallback.')
    before = sha256(args.model)
    _, checkpoint = load_checkpoint(args.model, 'cpu')
    if checkpoint.get('integration_only') is not False:
        p.error('A full-training checkpoint is required.')
    size = tuple(checkpoint['input_size'])
    print('Verifying prepared package...', flush=True)
    train = ManifestSegmentation(args.package/'train_manifest.json', 'train', size)
    val = ManifestSegmentation(args.package/'val_manifest.json', 'val', size, kind='full')
    crops = ManifestSegmentation(args.package/'val_manifest.json', 'val', size, kind='buoy_crop')
    validate_split_separation(train, val, crops)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(0), 'total_memory_mib': torch.cuda.get_device_properties(0).total_memory/1024**2,
              'input_hw': size, 'source_checkpoint_sha256': before,
              'crop_probability': args.crop_probability, 'crop_sampling': args.crop_sampling,
              'source_manifest_sha256': {'train': train.manifest_sha256, 'val': val.manifest_sha256},
              'full_training_started': False, 'model_files_written': False,
              'method': 'Independent in-memory copy reloaded from same checkpoint per batch size. Short forward/backward/AdamW steps; updates discarded. No epochs or checkpoint saves.', 'cases': []}
    for batch in [1, 2]:
        try:
            result = measure_case(batch, args, train, ConcatDataset([val, crops]))
        except torch.cuda.OutOfMemoryError as exc:
            result = {'batch': batch, 'status': 'out_of_memory', 'error': str(exc)}
        report['cases'].append(result)
        gc.collect(); torch.cuda.empty_cache()
        report['source_checkpoint_unchanged'] = sha256(args.model) == before
        assert report['source_checkpoint_unchanged']
        (args.output/'benchmark.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(result, indent=2), flush=True)
    print('Benchmark complete. No model checkpoint was saved.', flush=True)


if __name__ == '__main__':
    main()
