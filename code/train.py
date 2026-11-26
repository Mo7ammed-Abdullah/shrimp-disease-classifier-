"""Train one model over all folds, optionally distilled from a teacher.

Typical order:
    python train.py --model convnext_tiny                                   # 1. teacher
    python train.py --model mobilenet_v3_small                              # 2. student alone
    python train.py --model mobilenet_v3_small --kd --teacher convnext_tiny # 3. student + KD
Every finished run adds one row to outputs/results_table.csv.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             log_loss, roc_auc_score, roc_curve)
from torch import nn

import config as C
from dataset import (CLASSES, EXCLUDE_FILE, ROOT, SPLIT_FILES, SPLIT_FOLDS, build_cache, check_view, load_excluded,
                     load_table, make_loaders)
from models import MODELS, build_model, default_lr

NUM_CLASSES = len(CLASSES)
OUTPUTS = ROOT / 'outputs'


def outputs_root(split):
    """Grouped-split runs in outputs/, others in outputs_<split>/ (outputs_combined,
    outputs_manual), so runs on different splits never share a results table."""
    return OUTPUTS if split == 'grouped' else ROOT / f'outputs_{split}'


# ---------------------------------------------------------------- settings
def parse_settings():
    p = argparse.ArgumentParser(description='Shrimp disease training with optional distillation.')
    p.add_argument('--model', default=C.MODEL_NAME, choices=list(MODELS))
    p.add_argument('--view', default=C.DATASET_VIEW,
                   choices=['original', 'segmented', 'mixed', 'bgswap', 'bgswap2', 'background'],
                   help="'mixed' = train on original and segmented versions (random per draw); 'bgswap' = also "
                        "paste shrimp onto other training photos' backgrounds; both test on original photos; "
                        "'bgswap2' = class-aware swapping (backgrounds from OTHER classes or synthetic); "
                        "'background' = diagnostic: shrimp blanked out everywhere (train and test)")
    p.add_argument('--kd', action='store_true', default=C.USE_DISTILLATION, help='use distillation')
    p.add_argument('--teacher', default=C.TEACHER_NAME, choices=list(MODELS))
    p.add_argument('--teacher-run', default=C.TEACHER_RUN, help='folder of a finished teacher run')
    p.add_argument('--recipe', default=C.RECIPE, choices=list(C.RECIPES),
                   help='training recipe from config.py; the options below override it')
    p.add_argument('--temperature', type=float, default=None, help='KD temperature')
    p.add_argument('--alpha', type=float, default=None, help='KD weight on the true label')
    p.add_argument('--mixup', type=float, default=None, dest='mixup_prob', help='share of batches mixed')
    p.add_argument('--lr', type=float, default=C.LEARNING_RATE)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--patience', type=int, default=None)
    p.add_argument('--min-epochs', type=int, default=None)
    p.add_argument('--image-size', type=int, default=C.IMAGE_SIZE)
    p.add_argument('--batch-size', type=int, default=C.BATCH_SIZE)
    p.add_argument('--workers', type=int, default=C.NUM_WORKERS)
    p.add_argument('--folds', type=int, nargs='+', default=None, help='default: every fold of the split')
    p.add_argument('--seed', type=int, default=C.SEED,
                   help='random start (head init, data order, augmentation); splits stay fixed')
    # Tuning options; defaults reproduce the earlier runs exactly.
    p.add_argument('--label-smoothing', type=float, default=C.LABEL_SMOOTHING)
    p.add_argument('--weight-decay', type=float, default=C.WEIGHT_DECAY)
    p.add_argument('--ema', type=float, default=0.0,
                   help='weight averaging decay per step, e.g. 0.999 (0 = off); EMA weights are evaluated and saved')
    p.add_argument('--backbone-lr', type=float, default=1.0,
                   help='learning-rate factor for the pretrained backbone (classifier keeps the full rate)')
    p.add_argument('--mix', default='mixup', choices=['mixup', 'cutmix', 'both'],
                   help='how mixed batches are made (share of mixed batches: --mixup)')
    p.add_argument('--tta', action='store_true', help='average each prediction with its mirror image (2x latency)')
    p.add_argument('--select', default='val', choices=['val', 'swap'],
                   help="checkpoint choice: 'val' = validation macro F1; 'swap' = mean of validation macro F1 "
                        "on the original photos and on the same photos with another class's background "
                        "(rewards models that look at the shrimp, not the background)")
    p.add_argument('--refit', action='store_true',
                   help='train on train+val for exactly --epochs (no early stopping); test is untouched')
    p.add_argument('--tag', default='', help='label added to the run name, e.g. a tuning configuration')
    p.add_argument('--split', default='grouped', choices=list(SPLIT_FILES),
                   help="'grouped' = 3-fold paired_splits.csv; 'combined' = 3-fold combined_split.csv "
                        "(both duplicate audits); 'manual' = your one split in manual_split.csv; "
                        "'env' = env_split.csv (test environments never seen in training); "
                        "'final' = final_split.csv (your held-out test + 5-fold CV); "
                        "'cv5' = cv5_split.csv (5-fold CV over the whole dataset); 'cv5s' = the same, "
                        "stratified by class and photo setting; 'folds5' = folds5_split.csv "
                        "(the folds in final_dataset_original_5fold)")
    p.add_argument('--limit', type=int, default=None, help=argparse.SUPPRESS)  # smoke tests only
    a = p.parse_args()
    if a.folds is None:
        a.folds = list(SPLIT_FOLDS[a.split])
    if any(f not in SPLIT_FOLDS[a.split] for f in a.folds):
        a.folds = [f for f in a.folds if f in SPLIT_FOLDS[a.split]] or [1]   # manual split = fold 1 only
    recipe = C.RECIPES[a.recipe]
    for key, recipe_key in (('temperature', 'kd_temperature'), ('alpha', 'kd_alpha'),
                            ('mixup_prob', 'mixup_prob'), ('epochs', 'epochs'),
                            ('patience', 'patience'), ('min_epochs', 'min_epochs')):
        if getattr(a, key) is None:
            setattr(a, key, recipe[recipe_key])
    a.augment, a.mixup_alpha = recipe['augment'], recipe['mixup_alpha']
    if not 0 <= a.mixup_prob <= 1 or not 0 <= a.alpha <= 1 or a.temperature <= 0:
        p.error('--mixup and --alpha must be in [0, 1], --temperature > 0')
    if a.kd and a.teacher == a.model:
        p.error('teacher and student are the same model')
    if C.CACHE_IMAGES and C.CACHE_MAX_SIDE < a.image_size:
        p.error('CACHE_MAX_SIDE must be >= image size')
    if not 0 <= a.ema < 1 or a.backbone_lr <= 0 or not 0 <= a.label_smoothing < 1:
        p.error('--ema must be in [0, 1), --backbone-lr > 0, --label-smoothing in [0, 1)')
    if a.refit and a.epochs is None:
        p.error('--refit needs --epochs (the number of epochs to train on train+val)')
    a.lr = a.lr if a.lr is not None else default_lr(a.model)
    a.run_name = a.model if not a.kd else f'{a.model}__kd-{a.teacher}_T{a.temperature:g}_a{a.alpha:g}'
    if a.recipe != 'baseline':
        a.run_name += f'__{a.recipe}'
    if a.image_size != 256:
        a.run_name += f'__{a.image_size}px'
    if a.select == 'swap':
        a.run_name += '__selswap'
    if a.tag:
        a.run_name += f'__{a.tag}'
    if a.refit:
        a.run_name += '__refit'
    if a.seed != C.SEED:
        a.run_name += f'__seed{a.seed}'
    return a


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_context(device):
    if device.type != 'cuda' or not C.USE_AMP:
        return torch.autocast(device_type='cpu', enabled=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type='cuda', dtype=dtype)


SPLIT = {'name': 'grouped'}   # set in main() from --split


def split_file():
    return SPLIT_FILES[SPLIT['name']]


def split_sha():
    return hashlib.sha1(split_file().read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- teacher
def find_teacher_run(s):
    if s.teacher_run:
        run = Path(s.teacher_run)
        run = run if run.is_absolute() else ROOT / run
    else:
        base = outputs_root(s.split) / s.view / s.teacher
        finished = sorted(d for d in base.glob('*') if (d / 'summary.json').is_file()) if base.is_dir() else []
        if not finished:
            raise FileNotFoundError(
                f'No finished {s.teacher} run for the {s.view} view in {base}.\n'
                f'Train the teacher first:  python train.py --model {s.teacher} --view {s.view}')
        run = finished[-1]
    cfg = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    if cfg['dataset_view'] != s.view or cfg['model'] != s.teacher:
        raise ValueError(f'{run} is a {cfg["model"]}/{cfg["dataset_view"]} run, expected {s.teacher}/{s.view}.')
    if cfg.get('split_sha') != split_sha():
        raise ValueError(f'{run} was trained on a different split file - its folds would leak.')
    if cfg.get('image_size') != s.image_size:
        print(f'NOTE: teacher was trained at {cfg.get("image_size")} px, student runs at {s.image_size} px. '
              f'The teacher will see {s.image_size} px images; check its val accuracy printed below.')
    return run


def load_teacher(run, s, fold, device):
    checkpoint = run / f'fold{fold}' / 'best_model.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Teacher checkpoint missing: {checkpoint}')
    teacher = build_model(s.teacher, NUM_CLASSES, pretrained=False)
    teacher.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    teacher.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def label_loss(logits, target, target_b=None, lam=1.0, smoothing=0.0):
    """Cross-entropy with the true labels; for a mixed batch, the same mix of
    the two images' labels."""
    loss = F.cross_entropy(logits, target, label_smoothing=smoothing)
    if target_b is not None:
        loss = lam * loss + (1 - lam) * F.cross_entropy(logits, target_b, label_smoothing=smoothing)
    return loss


def teacher_loss(student_logits, teacher_logits, T):
    """KL divergence to the teacher's softened probabilities (Hinton et al. 2015)."""
    return F.kl_div(F.log_softmax(student_logits / T, dim=1), F.softmax(teacher_logits / T, dim=1),
                    reduction='batchmean') * (T * T)


def mix_batch(images, target, s):
    """Mixup (Zhang et al. 2018) or CutMix (Yun et al. 2019) on part of the
    batches. The mixed images go to both teacher and student, so the teacher
    judges images it never trained on."""
    if s.mixup_prob <= 0 or len(target) < 2 or random.random() >= s.mixup_prob:
        return images, None, 1.0
    order = torch.randperm(len(target), device=images.device)
    if s.mix == 'cutmix' or (s.mix == 'both' and random.random() < 0.5):
        # Paste a random box from another image; lam = share of the image kept.
        lam = float(np.random.beta(1.0, 1.0))
        h, w = images.shape[-2:]
        ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = random.randrange(h), random.randrange(w)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[order][:, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
        return mixed, target[order], lam
    lam = float(np.random.beta(s.mixup_alpha, s.mixup_alpha))
    return lam * images + (1 - lam) * images[order], target[order], lam


# ---------------------------------------------------------------- train / eval
def train_epoch(model, loader, optimizer, scaler, device, s, teacher=None, ema=None):
    model.train()
    totals = {'loss': 0.0, 'hard': 0.0, 'soft': 0.0}
    count = 0
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        images, target_b, lam = mix_batch(images, target, s)
        with amp_context(device):
            logits = model(images)
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(images)        # same augmented batch as the student
        logits = logits.float()
        hard = label_loss(logits, target, target_b, lam, s.label_smoothing)
        if teacher is not None:
            soft = teacher_loss(logits, teacher_logits.float(), s.temperature)
            loss = s.alpha * hard + (1 - s.alpha) * soft
        else:
            loss, soft = hard, torch.zeros(())
        hard, soft = hard.detach(), soft.detach()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update_parameters(model)
        n = len(target)
        totals['loss'] += loss.item() * n
        totals['hard'] += hard.item() * n
        totals['soft'] += soft.item() * n
        count += n
    return {k: v / count for k, v in totals.items()}


def evaluate(model, loader, device, amp=True, tta=False):
    model.eval()
    labels, probabilities, loss_sum = [], [], 0.0
    precision = amp_context(device) if amp else torch.autocast(device_type=device.type, enabled=False)
    with torch.inference_mode(), precision:
        for images, target in loader:
            images, target = images.to(device), target.to(device)
            logits = model(images).float()
            prob = logits.softmax(1)
            if tta:   # average with the mirror image
                prob = (prob + model(torch.flip(images, dims=[3])).float().softmax(1)) / 2
            loss_sum += F.nll_loss(prob.clamp_min(1e-12).log(), target, reduction='sum').item()
            labels.extend(target.cpu().tolist())
            probabilities.extend(prob.cpu().tolist())
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities /= probabilities.sum(1, keepdims=True)   # exact sums for sklearn
    predictions = probabilities.argmax(1)
    return {'loss': loss_sum / len(labels), 'accuracy': accuracy_score(labels, predictions),
            'macro_f1': f1_score(labels, predictions, average='macro'),
            'labels': labels, 'predictions': predictions, 'probabilities': probabilities}


def scores(result):
    y, pred, prob = result['labels'], result['predictions'], result['probabilities']
    onehot = np.eye(NUM_CLASSES, dtype=int)[y]
    return {'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            'weighted_f1': float(f1_score(y, pred, average='weighted')),
            'macro_auc_ovr': float(roc_auc_score(onehot, prob, average='macro')),
            'log_loss': float(log_loss(y, prob, labels=list(range(NUM_CLASSES)))),
            'brier_multiclass': float(np.mean(np.sum((prob - onehot) ** 2, axis=1)))}


def lr_schedule(epochs, warmup):
    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return factor


# ---------------------------------------------------------------- efficiency
def _latency(net, x, runs, sync):
    with torch.inference_mode():
        for _ in range(10):
            net(x)
        times = []
        for _ in range(runs):
            if sync:
                torch.cuda.synchronize()
            start = time.perf_counter()
            net(x)
            if sync:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def model_stats(model, device, image_size):
    model = copy.deepcopy(model).eval()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    result = {'parameters': sum(p.numel() for p in model.parameters()),
              'checkpoint_size_mb_fp32': buffer.getbuffer().nbytes / 1e6,
              'image_size': image_size}
    sample = torch.zeros(1, 3, image_size, image_size, device=device)
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')        # fvcore's internal TorchScript notices
            from fvcore.nn import FlopCountAnalysis
            flops = FlopCountAnalysis(model, sample)
            flops.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            result['gflops_fvcore'] = flops.total() / 1e9
        result['gflops_note'] = 'fvcore counts one multiply-add as one FLOP (i.e. GMACs)'
    except Exception as error:
        result['gflops_fvcore'] = None
        result['gflops_note'] = f'fvcore failed: {error}'
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        result['gpu_latency_ms_fp32_bs1'] = _latency(model, sample, 100, True)
        result['gpu_inference_activation_mb'] = (torch.cuda.max_memory_allocated() - base) / 1e6
        result['gpu_name'] = torch.cuda.get_device_name(0)
    cpu_model = model.cpu()
    result['cpu_latency_ms_fp32_bs1'] = _latency(cpu_model, sample.cpu(), 50, False)
    result['cpu_threads'] = torch.get_num_threads()
    result['cpu_name'] = platform.processor() or platform.machine()
    result['latency_note'] = 'median of repeated batch-1 forward passes after warm-up'
    return result


# ---------------------------------------------------------------- plots
def save_confusion(y, pred, path):
    cm = confusion_matrix(y, pred, labels=list(range(NUM_CLASSES)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, values, title, fmt in ((axes[0], cm, 'Counts', 'd'),
                                   (axes[1], cm / cm.sum(1, keepdims=True), 'Row normalised', '.2f')):
        ax.imshow(values, cmap='Blues', vmin=0)
        for r in range(NUM_CLASSES):
            for c in range(NUM_CLASSES):
                ax.text(c, r, format(values[r, c], fmt), ha='center', va='center')
        ax.set(xticks=range(NUM_CLASSES), yticks=range(NUM_CLASSES), xticklabels=CLASSES,
               yticklabels=CLASSES, xlabel='Predicted', ylabel='True', title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_roc(y, prob, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, name in enumerate(CLASSES):
        binary = (y == i).astype(int)
        fpr, tpr, _ = roc_curve(binary, prob[:, i])
        ax.plot(fpr, tpr, label=f'{name}: {roc_auc_score(binary, prob[:, i]):.3f}')
    ax.plot([0, 1], [0, 1], 'k:', label='Chance')
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title='One-vs-rest ROC')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_calibration(y, prob, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, name in enumerate(CLASSES):
        fraction, mean = calibration_curve((y == i).astype(int), prob[:, i], n_bins=10)
        ax.plot(mean, fraction, marker='o', label=name)
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set(xlabel='Mean predicted probability', ylabel='Observed fraction', title='Calibration')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, keys in ((axes[0], ('train_loss', 'clean_train_loss', 'val_loss')),
                     (axes[1], ('clean_train_accuracy', 'val_accuracy'))):
        for key in keys:
            if any(v is not None for v in history[key]):
                ax.plot([np.nan if v is None else v for v in history[key]], label=key)
        ax.set(xlabel='Epoch')
        ax.legend()
    axes[0].set(ylabel='Loss')
    axes[1].set(ylabel='Accuracy', ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_gradcam(model, loader, device, path):
    layer = next((m for m in reversed(list(model.modules())) if isinstance(m, nn.Conv2d)), None)
    if layer is None:
        return
    cache = {}

    def hook(_module, _inputs, output):
        cache['activation'] = output
        output.register_hook(lambda gradient: cache.__setitem__('gradient', gradient))
    handle = layer.register_forward_hook(hook)
    found = {}
    model.eval()
    try:
        for images, labels in loader:
            for image, label in zip(images, labels):
                label = int(label)
                if label in found:
                    continue
                image = image.unsqueeze(0).to(device)
                model.zero_grad(set_to_none=True)
                logits = model(image)
                if int(logits.argmax(1)) != label:
                    continue
                logits[0, label].backward()
                act, grad = cache['activation'], cache['gradient']
                cam = torch.relu((grad.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True))
                cam = F.interpolate(cam, image.shape[-2:], mode='bilinear', align_corners=False)
                cam = cam[0, 0].detach().cpu().numpy()
                cam = (cam - cam.min()) / (np.ptp(cam) + 1e-8)
                found[label] = (image[0].detach().cpu().permute(1, 2, 0).numpy(), cam)
            if len(found) == NUM_CLASSES:
                break
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    fig, axes = plt.subplots(NUM_CLASSES, 2, figsize=(6, 3 * NUM_CLASSES))
    for i, name in enumerate(CLASSES):
        if i in found:
            rgb, cam = found[i]
            axes[i, 0].imshow(rgb)
            axes[i, 1].imshow(rgb)
            axes[i, 1].imshow(cam, cmap='jet', alpha=0.4)
        axes[i, 0].set_title(f'{name}: input')
        axes[i, 1].set_title(f'{name}: Grad-CAM')
        axes[i, 0].axis('off')
        axes[i, 1].axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def _short(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def append_results_row(s, output, summary, stats, teacher_run):
    table = outputs_root(s.split) / 'results_table.csv'
    table.parent.mkdir(parents=True, exist_ok=True)
    m = summary['mean_std']
    gpu_ms = stats.get('gpu_latency_ms_fp32_bs1')
    row = {
        'finished': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'view': s.view, 'model': s.model, 'recipe': s.recipe, 'tag': s.tag, 'refit': 'yes' if s.refit else '',
        'seed': s.seed, 'images': s.image_count,
        'distilled_from': s.teacher if s.kd else '',
        'kd_T': s.temperature if s.kd else '', 'kd_alpha': s.alpha if s.kd else '',
        'image_size': s.image_size, 'lr': s.lr,
        'acc_mean': round(m['accuracy']['mean'], 4), 'acc_std': round(m['accuracy']['std'], 4),
        'macro_f1_mean': round(m['macro_f1']['mean'], 4), 'macro_f1_std': round(m['macro_f1']['std'], 4),
        'balanced_acc_mean': round(m['balanced_accuracy']['mean'], 4),
        'auc_mean': round(m['macro_auc_ovr']['mean'], 4),
        'params_M': round(stats['parameters'] / 1e6, 4),
        'size_MB_fp32': round(stats['checkpoint_size_mb_fp32'], 3),
        'gflops_fvcore': round(stats['gflops_fvcore'], 4) if stats['gflops_fvcore'] else '',
        'gpu_ms': round(gpu_ms, 2) if gpu_ms else '',
        'cpu_ms': round(stats['cpu_latency_ms_fp32_bs1'], 2),
        'teacher_run': _short(teacher_run) if teacher_run else '',
        'run_folder': _short(output),
    }
    fields = list(row)
    if table.is_file():
        with table.open(newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            old_fields, old_rows = reader.fieldnames or [], list(reader)
        if old_fields != fields:
            # Older table without the newer columns: rewrite it once with the full
            # header. Rows from before recipes existed were all 'baseline'.
            for old in old_rows:
                old.setdefault('recipe', 'baseline')
                old.setdefault('images', '2102')          # before exclusions every run used all images
                old.setdefault('seed', str(C.SEED))
            extra = [f for f in old_fields if f not in fields]
            fields += extra
            with table.open('w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=fields, restval='')
                writer.writeheader()
                writer.writerows(old_rows)
    new = not table.is_file()
    with table.open('a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields, restval='')
        if new:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------- one fold
def run_fold(s, rows, fold, output, device, cache_side, teacher_run):
    fold_dir = output / f'fold{fold}'
    fold_dir.mkdir()
    loaders, parts, counts = make_loaders(rows, s.view, fold, s.image_size, s.batch_size,
                                          s.workers, s.seed, cache_side, augment=s.augment,
                                          train_on_val=s.refit, swap_val=s.select == 'swap')
    write_json(fold_dir / 'class_counts.json', counts)
    print(f'Fold {fold}: train {len(parts["train"])}, val {len(parts["val"])}, test {len(parts["test"])}')
    seed_everything(s.seed + fold - 1)
    model = build_model(s.model, NUM_CLASSES).to(device)
    teacher = load_teacher(teacher_run, s, fold, device) if s.kd else None
    if teacher is not None:
        print(f'  teacher val accuracy {evaluate(teacher, loaders["val"], device)["accuracy"]:.3f}')
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = any(part in name for part in ('classifier', '.fc.', '.head.'))
        key = (head, p.ndim > 1)          # weight decay on weights only, not on norms and biases
        groups.setdefault(key, []).append(p)
    optimizer = torch.optim.AdamW(
        [{'params': ps, 'lr': s.lr * (1.0 if head else s.backbone_lr),
          'weight_decay': s.weight_decay if is_weight else 0.0}
         for (head, is_weight), ps in groups.items()], lr=s.lr)
    ema = None
    if s.ema > 0:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(s.ema), use_buffers=True)
    eval_model = ema.module if ema is not None else model
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule(s.epochs, C.WARMUP_EPOCHS))
    use_scaler = device.type == 'cuda' and C.USE_AMP and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    history = {k: [] for k in ('train_loss', 'train_hard_loss', 'train_soft_loss', 'clean_train_loss',
                               'clean_train_accuracy', 'val_loss', 'val_accuracy', 'val_macro_f1',
                               'val_swap_macro_f1', 'selection_score', 'lr')}
    best_f1, best_loss, stale, best_epoch = -1.0, float('inf'), 0, 0
    best_val_f1 = best_swap_f1 = None
    checkpoint = fold_dir / 'best_model.pt'
    for epoch in range(s.epochs):
        started = time.time()
        train = train_epoch(model, loaders['train'], optimizer, scaler, device, s, teacher, ema)
        clean = evaluate(eval_model, loaders['train_eval'], device) if C.TRACK_CLEAN_TRAIN else None
        val = evaluate(eval_model, loaders['val'], device, tta=s.tta)
        val_swap = evaluate(eval_model, loaders['val_swap'], device, tta=s.tta) if 'val_swap' in loaders else None
        score = (val['macro_f1'] + val_swap['macro_f1']) / 2 if val_swap else val['macro_f1']
        history['val_swap_macro_f1'].append(float(val_swap['macro_f1']) if val_swap else None)
        history['selection_score'].append(float(score))
        history['lr'].append(max(g['lr'] for g in optimizer.param_groups))
        scheduler.step()
        for key, value in (('train_loss', train['loss']), ('train_hard_loss', train['hard']),
                           ('train_soft_loss', train['soft'] if teacher else None),
                           ('clean_train_loss', clean['loss'] if clean else None),
                           ('clean_train_accuracy', clean['accuracy'] if clean else None),
                           ('val_loss', val['loss']), ('val_accuracy', val['accuracy']),
                           ('val_macro_f1', val['macro_f1'])):
            history[key].append(None if value is None else float(value))
        train_acc = f'train {clean["accuracy"]:.3f}, ' if clean else ''
        print(f'  epoch {epoch + 1:03d}: loss {train["loss"]:.3f}, {train_acc}val {val["accuracy"]:.3f}, '
              f'val F1 {val["macro_f1"]:.3f}' + (f', swapped-background val F1 {val_swap["macro_f1"]:.3f}'
                                                  if val_swap else '') + f' ({time.time() - started:.0f}s)')
        # Best = highest val macro F1; an equal F1 with lower val loss also counts.
        # With --refit the validation images are in training, so the last epoch is kept.
        # With --select swap the score is the mean of normal and swapped-background val F1.
        improved = s.refit or score > best_f1 + 1e-6 or (
            abs(score - best_f1) <= 1e-6 and val['loss'] < best_loss)
        if improved:
            best_f1, best_loss, stale, best_epoch = score, val['loss'], 0, epoch + 1
            best_val_f1 = val['macro_f1']
            best_swap_f1 = val_swap['macro_f1'] if val_swap else None
            torch.save(eval_model.state_dict(), checkpoint)
        else:
            stale += 1
            if not s.refit and epoch + 1 >= s.min_epochs and stale >= s.patience:
                print(f'  early stop at epoch {epoch + 1}')
                break
    write_json(fold_dir / 'history.json', history)
    save_curves(history, fold_dir / 'training_curves.png')

    model = eval_model
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test = evaluate(model, loaders['test'], device, amp=False, tta=s.tta)   # FP32 for the reported numbers
    metrics = scores(test)
    metrics.update({'best_val_macro_f1': float(best_val_f1 if best_val_f1 is not None else best_f1),
                    'best_val_swap_macro_f1': None if best_swap_f1 is None else float(best_swap_f1),
                    'selection': s.select, 'best_selection_score': float(best_f1), 'best_epoch': best_epoch,
                    'epochs_run': len(history['val_accuracy'])})
    if teacher is not None:
        metrics['teacher_test_accuracy'] = float(evaluate(teacher, loaders['test'], device, amp=False)['accuracy'])
    write_json(fold_dir / 'metrics.json', metrics)
    print(f'  fold {fold} test accuracy {metrics["accuracy"]:.4f}, macro F1 {metrics["macro_f1"]:.4f}')
    (fold_dir / 'classification_report.txt').write_text(
        classification_report(test['labels'], test['predictions'], labels=list(range(NUM_CLASSES)),
                              target_names=CLASSES, digits=4, zero_division=0), encoding='utf-8')
    save_confusion(test['labels'], test['predictions'], fold_dir / 'confusion.png')
    save_roc(test['labels'], test['probabilities'], fold_dir / 'roc.png')
    save_gradcam(model, loaders['test'], device, fold_dir / 'gradcam.png')
    with (fold_dir / 'predictions.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['id', 'true', 'predicted', *[f'p_{c}' for c in CLASSES]])
        for row, y, pred, prob in zip(parts['test'], test['labels'], test['predictions'], test['probabilities']):
            writer.writerow([row['id'], CLASSES[y], CLASSES[pred], *prob.tolist()])
    return model, metrics, test


# ---------------------------------------------------------------- main
def main():
    s = parse_settings()
    SPLIT['name'] = s.split
    rows = load_table(exclude=C.USE_EXCLUSIONS, split=s.split)
    excluded = load_excluded() if C.USE_EXCLUSIONS else {}
    if s.limit:  # smoke test: ~limit images per class, drawn from every split of the chosen folds
        per_part = max(1, s.limit // (3 * len(s.folds)))
        keep = {}
        for c in CLASSES:
            for fold in s.folds:
                for part in ('train', 'val', 'test'):
                    pool = [x for x in rows if x['class'] == c and x[f'fold{fold}'] == part and x['id'] not in keep]
                    keep.update((x['id'], x) for x in pool[:per_part])
        rows = list(keep.values())
    else:
        check_view(rows, s.view)
        if s.select == 'swap':
            check_view(rows, 'swapeval')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True       # fixed input size -> faster convolutions
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}')
    else:
        print('WARNING: CUDA not available - running on CPU (slow).')
    cache_side = None
    if C.CACHE_IMAGES:
        build_cache(rows, s.view, C.CACHE_MAX_SIDE)
        if s.select == 'swap':
            build_cache(rows, 'swapeval', C.CACHE_MAX_SIDE)     # needs the masks
        cache_side = C.CACHE_MAX_SIDE
    teacher_run = find_teacher_run(s) if s.kd else None

    output = outputs_root(s.split) / s.view / s.run_name / datetime.now().strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    s.image_count = len(rows)
    print(f'Model: {s.run_name} | view: {s.view} | split: {split_file().name} | recipe: {s.recipe} | '
          f'lr {s.lr:g} | results: {output}')
    if excluded:
        print(f'  {len(excluded)} images excluded (excluded_images.csv); {len(rows)} used')
    print(f'  augment {s.augment}, mixup {s.mixup_prob:g}, epochs <= {s.epochs} (patience {s.patience}, '
          f'min {s.min_epochs})' + (f', KD T={s.temperature:g} alpha={s.alpha:g}' if s.kd else ''))
    if teacher_run:
        print(f'Teacher: {teacher_run}')
    config = {k: v for k, v in vars(s).items() if k != 'limit'}
    config.update({'dataset_view': s.view, 'classes': CLASSES, 'image_count': len(rows),
                   'split': s.split, 'split_file': split_file().name, 'split_sha': split_sha(),
                   'excluded_images': len(excluded),
                   'exclusion_sha': hashlib.sha1(EXCLUDE_FILE.read_bytes()).hexdigest()[:12] if excluded else None,
                   'teacher_run': str(teacher_run) if teacher_run else None,
                   'weight_decay': s.weight_decay, 'warmup_epochs': C.WARMUP_EPOCHS,
                   'label_smoothing': s.label_smoothing,
                   'amp': C.USE_AMP, 'cache_max_side': cache_side, 'seed': s.seed,
                   'device': str(device), 'torch': torch.__version__})
    write_json(output / 'run_config.json', config)

    all_y, all_prob, fold_metrics, stats = [], [], [], None
    for fold in s.folds:
        model, metrics, test = run_fold(s, rows, fold, output, device, cache_side, teacher_run)
        fold_metrics.append(metrics)
        all_y.extend(test['labels'])
        all_prob.extend(test['probabilities'])
        if stats is None:
            stats = model_stats(model, device, s.image_size)
            write_json(output / 'model_stats.json', stats)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    y, prob = np.asarray(all_y), np.asarray(all_prob)
    pred = prob.argmax(1)
    aggregate = scores({'labels': y, 'predictions': pred, 'probabilities': prob})
    keys = ('accuracy', 'balanced_accuracy', 'macro_f1', 'macro_auc_ovr')
    summary = {'aggregate': aggregate, 'folds': fold_metrics,
               'mean_std': {k: {'mean': float(np.mean([f[k] for f in fold_metrics])),
                                'std': float(np.std([f[k] for f in fold_metrics], ddof=1))
                                if len(fold_metrics) > 1 else 0.0} for k in keys},
               'model_stats': stats}
    write_json(output / 'summary.json', summary)
    (output / 'summary.txt').write_text(
        json.dumps(summary, indent=2) + '\n\n' +
        classification_report(y, pred, labels=list(range(NUM_CLASSES)), target_names=CLASSES,
                              digits=4, zero_division=0), encoding='utf-8')
    save_confusion(y, pred, output / 'aggregate_confusion.png')
    save_roc(y, prob, output / 'aggregate_roc.png')
    save_calibration(y, prob, output / 'calibration_plot.png')
    if not s.limit:
        append_results_row(s, output, summary, stats, teacher_run)
    m = summary['mean_std']
    gflops = stats['gflops_fvcore']
    print(f'\nDone: accuracy {m["accuracy"]["mean"]:.4f} ± {m["accuracy"]["std"]:.4f}, '
          f'macro F1 {m["macro_f1"]["mean"]:.4f} | {stats["parameters"] / 1e6:.3f} M params, '
          f'{gflops if gflops is not None else float("nan"):.3f} GFLOPs, '
          f'CPU {stats["cpu_latency_ms_fp32_bs1"]:.1f} ms')
    print(f'Results: {output / "summary.txt"}')


if __name__ == '__main__':
    main()
