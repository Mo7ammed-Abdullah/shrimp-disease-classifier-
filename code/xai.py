"""Explainable-AI analysis of the trained models on the final 5 folds (folds5_split.csv).

Every test image is explained by the model of ITS OWN fold (the one that never saw it), so
all 1,925 images are covered exactly once per model. For each image:
  * Grad-CAM and Grad-CAM++ for the predicted class, taken at the last spatial feature map;
  * with the SAM 2 shrimp mask (cache/segmented_512): the share of the heatmap energy that
    falls on the shrimp (energy-based pointing game), the shrimp's share of the image (what a
    random heatmap would score) and whether the hottest pixel lies on the shrimp (pointing game);
  * a masking test: the prediction when only the shrimp is shown (background grayed) and when
    only the background is shown (the shrimp's box plus a 3% margin grayed).

    python xai.py                         # final KD model, slim without KD, FeatherNetX, teacher
    python xai.py --runs mobilenet_v3_small_slim__kd-convnext_tiny_T4_a0.3__strong__320px

Writes outputs_folds5/xai/: per_image_<run>.csv, xai_summary.csv, xai_by_class.csv and figures
(gradcam_grid_<class>.png, attention_by_class.png, masking_test.png). Runs on GPU if available.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF

import config as C
from dataset import CLASSES, GRAY, ROOT, ShrimpDataset, build_cache, letterbox, load_table
from models import build_model

SPLIT = 'folds5'
OUT_ROOT = ROOT / 'outputs_folds5'
FINAL = 'mobilenet_v3_small_slim__kd-convnext_tiny_T4_a0.3__strong__320px'
DEFAULT_RUNS = [FINAL, 'mobilenet_v3_small_slim__strong__320px', 'feathernetx', 'convnext_tiny__strong__320px']
LABEL = {FINAL: 'MNV3 slim + KD (final)', 'mobilenet_v3_small_slim__strong__320px': 'MNV3 slim (no KD)',
         'feathernetx': 'FeatherNetX (base paper)', 'convnext_tiny__strong__320px': 'ConvNeXt-Tiny (teacher)'}
MASK_MAX_COVER = 0.97          # a mask covering (almost) the whole photo is a failed segmentation


def newest_run(name):
    runs = sorted(d for d in (OUT_ROOT / 'original' / name).glob('*') if (d / 'summary.json').is_file())
    if not runs:
        raise SystemExit(f'No finished run for {name} in {OUT_ROOT / "original"}')
    return runs[-1]


class CamExtractor:
    """Hooks the last module (in execution order) whose output is a spatial feature map."""
    def __init__(self, model, image_size, device):
        self.model, self.cache, order = model, {}, []
        hooks = [m.register_forward_hook(lambda mod, i, o, mod_ref=None: order.append((mod, o)))
                 for m in model.modules() if m is not model]
        with torch.no_grad():
            model(torch.zeros(1, 3, image_size, image_size, device=device))
        for h in hooks:
            h.remove()
        spatial = [m for m, o in order if torch.is_tensor(o) and o.dim() == 4 and o.shape[-1] > 1 and o.shape[-2] > 1]
        self.layer = spatial[-1]
        self.handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, _m, _i, output):
        if not output.requires_grad:      # no-grad passes (masking test) need no heatmap
            return
        self.cache['act'] = output
        output.register_hook(lambda g: self.cache.__setitem__('grad', g))

    def __call__(self, x):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = logits.softmax(1)[0].detach()
        pred = int(probs.argmax())
        logits[0, pred].backward()
        a, g = self.cache['act'][0].detach(), self.cache['grad'][0].detach()      # C,H,W
        cam = F.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
        g2, g3 = g ** 2, g ** 3
        alpha = g2 / (2 * g2 + (a.sum((1, 2), keepdim=True) * g3) + 1e-7)
        w_pp = (alpha * F.relu(g)).sum((1, 2), keepdim=True)
        campp = F.relu((w_pp * a).sum(0))
        size = x.shape[-2:]
        up = lambda c: F.interpolate(c[None, None], size, mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        return pred, probs.cpu().numpy(), up(cam), up(campp)


def norm(c):
    c = c - c.min()
    return c / (c.max() + 1e-8)


def views(ds, row, size):
    """(original tensor, shrimp-only tensor, background-only tensor, letterboxed mask or None)."""
    image, _ = ds._load_view(row, 'original')
    mask = None
    try:
        _, mask = ds._load_view(row, 'segmented')
    except (FileNotFoundError, OSError):
        mask = None
    if mask is not None:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
        cover = (np.asarray(mask) > 0).mean()
        if cover == 0 or cover > MASK_MAX_COVER:
            mask = None
    orig = letterbox(image, size)
    if mask is None:
        return TF.to_tensor(orig), None, None, None
    gray = Image.new('RGB', image.size, (GRAY,) * 3)
    shrimp_only = letterbox(Image.composite(image, gray, mask), size)
    box = mask.getbbox()
    w, h = image.size
    m = round(0.03 * max(w, h))
    bg = image.copy()
    bg.paste((GRAY,) * 3, (max(0, box[0] - m), max(0, box[1] - m), min(w, box[2] + m), min(h, box[3] + m)))
    lb_mask = np.asarray(letterbox(mask.convert('RGB'), size, fill=0).convert('L')) > 127
    return TF.to_tensor(orig), TF.to_tensor(shrimp_only), TF.to_tensor(letterbox(bg, size)), lb_mask


def analyse(run_name, rows, device):
    run = newest_run(run_name)
    cfg = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
    size = cfg.get('image_size', C.IMAGE_SIZE)
    results, keep = [], {}
    for fold in range(1, 6):
        test = [r for r in rows if r[f'fold{fold}'] == 'test']
        ds = ShrimpDataset(test, 'original', size, None, C.CACHE_MAX_SIDE)
        model = build_model(cfg['model'], len(CLASSES), pretrained=False).to(device)
        model.load_state_dict(torch.load(run / f'fold{fold}' / 'best_model.pt', map_location=device, weights_only=True))
        model.eval()
        cam_x = CamExtractor(model, size, device)
        for row in test:
            x, xs, xb, mask = views(ds, row, size)
            pred, probs, cam, campp = cam_x(x[None].to(device))
            true = CLASSES.index(row['class'])
            r = {'id': row['id'], 'fold': fold, 'true': row['class'], 'pred': CLASSES[pred],
                 'correct': int(pred == true), 'confidence': round(float(probs[pred]), 4), 'mask_ok': int(mask is not None)}
            if mask is not None:
                for name, c in (('gradcam', cam), ('gradcampp', campp)):
                    e = c.sum()
                    r[f'{name}_on_shrimp'] = round(float(c[mask].sum() / e), 4) if e > 0 else ''
                    r[f'{name}_peak_on_shrimp'] = int(mask.flat[int(np.argmax(c))]) if e > 0 else ''
                r['shrimp_share_of_image'] = round(float(mask.mean()), 4)
                with torch.no_grad():
                    ps = model(torch.stack([xs, xb]).to(device)).softmax(1).cpu().numpy()
                r['pred_shrimp_only'] = CLASSES[int(ps[0].argmax())]
                r['pred_background_only'] = CLASSES[int(ps[1].argmax())]
            results.append(r)
            if run_name == FINAL:
                keep[row['id']] = (x.permute(1, 2, 0).numpy(), norm(cam), mask)
        cam_x.handle.remove()
        print(f'  {run_name} fold {fold}: {sum(r["correct"] for r in results if r["fold"] == fold)}/{len(test)} correct')
    return results, keep


def summarise(name, res):
    ok = [r for r in res if r['mask_ok'] and r.get('gradcam_on_shrimp') != '']
    mean = lambda rs, k: round(100 * st.mean(float(r[k]) for r in rs), 2) if rs else ''
    acc = lambda rs, k: round(100 * st.mean(r[k] == r['true'] for r in rs), 2) if rs else ''
    out = {'run': name, 'label': LABEL.get(name, name), 'images': len(res), 'with_mask': len(ok),
           'accuracy': round(100 * st.mean(r['correct'] for r in res), 2),
           'gradcam_energy_on_shrimp_%': mean(ok, 'gradcam_on_shrimp'),
           'gradcampp_energy_on_shrimp_%': mean(ok, 'gradcampp_on_shrimp'),
           'shrimp_share_of_image_%': mean(ok, 'shrimp_share_of_image'),
           'pointing_game_hit_%': mean(ok, 'gradcam_peak_on_shrimp'),
           'acc_original_masked_subset_%': round(100 * st.mean(r['correct'] for r in ok), 2) if ok else '',
           'acc_shrimp_only_%': acc(ok, 'pred_shrimp_only'), 'acc_background_only_%': acc(ok, 'pred_background_only'),
           'energy_on_shrimp_correct_%': mean([r for r in ok if r['correct']], 'gradcam_on_shrimp'),
           'energy_on_shrimp_wrong_%': mean([r for r in ok if not r['correct']], 'gradcam_on_shrimp')}
    by_class = []
    for c in CLASSES:
        rc = [r for r in ok if r['true'] == c]
        by_class.append({'run': name, 'class': c, 'images_with_mask': len(rc),
                         'gradcam_energy_on_shrimp_%': mean(rc, 'gradcam_on_shrimp'),
                         'shrimp_share_of_image_%': mean(rc, 'shrimp_share_of_image'),
                         'pointing_game_hit_%': mean(rc, 'gradcam_peak_on_shrimp'),
                         'acc_original_%': round(100 * st.mean(r['correct'] for r in rc), 2) if rc else '',
                         'acc_shrimp_only_%': acc(rc, 'pred_shrimp_only'), 'acc_background_only_%': acc(rc, 'pred_background_only')})
    return out, by_class


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def grids(res, keep, out):
    rng = random.Random(42)
    for c in CLASSES:
        good = [r for r in res if r['true'] == c and r['correct'] and r['id'] in keep]
        bad = [r for r in res if r['true'] == c and not r['correct'] and r['id'] in keep]
        pick = rng.sample(good, min(4, len(good))) + sorted(bad, key=lambda r: -r['confidence'])[:4]
        fig, axes = plt.subplots(2, max(4, (len(pick) + 1) // 2) if len(pick) > 4 else 4, figsize=(12, 6.4))
        for ax in axes.flat:
            ax.axis('off')
        for ax, r in zip(axes.flat, pick):
            img, cam, mask = keep[r['id']]
            ax.imshow(img); ax.imshow(cam, cmap='jet', alpha=0.4)
            if mask is not None:
                ax.contour(mask, levels=[0.5], colors='white', linewidths=0.8)
            tag = 'correct' if r['correct'] else f'predicted {r["pred"]}'
            share = f', {100 * float(r["gradcam_on_shrimp"]):.0f}% on shrimp' if r.get('gradcam_on_shrimp') not in (None, '') else ''
            ax.set_title(f'{tag} ({100 * r["confidence"]:.0f}%){share}', fontsize=8.5,
                         color='black' if r['correct'] else '#b8572d')
        fig.suptitle(f'True class {c}: Grad-CAM of the final model (top: correct, bottom: misclassified; white = SAM 2 shrimp outline)',
                     fontsize=10)
        plt.tight_layout(); fig.savefig(out / f'gradcam_grid_{c}.png', dpi=200); plt.close(fig)


def charts(summary, by_class, out):
    names = [s['label'] for s in summary]
    fig, ax = plt.subplots(figsize=(7, 3.6)); x = np.arange(len(summary)); w = 0.26
    for i, (k, lab, col) in enumerate([('acc_original_masked_subset_%', 'Original photo', '#2f5d8a'),
                                       ('acc_shrimp_only_%', 'Shrimp only (background grayed)', '#7fa3c8'),
                                       ('acc_background_only_%', 'Background only (shrimp grayed)', '#b8572d')]):
        ax.bar(x + (i - 1) * w, [float(s[k] or 0) for s in summary], w, color=col, label=lab)
    ax.axhline(100 / 3, color='#888', lw=0.8, ls='--'); ax.text(len(summary) - 0.5, 34.5, 'chance', fontsize=8, color='#666', ha='right')
    ax.set_xticks(x, names, fontsize=8); ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=3)
    ax.spines[['top', 'right']].set_visible(False); plt.tight_layout(); fig.savefig(out / 'masking_test.png', dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.4)); runs = [s['run'] for s in summary]; w = 0.8 / len(runs)
    cols = ['#2f5d8a', '#7fa3c8', '#b8572d', '#9aa7b4']
    for i, rn in enumerate(runs):
        vals = [float(next(b for b in by_class if b['run'] == rn and b['class'] == c)['gradcam_energy_on_shrimp_%'] or 0) for c in CLASSES]
        ax.bar(np.arange(3) + (i - (len(runs) - 1) / 2) * w, vals, w, color=cols[i % 4], label=LABEL.get(rn, rn))
    share = [float(next(b for b in by_class if b['run'] == runs[0] and b['class'] == c)['shrimp_share_of_image_%'] or 0) for c in CLASSES]
    for j, v in enumerate(share):
        ax.plot([j - 0.42, j + 0.42], [v, v], color='black', lw=1, ls='--')
    ax.set_xticks(range(3), CLASSES); ax.set_ylabel('Grad-CAM energy on shrimp (%)'); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc='upper left'); ax.spines[['top', 'right']].set_visible(False)
    ax.text(2.45, share[2] + 2, 'dashed: shrimp\'s share of the image', fontsize=7, ha='right')
    plt.tight_layout(); fig.savefig(out / 'attention_by_class.png', dpi=200); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='*', default=DEFAULT_RUNS)
    a = p.parse_args()
    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = load_table(exclude=C.USE_EXCLUSIONS, split=SPLIT)
    build_cache(rows, 'original', C.CACHE_MAX_SIDE)
    build_cache([r for r in rows if r.get('segmented_path')], 'segmented', C.CACHE_MAX_SIDE)
    out = OUT_ROOT / 'xai'; out.mkdir(exist_ok=True)
    summary, by_class = [], []
    for name in a.runs:
        print(f'\n=== {name} ===')
        res, keep = analyse(name, rows, device)
        write_csv(out / f'per_image_{name}.csv', res)
        s, bc = summarise(name, res); summary.append(s); by_class += bc
        if name == FINAL:
            grids(res, keep, out)
    write_csv(out / 'xai_summary.csv', summary); write_csv(out / 'xai_by_class.csv', by_class)
    charts(summary, by_class, out)
    print('\nrun                         acc   energy-on-shrimp  shrimp-share  pointing  shrimp-only  background-only')
    for s in summary:
        print(f'{s["label"]:26} {s["accuracy"]:6}   {s["gradcam_energy_on_shrimp_%"]:>8}       {s["shrimp_share_of_image_%"]:>8}'
              f'   {s["pointing_game_hit_%"]:>7}   {s["acc_shrimp_only_%"]:>8}     {s["acc_background_only_%"]:>8}')
    print(f'\nWrote {out}  (send me xai_summary.csv and xai_by_class.csv)')


if __name__ == '__main__':
    main()
