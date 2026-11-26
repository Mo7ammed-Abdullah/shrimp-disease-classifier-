"""Rebuild the comparison table from the saved run folders, evaluated on the
cleaned test set (images in excluded_images.csv removed). No retraining.

    python rescore.py                  # grouped-split runs (outputs/)
    python rescore.py --split combined # combined-split runs (outputs_combined/)
    python rescore.py --split manual   # manual-split runs (outputs_manual/)

Reads every finished run in outputs/<view>/<run>/<timestamp>/ (its per-fold
predictions.csv, model_stats.json and run_config.json), recomputes the test
metrics without the excluded images, and writes:
  - outputs/results_table_clean.csv : one row per run; use this table in the thesis
  - <run folder>/summary_clean.json : the recomputed per-fold and mean metrics
  - outputs/results_by_config_clean.csv : runs repeated with different --seed
    values averaged per configuration (mean and spread over seeds)

Runs trained before the exclusions existed saw those images in training
(column trained_with_excluded = yes); only their evaluation changes here.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import argparse

from dataset import CLASSES, ROOT, load_excluded

OUTPUTS = ROOT / 'outputs'
KEYS = ('accuracy', 'balanced_accuracy', 'macro_f1', 'macro_auc_ovr')


def scores(y, prob):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    pred = prob.argmax(1)
    onehot = np.eye(len(CLASSES), dtype=int)[y]
    return {'accuracy': float(accuracy_score(y, pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'macro_f1': float(f1_score(y, pred, average='macro')),
            'macro_auc_ovr': float(roc_auc_score(onehot, prob, average='macro')),
            'per_class_recall': {c: float((pred[y == i] == i).mean()) for i, c in enumerate(CLASSES)}}


def read_predictions(path, excluded):
    with path.open(newline='', encoding='utf-8') as file:
        rows = [r for r in csv.DictReader(file) if r['id'] not in excluded]
    y = np.array([CLASSES.index(r['true']) for r in rows])
    prob = np.array([[float(r[f'p_{c}']) for c in CLASSES] for r in rows])
    return y, prob


def rescore_run(run, excluded):
    folds = sorted(run.glob('fold*/predictions.csv'))
    if not folds:
        return None
    per_fold, all_y, all_prob = [], [], []
    for path in folds:
        y, prob = read_predictions(path, excluded)
        per_fold.append(scores(y, prob))
        all_y.append(y)
        all_prob.append(prob)
    y, prob = np.concatenate(all_y), np.concatenate(all_prob)
    summary = {'images_evaluated': int(len(y)), 'excluded_ids_used': len(excluded),
               'folds': per_fold, 'aggregate': scores(y, prob),
               'mean_std': {k: {'mean': float(np.mean([f[k] for f in per_fold])),
                                'std': float(np.std([f[k] for f in per_fold], ddof=1)) if len(per_fold) > 1 else 0.0}
                            for k in KEYS}}
    (run / 'summary_clean.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main():
    global OUTPUTS
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='grouped', choices=('grouped', 'combined', 'manual', 'env', 'final', 'cv5', 'cv5s', 'folds5'),
                        help="'combined' / 'manual' rescore the runs in outputs_combined/ / outputs_manual/")
    split = parser.parse_args().split
    if split != 'grouped':
        OUTPUTS = ROOT / f'outputs_{split}'
    excluded = load_excluded()
    print(f'{len(excluded)} images excluded from evaluation.')
    runs = sorted(d for d in OUTPUTS.glob('*/*/*') if (d / 'summary.json').is_file())
    table = []
    for run in runs:
        summary = rescore_run(run, excluded)
        if summary is None:
            continue
        cfg = json.loads((run / 'run_config.json').read_text(encoding='utf-8'))
        stats = json.loads((run / 'model_stats.json').read_text(encoding='utf-8'))
        m = summary['mean_std']
        recall = summary['aggregate']['per_class_recall']
        gpu_ms = stats.get('gpu_latency_ms_fp32_bs1')
        table.append({
            'view': cfg['dataset_view'], 'model': cfg['model'], 'recipe': cfg.get('recipe', 'baseline'),
            'seed': cfg.get('seed', 42), 'tag': cfg.get('tag', ''), 'refit': 'yes' if cfg.get('refit') else '',
            'tta': 'yes' if cfg.get('tta') else '',
            'distilled_from': cfg['teacher'] if cfg.get('kd') else '',
            'kd_T': cfg.get('temperature', '') if cfg.get('kd') else '',
            'kd_alpha': cfg.get('alpha', '') if cfg.get('kd') else '',
            'image_size': cfg.get('image_size'), 'lr': cfg.get('lr'),
            'images_evaluated': summary['images_evaluated'],
            'trained_with_excluded': 'no' if cfg.get('excluded_images') else 'yes',
            'acc_mean': round(m['accuracy']['mean'], 4), 'acc_std': round(m['accuracy']['std'], 4),
            'macro_f1_mean': round(m['macro_f1']['mean'], 4), 'macro_f1_std': round(m['macro_f1']['std'], 4),
            'balanced_acc_mean': round(m['balanced_accuracy']['mean'], 4),
            'auc_mean': round(m['macro_auc_ovr']['mean'], 4),
            **{f'recall_{c}': round(v, 4) for c, v in recall.items()},
            'params_M': round(stats['parameters'] / 1e6, 4),
            'size_MB_fp32': round(stats['checkpoint_size_mb_fp32'], 3),
            'gflops_fvcore': round(stats['gflops_fvcore'], 4) if stats.get('gflops_fvcore') else '',
            'gpu_ms': round(gpu_ms, 2) if gpu_ms else '',
            'cpu_ms': round(stats['cpu_latency_ms_fp32_bs1'], 2),
            'run_folder': str(run.relative_to(ROOT)),
        })
        print(f'{table[-1]["run_folder"]}: accuracy {m["accuracy"]["mean"]:.4f} '
              f'on {summary["images_evaluated"]} images')
    if not table:
        print('No finished runs found.')
        return
    out = OUTPUTS / 'results_table_clean.csv'
    with out.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f'Wrote {out}')

    # One row per configuration, averaged over seeds.
    keys = ('view', 'model', 'recipe', 'tag', 'refit', 'tta', 'distilled_from', 'kd_T', 'kd_alpha', 'image_size')
    groups = {}
    for row in table:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    by_config = []
    for key, rows_ in groups.items():
        entry = dict(zip(keys, key))
        entry['seeds'] = ' '.join(str(r['seed']) for r in rows_)
        entry['runs'] = len(rows_)
        for metric in ('acc_mean', 'macro_f1_mean', 'balanced_acc_mean', 'auc_mean'):
            values = [float(r[metric]) for r in rows_]
            entry[metric.replace('_mean', '')] = round(float(np.mean(values)), 4)
            entry[metric.replace('_mean', '_std_over_seeds')] = (
                round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else '')
        for field in ('params_M', 'gflops_fvcore', 'size_MB_fp32'):
            entry[field] = rows_[0][field]
        by_config.append(entry)
    out2 = OUTPUTS / 'results_by_config_clean.csv'
    with out2.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(by_config[0]))
        writer.writeheader()
        writer.writerows(by_config)
    print(f'Wrote {out2}')


if __name__ == '__main__':
    main()
