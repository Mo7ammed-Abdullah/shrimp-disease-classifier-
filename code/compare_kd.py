"""Compare knowledge distillation runs with the plain slim MobileNetV3 on the same folds.

    python compare_kd.py              # default split: folds5

Reads the newest finished run of every model in outputs_<split>/original/ and prints
mean +- SD over the 5 folds (validation macro-F1, test accuracy, test macro-F1) and,
for every student, the per-fold change against the plain student (paired: same folds,
same test images). The KD setting to report is chosen by VALIDATION macro-F1 only.
Writes outputs_<split>/kd_comparison.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE = 'mobilenet_v3_small_slim__strong__320px'
STUDENT = 'mobilenet_v3_small_slim__'


def newest(run_dir):
    runs = sorted(d for d in run_dir.glob('*') if (d / 'summary.json').is_file())
    return runs[-1] if runs else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', default='folds5')
    a = p.parse_args()
    out = ROOT / f'outputs_{a.split}'
    rows, folds_of = [], {}
    for run_dir in sorted((out / 'original').glob('*')):
        run = newest(run_dir)
        if run is None:
            continue
        s = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
        folds = s['folds']
        if len(folds) < 5:
            print(f'skip (only {len(folds)} folds finished): {run_dir.name}')
            continue
        stats = {}
        if (run / 'model_stats.json').is_file():
            stats = json.loads((run / 'model_stats.json').read_text(encoding='utf-8'))
        folds_of[run_dir.name] = folds
        m = lambda k: statistics.mean(f[k] for f in folds)
        sd = lambda k: statistics.stdev(f[k] for f in folds)
        rows.append({'run': run_dir.name, 'folder': run.name,
                     'params_M': round(stats['parameters'] / 1e6, 3) if 'parameters' in stats else '',
                     'val_f1': m('best_val_macro_f1'), 'test_acc': m('accuracy'), 'test_acc_sd': sd('accuracy'),
                     'test_f1': m('macro_f1'), 'test_f1_sd': sd('macro_f1')})
    if BASELINE not in folds_of:
        raise SystemExit(f'Plain student {BASELINE} not found in {out / "original"}')
    base = folds_of[BASELINE]
    for r in rows:
        if r['run'].startswith(STUDENT) and r['run'] != BASELINE:
            diff = [100 * (f['accuracy'] - b['accuracy']) for f, b in zip(folds_of[r['run']], base)]
            r['acc_change_pts'] = statistics.mean(diff)
            r['folds_better'] = sum(d > 0 for d in diff)
            r['per_fold_change'] = ' '.join(f'{d:+.2f}' for d in diff)
    kd = [r for r in rows if '__kd-' in r['run']]
    chosen = max(kd, key=lambda r: r['val_f1'])['run'] if kd else None

    print(f'\n{"run":62} {"val F1":>7} {"test acc":>15} {"test F1":>15} {"vs plain":>9}')
    for r in sorted(rows, key=lambda r: -r['test_acc']):
        mark = '  <- KD setting chosen by validation' if r['run'] == chosen else ''
        change = f'{r["acc_change_pts"]:+.2f}' if 'acc_change_pts' in r else ''
        print(f'{r["run"]:62} {100 * r["val_f1"]:7.2f} {100 * r["test_acc"]:7.2f} +- {100 * r["test_acc_sd"]:4.2f} '
              f'{100 * r["test_f1"]:7.2f} +- {100 * r["test_f1_sd"]:4.2f} {change:>9}{mark}')
        if 'per_fold_change' in r:
            print(f'{"":62} per fold (pts): {r["per_fold_change"]}  ({r["folds_better"]}/5 folds better)')
    if chosen:
        print(f'\nReport {chosen} (best validation macro-F1 among the KD settings).'
              '\nA change smaller than about 1 point (the fold SD) is within fold-to-fold noise.')
    path = out / 'kd_comparison.csv'
    fields = ['run', 'folder', 'params_M', 'val_f1', 'test_acc', 'test_acc_sd', 'test_f1', 'test_f1_sd',
              'acc_change_pts', 'folds_better', 'per_fold_change']
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in fields})
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
