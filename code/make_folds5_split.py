"""Use the 5-fold setup in ../final_dataset_original_5fold for training.

Reads final_dataset_original_5fold/final_dataset_original_5fold/five_fold_assignments.csv
(one row per image: id, label, original_path, sha256, group, fold1..fold5) and writes
folds5_split.csv in the format train.py reads. Images are loaded from
../final_dataset_original (checked byte-identical through the sha256 column); the
segmented version of each image is found by its id (for background-swap training).

    python make_folds5_split.py
Then:  python train.py --split folds5 ...   (results in outputs_folds5/)

Note: these folds keep near-duplicates (similarity links, pHash) on one side, but not
consecutive re-shots of the same shrimp; about half of every test fold has the
neighbouring shot (file number +-1) in train/val. Say so when reporting results.
Standard library only.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'final_dataset_original_5fold' / 'final_dataset_original_5fold' / 'five_fold_assignments.csv'
DATA = ROOT.parent / 'final_dataset_original'
OUT = ROOT / 'folds5_split.csv'
FOLDS = [f'fold{k}' for k in range(1, 6)]


def main():
    with SOURCE.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    with (ROOT / 'paired_splits.csv').open(newline='', encoding='utf-8') as f:
        segmented = {r['id']: r['segmented_path'] for r in csv.DictReader(f)}
    out, changed = [], []
    for r in rows:
        path = DATA / r['original_path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != r['sha256']:
            changed.append(r['original_path'])
        out.append({'id': r['id'], 'class': r['label'], 'original_path': r['original_path'],
                    'segmented_path': segmented.get(r['id'], ''), **{f: r[f] for f in FOLDS},
                    'group_id': r['group']})
    if changed:
        raise SystemExit(f'{len(changed)} image(s) missing or different in final_dataset_original, '
                         f'e.g. {changed[:3]}')
    for f in FOLDS:
        if any(r[f] not in ('train', 'val', 'test') for r in out):
            raise SystemExit(f'Unknown role in {f}')
    assert all([r[f] for f in FOLDS].count('test') == 1 for r in out), 'an image is not tested exactly once'
    with OUT.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for f in FOLDS:
        n = {p: sum(r[f] == p for r in out) for p in ('train', 'val', 'test')}
        print(f'{f}: train {n["train"]}, val {n["val"]}, test {n["test"]}')
    print(f'Wrote {OUT.name} ({len(out)} images, sha1 {hashlib.sha1(OUT.read_bytes()).hexdigest()[:12]}). '
          f'Train with:  python train.py --split folds5 ...')


if __name__ == '__main__':
    main()
