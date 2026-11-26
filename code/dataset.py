"""Data loading. Same splits, letterboxing and augmentation as the MobileViT baseline.

Difference from the baseline: tensors are RGB in [0, 1]. Each model in models.py
does its own conversion (ImageNet normalisation, or BGR for MobileViT), so the
teacher and the student can be fed the exact same augmented batch.
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF

CLASSES = ('BG', 'Healthy', 'WSSV')
ROOT = Path(__file__).resolve().parent
def _final_data(base):
    """Your dataset folder: final_dataset_original/ with the class folders inside, or
    the nested final_dataset_original/final_dataset_original/ layout; None if absent."""
    for folder in (base / 'final_dataset_original', base / 'final_dataset_original' / 'final_dataset_original'):
        if (folder / 'BG').is_dir():
            return folder
    return None


FINAL_DATA = _final_data(ROOT.parent)
DATASET_DIRS = {
    'segmented': ROOT.parent / 'shrimp_segmented_dataset',
    # the hand-made final dataset (dev images in BG/Healthy/WSSV, test in test/...) when present
    'original': FINAL_DATA or ROOT.parent / 'shrimp_unsegmented_dataset' / 'shrimp_dataset',
}
SEGMENTED_SHARE = 0.5                             # --view mixed: share of training draws that are segmented
SWAP_SHARE = 0.5      # --view bgswap: share of training draws whose shrimp is pasted on another photo's background
SWAP_GRAY_SHARE = 0.2 # --view bgswap: share drawn as the segmented (gray background) version; the rest original
# --view bgswap2 (class-aware): the new background always comes from a photo of ANOTHER
# class, or is synthetic, so every setting is seen with every class.
SWAP2_SHARE = 0.6     # share of training draws with a swapped background
SWAP2_SYNTH = 0.25    # of those, share with a synthetic background (colour, gradient, smooth noise)
SWAP2_GRAY_SHARE = 0.1  # share drawn as the gray-background version; the rest (0.3) original
SPLITS_FILE = ROOT / 'paired_splits.csv'          # 3-fold grouped split (columns fold1-fold3)
MANUAL_SPLIT_FILE = ROOT / 'manual_split.csv'     # one hand-made split (column fold1), from import_manual_split.py
COMBINED_SPLIT_FILE = ROOT / 'combined_split.csv' # 3 folds, both audits merged, from make_combined_split.py
ENV_SPLIT_FILE = ROOT / 'env_split.csv'          # test environments unseen in training, from make_env_split.py
FINAL_SPLIT_FILE = ROOT / 'final_split.csv'      # your held-out test + 5-fold CV on the rest, make_final_split.py
CV5_SPLIT_FILE = ROOT / 'cv5_split.csv'          # 5-fold CV over the whole dataset, make_cv5_split.py
CV5S_SPLIT_FILE = ROOT / 'cv5s_split.csv'        # same, stratified by class and setting (--stratify)
FOLDS5_SPLIT_FILE = ROOT / 'folds5_split.csv'    # the 5 folds in final_dataset_original_5fold, make_folds5_split.py
SPLIT_FILES = {'grouped': SPLITS_FILE, 'combined': COMBINED_SPLIT_FILE, 'manual': MANUAL_SPLIT_FILE,
               'env': ENV_SPLIT_FILE, 'final': FINAL_SPLIT_FILE, 'cv5': CV5_SPLIT_FILE, 'cv5s': CV5S_SPLIT_FILE,
               'folds5': FOLDS5_SPLIT_FILE}
SPLIT_FOLDS = {'grouped': (1, 2, 3), 'combined': (1, 2, 3), 'manual': (1,), 'env': (1,), 'final': (1, 2, 3, 4, 5),
               'cv5': (1, 2, 3, 4, 5), 'cv5s': (1, 2, 3, 4, 5), 'folds5': (1, 2, 3, 4, 5)}
SPLIT_MAKERS = {'combined': 'make_combined_split.py', 'manual': 'import_manual_split.py',
                'env': 'make_env_split.py', 'final': 'make_final_split.py', 'cv5': 'make_cv5_split.py',
                'cv5s': 'make_cv5_split.py --stratify', 'folds5': 'make_folds5_split.py'}
EXCLUDE_FILE = ROOT / 'excluded_images.csv'   # images left out of training and evaluation
CACHE_ROOT = ROOT / 'cache'
GRAY = 128
# Training-time colour jitter per augmentation level. No hue jitter: colour
# (dark gills, white spots) is diagnostic.
JITTER = {'standard': dict(brightness=.1, contrast=.1, saturation=.05),
          'strong': dict(brightness=.25, contrast=.25, saturation=.15),
          'heavy': dict(brightness=.3, contrast=.3, saturation=.2)}
# 'heavy' only. No hue changes anywhere: colour is part of the disease signs.
HEAVY_TRIVIAL_P = 0.5            # TrivialAugmentWide (Muller & Hutter 2021) on half the images
HEAVY_BLUR_P = 0.15              # phone-camera softness
HEAVY_ERASE_P = 0.25             # random erasing (Zhong et al. 2020): a hand or leaf covering part
CROP_SCALE = (0.5, 1.0)          # 'strong' only: random resized crop, share of the image kept
CROP_MIN_SHRIMP = 0.6            # segmented view: a crop must keep >= 60% of the shrimp's pixels


def load_excluded():
    """{id: reason} for the images listed in excluded_images.csv (empty if absent)."""
    if not EXCLUDE_FILE.is_file():
        return {}
    with EXCLUDE_FILE.open(newline='', encoding='utf-8') as file:
        return {r['id']: r.get('reason', '') for r in csv.DictReader(file)}


def load_table(exclude=True, split='grouped'):
    """All rows of the split file, minus excluded images when exclude=True.
    Exclusion only removes images; it never moves one between train/val/test,
    so it cannot create leakage and the split file (and its checksum) is unchanged.
    split='combined' reads combined_split.csv (3 folds); split='manual' reads
    manual_split.csv (one split in column fold1)."""
    if split != 'grouped':
        return _load_split_file(split, exclude)
    with SPLITS_FILE.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 2102 or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Expected the 2,102 unique approved image IDs.')
    for row in rows:
        if row['class'] not in CLASSES:
            raise ValueError('Unknown class in paired_splits.csv')
        for key in ('fold1', 'fold2', 'fold3'):
            if row[key] not in ('train', 'val', 'test'):
                raise ValueError(f'Invalid {key} assignment')
    if exclude:
        excluded = load_excluded()
        unknown = set(excluded) - {r['id'] for r in rows}
        if unknown:
            raise ValueError(f'excluded_images.csv lists unknown ids, e.g. {sorted(unknown)[:3]}')
        rows = [r for r in rows if r['id'] not in excluded]
    return rows


def _load_split_file(split, exclude):
    path = SPLIT_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f'{path.name} not found. Run {SPLIT_MAKERS[split]} first.')
    with path.open(newline='', encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'{path.name} lists an image twice.')
    for row in rows:
        if row['class'] not in CLASSES or any(row[f'fold{k}'] not in ('train', 'val', 'test', 'none')
                                              for k in SPLIT_FOLDS[split]):   # 'none' = not used in that fold
            raise ValueError(f'{path.name}: bad row {row["id"]}')
    if exclude:
        excluded = load_excluded()
        rows = [r for r in rows if r['id'] not in excluded]
    return rows


def _source_path(row, view):
    root = DATASET_DIRS[view].resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset folder not found: {root}')
    relative = row['original_path'] if view == 'original' else row['segmented_path']
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Unsafe image path: {relative}')
    return path


def views_of(view):
    """'mixed' trains on both views (each training image is drawn as original or
    segmented at random); 'bgswap' also pastes the shrimp onto the background of
    another training photo (any class). Both evaluate on original photos."""
    return ('original', 'segmented') if view in ('mixed', 'bgswap', 'bgswap2', 'swapeval', 'background') else (view,)


def check_view(rows, view):
    if view in ('mixed', 'bgswap', 'bgswap2', 'swapeval', 'background'):
        for v in views_of(view):
            check_view(rows, v)
        return
    missing = [r['id'] for r in rows if not _source_path(r, view).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} {view} images missing, e.g. {missing[:3]}')


def _load_full(row, view):
    """Returns (RGB image, mask or None). The segmented PNGs use constant gray
    outside the shrimp; the mask keeps colour jitter off that background."""
    with Image.open(_source_path(row, view)) as opened:
        image = ImageOps.exif_transpose(opened).convert('RGB')
    mask = None
    if view == 'segmented':
        foreground = np.any(np.asarray(image) != GRAY, axis=2).astype(np.uint8) * 255
        mask = Image.fromarray(foreground, 'L')
    return image, mask


def _cache_file(row, view, max_side):
    safe = re.sub(r'[^A-Za-z0-9_.-]', '_', row['id'])
    return CACHE_ROOT / f'{view}_{max_side}' / f'{safe}.png'


def build_cache(rows, view, max_side):
    if view in ('mixed', 'bgswap', 'bgswap2', 'swapeval', 'background'):
        for v in views_of(view):
            build_cache(rows, v, max_side)
        return
    """Shrinks every image once so epochs don't re-decode multi-megapixel JPEGs.
    Lossless PNG; the segmented mask is stored in the alpha channel (computed at
    full resolution, resized with nearest-neighbour so it stays exact)."""
    todo = [r for r in rows if not _cache_file(r, view, max_side).is_file()]
    if not todo:
        return
    print(f'Building image cache for {len(todo)} images (one-time) ...')
    for number, row in enumerate(todo, 1):
        image, mask = _load_full(row, view)
        scale = max_side / max(image.size)
        if scale < 1:
            size = tuple(max(1, round(x * scale)) for x in image.size)
            image = image.resize(size, Image.Resampling.BILINEAR)
            if mask is not None:
                mask = mask.resize(size, Image.Resampling.NEAREST)
        if mask is not None:
            image = image.convert('RGBA')
            image.putalpha(mask)
        path = _cache_file(row, view, max_side)
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        if number % 250 == 0 or number == len(todo):
            print(f'  cached {number}/{len(todo)}')


def letterbox(image, size, fill=GRAY):
    scale = size / max(image.size)
    shape = tuple(max(1, round(x * scale)) for x in image.size)
    image = image.resize(shape, Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (size, size), (fill, fill, fill))
    canvas.paste(image, ((size - shape[0]) // 2, (size - shape[1]) // 2))
    return canvas


class ShrimpDataset(Dataset):
    """augment: None (evaluation), 'standard' (first-round augmentation),
    'strong' (stronger jitter plus a random resized crop after letterboxing) or
    'heavy' (strong, plus any orientation, TrivialAugment, blur and random erasing:
    the photos show shrimp at every angle, from different phones and settings)."""
    def __init__(self, rows, view, image_size, augment=None, cache_side=None, swap_pool=None):
        if augment not in (None, 'standard', 'strong', 'heavy'):
            raise ValueError(f'Unknown augmentation level {augment!r}')
        self.rows, self.view, self.size, self.augment = rows, view, image_size, augment
        self.cache_side = cache_side
        # Photos whose backgrounds may be borrowed (always training photos), by class.
        self.pool_by_class = {}
        for r in (swap_pool if swap_pool is not None else rows):
            self.pool_by_class.setdefault(r['class'], []).append(r)
        self.jitter = transforms.ColorJitter(**JITTER[augment]) if augment else None
        self.crop = augment in ('strong', 'heavy')
        self.heavy = augment == 'heavy'
        if self.heavy:
            self.trivial = transforms.TrivialAugmentWide(fill=[GRAY, GRAY, GRAY])
            self.erase = transforms.RandomErasing(p=HEAVY_ERASE_P, scale=(0.02, 0.15), value=GRAY / 255)

    def __len__(self):
        return len(self.rows)

    def _load(self, row):
        view = self.view
        if view == 'mixed':     # each time an image is drawn: its original or segmented version
            view = 'segmented' if random.random() < SEGMENTED_SHARE else 'original'
        elif view == 'background':
            # Diagnostic: the shrimp's whole bounding box (plus a margin) painted gray, so
            # neither the shrimp nor its outline is visible; only the background is left.
            image, mask = self._shrimp_and_mask(row)
            box = mask.getbbox() if mask is not None else None
            if box is not None:
                w, h = image.size
                m = round(0.03 * max(w, h))
                image = image.copy()
                image.paste((GRAY,) * 3, (max(box[0] - m, 0), max(box[1] - m, 0), min(box[2] + m, w), min(box[3] + m, h)))
            return image, None
        elif view == 'bgswap2':
            draw = random.random()
            if draw < SWAP2_SHARE:
                swapped = self._swap_background(row, random, other_class=True,
                                                synthetic=random.random() < SWAP2_SYNTH)
                if swapped is not None:
                    return swapped, None
                view = 'original'
            else:
                view = 'segmented' if draw < SWAP2_SHARE + SWAP2_GRAY_SHARE else 'original'
        elif view == 'swapeval':
            # Evaluation: the shrimp on a background from another class's training photo,
            # chosen with a fixed seed per image so every epoch sees the same images.
            rng = random.Random(f'swapeval-{row["id"]}')
            swapped = self._swap_background(row, rng, other_class=True, synthetic=False)
            return (swapped, None) if swapped is not None else self._load_view(row, 'original')
        elif view == 'bgswap':
            draw = random.random()
            if draw < SWAP_SHARE:
                swapped = self._swap_background(row)
                if swapped is not None:
                    return swapped, None          # treated as an ordinary photo from here on
                view = 'original'
            else:
                view = 'segmented' if draw < SWAP_SHARE + SWAP_GRAY_SHARE else 'original'
        return self._load_view(row, view)

    def _load_view(self, row, view):
        if self.cache_side is None:
            return _load_full(row, view)
        with Image.open(_cache_file(row, view, self.cache_side)) as opened:
            opened.load()
            if opened.mode == 'RGBA':
                return opened.convert('RGB'), opened.getchannel('A')
            return opened.convert('RGB'), None

    def _shrimp_and_mask(self, row):
        image, _ = self._load_view(row, 'original')
        _, mask = self._load_view(row, 'segmented')
        if mask is None:
            return image, None
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
        return image, mask

    def _background_patch(self, rng=random, exclude_class=None):
        """The largest shrimp-free strip (left, right, top or bottom of the shrimp's
        box) of a random pool photo (of another class when exclude_class is given);
        None if no usable strip is found."""
        classes = [c for c in self.pool_by_class if c != exclude_class] or list(self.pool_by_class)
        for _ in range(4):
            image, mask = self._shrimp_and_mask(rng.choice(self.pool_by_class[rng.choice(classes)]))
            box = mask.getbbox() if mask is not None else None
            if box is None:
                continue
            w, h = image.size
            left, top, right, bottom = box
            strips = [(0, 0, left, h), (right, 0, w, h), (0, 0, w, top), (0, bottom, w, h)]
            strip = max(strips, key=lambda s: (s[2] - s[0]) * (s[3] - s[1]))
            if (strip[2] - strip[0]) * (strip[3] - strip[1]) >= 0.15 * w * h \
                    and min(strip[2] - strip[0], strip[3] - strip[1]) >= 24:
                return image.crop(strip)
        return None

    def _swap_background(self, row, rng=random, other_class=False, synthetic=False):
        """This photo's shrimp (cut out with its segmentation mask) pasted onto the
        background of another training photo (of another class when other_class), or
        onto a synthetic background, so the background stops telling the class."""
        image, mask = self._shrimp_and_mask(row)
        if mask is None or mask.getbbox() is None:
            return None
        box = mask.getbbox()
        if (box[2] - box[0]) * (box[3] - box[1]) > 0.97 * image.size[0] * image.size[1]:
            return None                                   # failed mask covering the whole photo
        if synthetic:
            background = synthetic_background(image.size, rng)
        else:
            patch = self._background_patch(rng, exclude_class=row['class'] if other_class else None)
            if patch is None:
                return None
            if rng.random() < 0.5:
                patch = TF.hflip(patch)
            background = patch.resize(image.size, Image.Resampling.BILINEAR)
        soft = mask.filter(ImageFilter.GaussianBlur(radius=1.5))   # no hard cut-out edge
        return Image.composite(image, background, soft)

    def __getitem__(self, index):
        row = self.rows[index]
        image, mask = self._load(row)
        if self.augment:
            image = self.jitter(image)
            if random.random() < .5:
                image = TF.hflip(image)
                if mask is not None:
                    mask = TF.hflip(mask)
            if random.random() < (.5 if self.heavy else .2):
                image = TF.vflip(image)
                if mask is not None:
                    mask = TF.vflip(mask)
            angle = random.uniform(-180, 180) if self.heavy else random.uniform(-15, 15)
            if self.heavy and mask is None:
                if random.random() < HEAVY_TRIVIAL_P:
                    image = self.trivial(image)
                if random.random() < HEAVY_BLUR_P:
                    image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
            image = TF.rotate(image, angle, interpolation=transforms.InterpolationMode.BILINEAR,
                              expand=True, fill=[GRAY, GRAY, GRAY])
            if mask is not None:
                mask = TF.rotate(mask, angle, expand=True, fill=0)
        image = letterbox(image, self.size)
        if mask is not None:
            mask = letterbox(mask.convert('RGB'), self.size, fill=0).convert('L')
            image = Image.composite(image, Image.new('RGB', image.size, (GRAY,) * 3), mask)
        if self.crop:
            image = self._random_crop(image, mask)   # after compositing: background stays plain gray
        tensor = TF.to_tensor(image)                 # RGB in [0, 1]
        if self.heavy:
            tensor = self.erase(tensor)
        return tensor, CLASSES.index(row['class'])

    def _random_crop(self, image, mask):
        """Random resized crop. With a shrimp mask (segmented view), crops that cut
        away most of the shrimp are re-drawn; after 10 failures the full image is used."""
        shrimp = np.asarray(mask) > 0 if mask is not None else None
        total = shrimp.sum() if shrimp is not None else 0
        for _ in range(10):
            top, left, h, w = transforms.RandomResizedCrop.get_params(image, CROP_SCALE, (3 / 4, 4 / 3))
            if not total or shrimp[top:top + h, left:left + w].sum() >= CROP_MIN_SHRIMP * total:
                break
        else:
            top, left, h, w = 0, 0, image.height, image.width
        return TF.resized_crop(image, top, left, h, w, [self.size, self.size],
                               interpolation=transforms.InterpolationMode.BILINEAR)


def synthetic_background(size, rng):
    """A made-up background: a plain muted colour, a two-colour gradient or smooth
    noise, so the model also meets backgrounds that belong to no class."""
    w, h = size
    def colour():
        return np.array([rng.randint(40, 220) for _ in range(3)], dtype=np.float32)
    kind = rng.random()
    if kind < 1 / 3:
        a = np.broadcast_to(colour(), (h, w, 3)).copy()
    elif kind < 2 / 3:
        t = np.linspace(0, 1, w if rng.random() < .5 else h, dtype=np.float32)
        t = t[None, :, None] if len(t) == w else t[:, None, None]
        a = colour() * (1 - t) + colour() * t
        a = np.broadcast_to(a, (h, w, 3)).copy()
    else:
        small = np.array([[colour() for _ in range(6)] for _ in range(6)], dtype=np.float32)
        a = np.asarray(Image.fromarray(small.astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
                       dtype=np.float32)
    a = 0.5 * a + 0.5 * a.mean(axis=2, keepdims=True)          # half-desaturated: muted, photo-like
    noise = np.random.RandomState(rng.randrange(2 ** 31)).normal(0, 6, a.shape).astype(np.float32)
    a = np.clip(a + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(a).filter(ImageFilter.GaussianBlur(radius=2))


def _seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(rows, view, fold, image_size, batch_size, num_workers, seed, cache_side=None,
                 augment='standard', train_on_val=False, swap_val=False):
    key = f'fold{fold}'
    parts = {name: [r for r in rows if r[key] == name] for name in ('train', 'val', 'test')}
    for name, selected in parts.items():
        if {r['class'] for r in selected} != set(CLASSES):
            raise ValueError(f'Fold {fold} {name} is missing a class.')
    if train_on_val:   # final refit: validation images join training; test stays untouched
        parts['train'] = parts['train'] + parts['val']
    eval_view = 'original' if view in ('mixed', 'bgswap', 'bgswap2') else view   # evaluate on original photos
    datasets = {name: ShrimpDataset(selected, view if name == 'train' else eval_view, image_size,
                                    augment if name == 'train' else None, cache_side,
                                    swap_pool=parts['train'])
                for name, selected in parts.items()}
    datasets['train_eval'] = ShrimpDataset(parts['train'], eval_view, image_size, None, cache_side)
    if swap_val:   # validation photos with another class's background (fixed per image)
        datasets['val_swap'] = ShrimpDataset(parts['val'], 'swapeval', image_size, None, cache_side,
                                             swap_pool=parts['train'])
    loaders = {}
    for name, dataset in datasets.items():
        # Augmentation makes training the expensive loader; evaluation needs fewer
        # workers (each worker is a full Python process on Windows).
        workers = num_workers if name == 'train' else min(num_workers, 2)
        # A training batch of a single image breaks BatchNorm on flat features
        # (FeatherNetX's head), so drop the last batch only when it would hold one
        # image (e.g. 1,121 = 70 x 16 + 1). Every other case keeps all images.
        drop_last = name == 'train' and len(dataset) % batch_size == 1
        loaders[name] = DataLoader(
            dataset, batch_size=batch_size, shuffle=name == 'train', drop_last=drop_last,
            num_workers=workers, persistent_workers=workers > 0,
            pin_memory=torch.cuda.is_available(), worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(seed + fold))
    counts = {name: dict(Counter(r['class'] for r in selected)) for name, selected in parts.items()}
    return loaders, parts, counts
