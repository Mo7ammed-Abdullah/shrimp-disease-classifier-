"""All experiment settings. Edit here, or override from the command line:

    python train.py --model convnext_tiny
    python train.py --model mobilenet_v3_small --kd --teacher convnext_tiny

Run `python train.py --help` for every override.
"""

# ---- Data -------------------------------------------------------------------
DATASET_VIEW = 'original'        # 'original' (with background) or 'segmented'
IMAGE_SIZE = 256                 # same as the MobileViT baseline; try 192 / 160 later
BATCH_SIZE = 16
NUM_WORKERS = 4                  # parallel image loading; set 0 if Windows gives worker errors
CACHE_IMAGES = True              # pre-shrink images once to disk -> much faster epochs
CACHE_MAX_SIDE = 512             # longest side of cached copies (must be >= IMAGE_SIZE)
FOLDS = (1, 2, 3)
USE_EXCLUSIONS = True            # drop the images listed in excluded_images.csv (label conflicts)

# ---- Model ------------------------------------------------------------------
# Choices: convnext_tiny, efficientnet_b2, mobilenet_v3_large, mobilenet_v3_small,
#          mobilenet_v3_small_h256, mobilenet_v3_small_slim, shufflenet_v2_x1_0,
#          shufflenet_v2_x0_5, mobilevit_xxs, feathernetx (the base paper's model)
MODEL_NAME = 'mobilenet_v3_small'

# ---- Training recipe --------------------------------------------------------
# 'baseline': the settings of the first round of runs (Nov 4-5).
# 'strong'  : heavier augmentation (random resized crops, stronger colour jitter)
#             plus mixup, fed identically to teacher and student, and longer
#             training; distillation leans more on the teacher (T=4, alpha=0.3).
# Command-line options (--epochs, --temperature, ...) override the recipe.
RECIPE = 'baseline'
RECIPES = {
    'baseline': dict(augment='standard', mixup_prob=0.0, mixup_alpha=0.4,
                     epochs=100, patience=15, min_epochs=20, kd_temperature=3.0, kd_alpha=0.5),
    'strong':   dict(augment='strong', mixup_prob=0.5, mixup_alpha=0.4,
                     epochs=150, patience=25, min_epochs=40, kd_temperature=4.0, kd_alpha=0.3),
    # 'heavy': the strong recipe with the 'heavy' augmentation (any orientation,
    # TrivialAugment, blur, random erasing); harder images, so a longer patience
    'heavy':    dict(augment='heavy', mixup_prob=0.5, mixup_alpha=0.4,
                     epochs=150, patience=30, min_epochs=40, kd_temperature=4.0, kd_alpha=0.3),
}

# ---- Knowledge distillation ------------------------------------------------
USE_DISTILLATION = False
TEACHER_NAME = 'convnext_tiny'
TEACHER_RUN = None               # None = newest finished teacher run for this DATASET_VIEW,
                                 # or a folder path such as r'outputs\original\convnext_tiny\20261105_101500'
# Temperature (how much to soften the teacher) and alpha (weight on the true
# label; 1 - alpha goes to the teacher) come from the recipe above.

# ---- Optimisation -----------------------------------------------------------
# Epochs, patience (epochs without val macro-F1 improvement before stopping) and
# the minimum number of epochs come from the recipe above.
WARMUP_EPOCHS = 3                # linear LR warm-up, then cosine decay
LEARNING_RATE = None             # None = per-model default (see models.py)
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.0
USE_AMP = True                   # mixed precision on the GPU: faster, less VRAM
TRACK_CLEAN_TRAIN = True         # also score the un-augmented train set each epoch (for curves)
SEED = 42
