# Lightweight Shrimp Disease Classifier (BG / Healthy / WSSV)

A 0.93 M-parameter image classifier that sorts a shrimp photo into **Black Gill (BG)**, **Healthy** or
**White Spot Syndrome Virus (WSSV)**. It is a MobileNetV3-Small with a slim head, trained with
knowledge distillation from a ConvNeXt-Tiny teacher, and comes with Grad-CAM explanations.

**Try it online:** [Hugging Face Space](https://huggingface.co/spaces/Mohammed-Abdullah/Shrimp-Disease-Classifier)

Undergraduate thesis project, International Islamic University Chittagong (IIUC).
This is a research prototype, not a substitute for laboratory diagnosis.

## Results

Group-aware 5-fold cross-validation on 1,925 images. Each image is tested exactly once, by the
model of the fold that did not train on it.

| Model | Params | GMACs | Accuracy (mean ± SD) | Macro-F1 | AUC |
|---|---|---|---|---|---|
| **MobileNetV3-Small slim + KD (this repo)** | **0.93 M** | **0.118** | **93.51 ± 1.22 %** | **0.931** | **0.978** |
| MobileNetV3-Small slim, no KD (ablation) | 0.93 M | 0.118 | 92.99 ± 0.79 % | 0.927 | 0.982 |
| ConvNeXt-Tiny (KD teacher) | 27.8 M | 9.12 | 96.16 ± 0.93 % | 0.961 | 0.989 |
| FeatherNetX (base paper, re-trained) | 0.74 M | 0.236 | 86.40 ± 1.94 % | 0.854 | 0.955 |

The table gives the mean over the five folds. Computed over all 1,925 test predictions pooled
together, the final model scores 93.51 % accuracy, macro-F1 0.932 and macro AUC 0.972.

Latency of the final model at batch size 1, FP32, 320 × 320 input: **6.1 ms** on an NVIDIA
RTX 4060 Laptop GPU and **12.0 ms** on an Intel Core i7-13620H using 10 CPU threads. The
checkpoint is 3.85 MB.

| | |
|---|---|
| ![Confusion matrix](results/aggregate_confusion.png) | ![ROC](results/aggregate_roc.png) |

**Explainability.** With the final model, Grad-CAM's peak falls on the shrimp in 90.0 % of
images (the pointing game), compared with 21.3 % for FeatherNetX. On average, 34.5 % of the
Grad-CAM energy lies on the shrimp, which covers 15 % of the image area. Full numbers are in
[`xai/xai_summary.csv`](xai/xai_summary.csv).

## Repository layout

```
weights/fold1.pt … fold5.pt   trained weights of the final model, one per fold (state_dict, 3.9 MB each)
code/                         training, evaluation, benchmark and XAI code + the exact fold split
results/                      per-fold metrics, predictions, curves, Grad-CAM; summary.json; run_config.json
results_teacher/              the same for the ConvNeXt-Tiny teacher (weights not included, see below)
xai/                          Grad-CAM / Grad-CAM++ analysis, masking test, per-image XAI tables
app/                          the Gradio web app (same code as the Hugging Face Space)
```

The Space serves `weights/fold5.pt`, which was chosen by its validation score.

## Quick start: use the trained model

```bash
python -m venv venv && venv\Scripts\activate        # Windows (Linux/macOS: source venv/bin/activate)
python -m pip install torch torchvision pillow
```

```python
import torch, torch.nn as nn, torchvision
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

CLASSES = ['BG', 'Healthy', 'WSSV']

class ImageNetModel(nn.Module):              # ImageNet normalisation is part of the model
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):
        return self.net((x - self.mean) / self.std)

net = torchvision.models.mobilenet_v3_small(weights=None)
net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(576, 3))      # slim head
model = ImageNetModel(net)
model.load_state_dict(torch.load('weights/fold5.pt', map_location='cpu', weights_only=True))
model.eval()

# Same preprocessing as training: longest side <= 512, then letterbox to 320 x 320 on gray (128)
img = ImageOps.exif_transpose(Image.open('shrimp.jpg')).convert('RGB')
for side in (512, 320):
    s = side / max(img.size)
    if side == 320 or s < 1:
        img = img.resize(tuple(max(1, round(v * s)) for v in img.size), Image.Resampling.BILINEAR)
canvas = Image.new('RGB', (320, 320), (128, 128, 128))
canvas.paste(img, ((320 - img.width) // 2, (320 - img.height) // 2))

with torch.no_grad():
    probs = model(TF.to_tensor(canvas).unsqueeze(0)).softmax(1)[0]
print({c: round(float(p), 3) for c, p in zip(CLASSES, probs)})
```

`app/app.py` holds the same preprocessing together with the Grad-CAM code.

## Run the web app locally

```bash
cd app
python -m pip install -r requirements.txt
python app.py            # opens at http://127.0.0.1:7860, loads ../weights/fold5.pt
```

## Reproduce training

The datasets are not included; see [Data](#data). Put the images in `final_dataset_original/`
(with the subfolders `BG/`, `Healthy/` and `WSSV/`) next to `code/`. The file
`code/folds5_split.csv` fixes the exact five folds, and `code/excluded_images.csv` lists the
images left out.

```powershell
cd code
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
.\run_kd_folds5.ps1        # teacher per fold -> student + KD (T=4, alpha=0.3 and 0.5) -> comparison
python xai.py              # Grad-CAM / masking analysis
python benchmark.py        # parameters, GMACs, latency
```

### Teacher (ConvNeXt-Tiny)

The teacher uses the same training code. It is defined in `code/models.py` (`convnext_tiny`:
torchvision ConvNeXt-Tiny with ImageNet-1k weights, whose last layer is replaced by a 3-class
layer) and trained with `code/train.py`, in the same way as the student but without KD:

```bash
python train.py --model convnext_tiny --split folds5 --recipe strong --image-size 320
```

Each fold's teacher is trained on that fold's training images only and never sees its test
images. Its results are in [`results_teacher/`](results_teacher/): 96.16 ± 0.93 % accuracy,
27.8 M parameters, 9.12 GMACs. The teacher weights are 111 MB per fold, above GitHub's 100 MB
file limit, so they are not in this repository.

On Linux or macOS, run the commands from `run_kd_folds5.ps1` directly. For example, the student
with KD is:

```bash
python train.py --model mobilenet_v3_small_slim --kd --teacher convnext_tiny \
  --teacher-run <teacher run folder> --temperature 4 --alpha 0.3 \
  --split folds5 --recipe strong --image-size 320
```

The thesis runs used Python 3.13.1, PyTorch 2.14.1 + CUDA 12.6, torchvision 0.29.1 and timm 1.0.31.
Every setting of the final run is in [`results/run_config.json`](results/run_config.json).

## Data

The 1,925 images were assembled from public sources:

- **ShrimpDiseaseImageBD**, Mendeley Data: https://data.mendeley.com/datasets/9dj4sk5d55/1
- **TigerShrimpBD**, Mendeley Data: https://data.mendeley.com/datasets/jhrtdj9txm/3
- Roboflow Universe datasets:
  - [BG](https://universe.roboflow.com/shrimp-immages/bg-1te9w) (CC BY 4.0)
  - [Shrimp Disease Classtification](https://universe.roboflow.com/anh-em-giuc/shrimp-disease-classtification) (Public Domain)
  - [Black Gill Disease](https://universe.roboflow.com/precision-aquatics-cife/black-gill-disease) (CC BY 4.0)
  - [Prawn disease detection](https://universe.roboflow.com/iml-project/prawn-disease-detection) (CC BY 4.0)

Please obtain the images from these sources under their own licences.
