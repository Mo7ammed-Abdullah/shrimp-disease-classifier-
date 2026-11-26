"""Shrimp disease classifier (BG / Healthy / WSSV) - Hugging Face Space.

Model: MobileNetV3-Small with a slim head (dropout + one 576->3 linear layer), trained with
knowledge distillation from a ConvNeXt-Tiny teacher. 0.93 M parameters, 0.118 GMACs per
320x320 image. 5-fold cross-validated test accuracy 93.51 % (the deployed model is fold 5,
chosen by its validation score). Hosted on a Hugging Face ZeroGPU Space; also runs on CPU.
"""
import time
from pathlib import Path

try:
    import spaces   # Hugging Face ZeroGPU; import before torch. Has no effect outside ZeroGPU.
except ImportError:  # running locally: make @spaces.GPU a no-op
    class spaces:
        @staticmethod
        def GPU(*args, **kwargs):
            return lambda fn: fn
import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.functional as TF
from matplotlib import colormaps
from PIL import Image, ImageOps

CLASSES = ['BG', 'Healthy', 'WSSV']
NAMES = {'BG': 'Black Gill (BG)', 'Healthy': 'Healthy', 'WSSV': 'White Spot Syndrome Virus (WSSV)'}
SIZE, CACHE_SIDE, GRAY = 320, 512, 128
LOW_CONFIDENCE = 0.60
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class ImageNetModel(nn.Module):
    """Same wrapper as in training: ImageNet normalisation is part of the model."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_model():
    net = torchvision.models.mobilenet_v3_small(weights=None)
    net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(576, len(CLASSES)))   # slim head
    model = ImageNetModel(net)
    here = Path(__file__).resolve().parent
    path = here / 'model.pt'                                  # on the Space
    if not path.exists():
        path = here.parent / 'weights' / 'fold5.pt'           # in the GitHub repo
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


MODEL = build_model().to(DEVICE)
CACHE = {}


def _keep_features(_module, _inputs, output):
    """Store the last feature map and its gradient for Grad-CAM (returns None: output unchanged)."""
    if output.requires_grad:
        CACHE['act'] = output
        output.register_hook(lambda grad: CACHE.__setitem__('grad', grad))


MODEL.net.features.register_forward_hook(_keep_features)


def preprocess(image):
    """Exactly the evaluation pipeline of training: EXIF orientation, RGB, longest side <= 512
    (bilinear), letterbox to 320 x 320 on gray (128) without distortion, values in [0, 1]."""
    image = ImageOps.exif_transpose(image).convert('RGB')
    scale = CACHE_SIDE / max(image.size)
    if scale < 1:
        image = image.resize(tuple(max(1, round(v * scale)) for v in image.size), Image.Resampling.BILINEAR)
    scale = SIZE / max(image.size)
    shape = tuple(max(1, round(v * scale)) for v in image.size)
    resized = image.resize(shape, Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (SIZE, SIZE), (GRAY,) * 3)
    offset = ((SIZE - shape[0]) // 2, (SIZE - shape[1]) // 2)
    canvas.paste(resized, offset)
    return canvas, TF.to_tensor(canvas)[None], (offset, shape)


def gradcam_overlay(canvas, cam, box):
    cam = F.interpolate(cam.float().cpu()[None, None], (SIZE, SIZE), mode='bilinear', align_corners=False)[0, 0].numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    heat = (colormaps['jet'](cam)[..., :3] * 255).astype(np.uint8)
    blended = (0.55 * np.asarray(canvas) + 0.45 * heat).astype(np.uint8)
    (x, y), (w, h) = box
    return Image.fromarray(blended).crop((x, y, x + w, y + h))   # drop the gray padding


def _sync():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()


@spaces.GPU(duration=20)
def run_model(x):
    """Forward pass (timed) and Grad-CAM for the predicted class; runs on the GPU on ZeroGPU."""
    x = x.to(DEVICE)
    with torch.no_grad():
        MODEL(x)                                   # warm-up (first CUDA call is slow)
        _sync()
        start = time.perf_counter()
        probs = MODEL(x).softmax(1)[0]
        _sync()
    ms = (time.perf_counter() - start) * 1000
    pred = int(probs.argmax())
    MODEL.zero_grad(set_to_none=True)
    logits = MODEL(x)
    logits[0, pred].backward()
    a, g = CACHE['act'][0].detach(), CACHE['grad'][0].detach()
    cam = F.relu((g.mean((1, 2), keepdim=True) * a).sum(0))
    return probs.cpu(), cam.cpu(), ms


def predict(image):
    if image is None:
        return None, None, 'Please upload a photo of a shrimp.'
    canvas, x, box = preprocess(image)
    probs, cam, ms = run_model(x)
    pred = int(probs.argmax())
    overlay = gradcam_overlay(canvas, cam, box)
    conf = float(probs[pred])
    label = CLASSES[pred]
    text = f'### Prediction: {NAMES[label]}\nConfidence: **{100 * conf:.1f}%** · model inference time: {ms:.1f} ms on {"GPU" if DEVICE == "cuda" else "CPU"}'
    if conf < LOW_CONFIDENCE:
        text += ('\n\n⚠️ **Low confidence.** The model is unsure; retake the photo with the whole shrimp in view, '
                 'in good light, or have it checked by an expert.')
    return {NAMES[c]: float(p) for c, p in zip(CLASSES, probs)}, overlay, text


ABOUT = """
**What it does.** Classifies a photograph of a shrimp as **Black Gill (BG)**, **Healthy** or **White Spot Syndrome
Virus (WSSV)**, and shows a Grad-CAM heatmap of the image regions that most influenced the prediction.

**Model.** MobileNetV3-Small (ImageNet-pretrained) with a slim classification head, trained with knowledge
distillation from a ConvNeXt-Tiny teacher: **0.93 M parameters, 0.118 GMACs, 3.9 MB weights**. Group-aware five-fold
cross-validation on 1,925 deduplicated images (ShrimpDiseaseImageBD, TigerShrimpBD and Roboflow images):
**93.51 % accuracy, macro-F1 0.932**. The deployed weights are those of fold 5, selected by validation score.

**Limitations.** Research prototype, not a diagnostic tool. It only knows three classes, so any image, including
photos that are not shrimp or show other diseases, receives one of them. It was trained on photographs from a
limited number of farms in Bangladesh; explainability analysis showed that photo backgrounds also influence its
decisions, so accuracy on photos from new farms or settings may be lower. Confirm suspected disease with a
laboratory test.

*B.Sc. thesis project, Department of CSE, International Islamic University Chittagong (IIUC).*
"""

with gr.Blocks(title='Shrimp Disease Classifier') as demo:
    gr.Markdown('# Shrimp Disease Classifier\nUpload or take a photo of a single shrimp. '
                'The first request after a quiet period may take a few seconds while a GPU is assigned.')
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type='pil', label='Shrimp photo', sources=['upload', 'webcam', 'clipboard'])
            btn = gr.Button('Classify', variant='primary')
        with gr.Column():
            out_text = gr.Markdown()
            out_label = gr.Label(num_top_classes=3, label='Class probabilities')
            out_cam = gr.Image(type='pil', label='Grad-CAM: regions that drove the prediction (red = most)')
    btn.click(predict, inp, [out_label, out_cam, out_text])
    inp.upload(predict, inp, [out_label, out_cam, out_text])
    with gr.Accordion('About the model and its limitations', open=False):
        gr.Markdown(ABOUT)

if __name__ == '__main__':
    demo.launch()
