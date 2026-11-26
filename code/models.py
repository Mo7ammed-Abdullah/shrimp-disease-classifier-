"""Model zoo. Every model takes RGB images in [0, 1] and returns class logits,
so any teacher can be paired with any student."""
from __future__ import annotations

import torch
from torch import nn
import torchvision.models as tvm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageNetModel(nn.Module):
    """Wraps a torchvision model and applies ImageNet normalisation inside."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class MobileViTModel(nn.Module):
    """Apple MobileViT expects BGR in [0, 1] with no normalisation."""
    def __init__(self, num_classes):
        super().__init__()
        from transformers import MobileViTForImageClassification
        self.net = MobileViTForImageClassification.from_pretrained(
            'apple/mobilevit-xx-small', num_labels=num_classes, ignore_mismatched_sizes=True)

    def forward(self, x):
        return self.net(pixel_values=x.flip(1)).logits


def _replace_linear(container, index, num_classes):
    old = container[index]
    container[index] = nn.Linear(old.in_features, num_classes)


def _convnext_tiny(n, pretrained):
    net = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    _replace_linear(net.classifier, 2, n)
    return ImageNetModel(net)


def _efficientnet_b2(n, pretrained):
    net = tvm.efficientnet_b2(weights=tvm.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None)
    _replace_linear(net.classifier, 1, n)
    return ImageNetModel(net)


def _mobilenet_v3_large(n, pretrained):
    net = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)
    _replace_linear(net.classifier, 3, n)
    return ImageNetModel(net)


def _mobilenet_v3_small(n, pretrained, hidden=1024):
    """hidden=1024 is torchvision's head (576 -> 1024 -> classes); that one hidden
    layer holds ~0.59 M of the model's 1.52 M parameters. Smaller widths shrink it;
    hidden=0 drops it (576 -> classes). The backbone keeps its ImageNet weights."""
    net = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    if hidden == 1024:
        _replace_linear(net.classifier, 3, n)
    elif hidden == 0:
        net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(576, n))
    else:
        net.classifier = nn.Sequential(nn.Linear(576, hidden), nn.Hardswish(), nn.Dropout(0.2),
                                       nn.Linear(hidden, n))
    return ImageNetModel(net)


def _timm_slim(variant):
    """A timm ImageNet model with the same slim head as mobilenet_v3_small_slim:
    the 1x1 head convolution after pooling (to 1024 or 1280 channels) is dropped
    and the pooled features go straight to the classes. Works for timm's
    MobileNetV3, MobileNetV4 and LCNet. Needs the timm package (pip install timm)."""
    def build(n, pretrained):
        import timm
        net = timm.create_model(variant, pretrained=pretrained, num_classes=n, drop_rate=0.2)
        net.conv_head = nn.Identity()
        for name in ('norm_head', 'act2'):
            if hasattr(net, name):
                setattr(net, name, nn.Identity())
        net.classifier = nn.Linear(net.num_features, n)
        return ImageNetModel(net)
    return build


def _feathernetx(n, pretrained):
    """The base paper's model. No ImageNet weights exist, so it trains from
    scratch, as in the paper; ImageNet normalisation as in the paper."""
    from feathernetx import feathernetx_tiny
    return ImageNetModel(feathernetx_tiny(n))


def _shufflenet(builder, weights):
    def build(n, pretrained):
        net = builder(weights=weights if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, n)
        return ImageNetModel(net)
    return build


# name: (builder, default learning rate, role)
MODELS = {
    'convnext_tiny':      (_convnext_tiny, 1e-4, 'teacher'),
    'efficientnet_b2':    (_efficientnet_b2, 3e-4, 'teacher'),
    'mobilenet_v3_large': (_mobilenet_v3_large, 5e-4, 'student / mid-size'),
    'mobilenet_v3_small': (_mobilenet_v3_small, 1e-3, 'student'),
    'mobilenet_v3_small_h256': (lambda n, p: _mobilenet_v3_small(n, p, hidden=256), 1e-3, 'student, smaller head'),
    'mobilenet_v3_small_slim': (lambda n, p: _mobilenet_v3_small(n, p, hidden=0), 1e-3, 'student, no hidden head layer'),
    'mobilenet_v3_small_075_slim': (_timm_slim('mobilenetv3_small_075.lamb_in1k'), 1e-3,
                                    'slim head, 0.75 width (0.58 M parameters; timm)'),
    'mobilenet_v3_small_050_slim': (_timm_slim('mobilenetv3_small_050.lamb_in1k'), 1e-3,
                                    'slim head, 0.5 width (0.27 M parameters; timm)'),
    'lcnet_100_slim':     (_timm_slim('lcnet_100.ra2_in1k'), 1e-3,
                           'PP-LCNet 1.0, slim head (1.02 M parameters; CPU-oriented; timm)'),
    'mobilenet_v4_conv_small_slim': (_timm_slim('mobilenetv4_conv_small.e2400_r224_in1k'), 1e-3,
                                     'MobileNetV4-Conv-Small, slim head (1.26 M parameters; timm)'),
    'shufflenet_v2_x1_0': (_shufflenet(tvm.shufflenet_v2_x1_0, tvm.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1), 1e-3, 'student'),
    'shufflenet_v2_x0_5': (_shufflenet(tvm.shufflenet_v2_x0_5, tvm.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1), 1e-3, 'student'),
    'mobilevit_xxs':      (lambda n, pretrained: MobileViTModel(n), 5e-4, 'student (hybrid transformer)'),
    'feathernetx':        (_feathernetx, 1e-4, 'base-paper baseline (lr 1e-4 as in the paper)'),
}


def build_model(name, num_classes, pretrained=True):
    if name not in MODELS:
        raise ValueError(f'Unknown model {name!r}. Choose from: {", ".join(MODELS)}')
    return MODELS[name][0](num_classes, pretrained)


def default_lr(name):
    return MODELS[name][1]
