"""FeatherNetX, the base paper's architecture, for a head-to-head comparison
on our leak-free splits.

Source: Sharma et al., "FeatherNetX: A Lightweight CNN Architecture for Shrimp
Diseases Automatic Classification", Scientific Reports (2026), code at
github.com/sand198/shrimp_lightweight. The architecture file (model_main.py) was
later deleted from that repository; this is a faithful port of the version in
commit 99355f6 (3 Feb 2026). The repository has no licence file; it is
reproduced here only as a cited baseline for academic comparison.

Verified: the authors' published weights (best_model.pth, 4 classes) load into
feathernetx_tiny() with strict=True, and the parameter count is 738,806
(the paper's 0.739 M).
"""
from __future__ import annotations

import math

import torch
from torch import nn


def _make_divisible(v, divisor=8, min_value=None):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        mask = (keep + torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device)).floor_()
        return x.div(keep) * mask


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=None, g=1, act=nn.SiLU, bias=False):
        super().__init__()
        p = (k - 1) // 2 if p is None else p
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=g, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = act() if act is not None else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class GhostModule(nn.Module):
    def __init__(self, in_ch, out_ch, ratio=2, kernel_size=3, dw_act=True):
        super().__init__()
        init_ch = math.ceil(out_ch / ratio)
        self.primary = ConvBNAct(in_ch, init_ch, k=1, act=nn.SiLU)
        self.cheap = ConvBNAct(init_ch, out_ch - init_ch, k=kernel_size, s=1, p=(kernel_size - 1) // 2,
                               g=init_ch, act=nn.SiLU if dw_act else None)

    def forward(self, x):
        x1 = self.primary(x)
        return torch.cat([x1, self.cheap(x1)], dim=1)


class ECALite(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(1, 2)
        y = self.conv(y).transpose(1, 2).unsqueeze(-1)
        return x * self.sigmoid(y)


class FeatherBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=3.0, kernel_size=3,
                 ghost_ratio=2, eca_k=3, drop_path=0.0):
        super().__init__()
        hidden = _make_divisible(in_ch * expand_ratio, 8)
        self.expand = GhostModule(in_ch, hidden, ratio=ghost_ratio, kernel_size=3, dw_act=False)
        self.dw = ConvBNAct(hidden, hidden, k=kernel_size, s=stride, g=hidden, act=nn.SiLU)
        self.project = GhostModule(hidden, out_ch, ratio=ghost_ratio, kernel_size=3, dw_act=False)
        self.eca = ECALite(out_ch, k_size=eca_k)
        self.has_res = stride == 1 and in_ch == out_ch
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        if self.has_res:
            self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        out = self.eca(self.project(self.dw(self.expand(x))))
        return x + self.res_scale * self.drop_path(out) if self.has_res else out


class CSPStage(nn.Module):
    def __init__(self, in_ch, out_ch, num_blocks, stride, expand_ratio, drop_path_rate):
        super().__init__()
        self.down = ConvBNAct(in_ch, out_ch, k=3, s=stride, act=nn.SiLU)
        mid = out_ch // 2
        self.part1 = ConvBNAct(out_ch, mid, k=1, act=nn.SiLU)
        self.part2 = ConvBNAct(out_ch, mid, k=1, act=nn.SiLU)
        self.blocks = nn.Sequential(*[
            FeatherBlock(mid, mid, expand_ratio=expand_ratio,
                         drop_path=drop_path_rate * i / max(1, num_blocks - 1))
            for i in range(num_blocks)])
        self.fuse = ConvBNAct(mid * 2, out_ch, k=1, act=nn.SiLU)

    def forward(self, x):
        x = self.down(x)
        return self.fuse(torch.cat([self.part1(x), self.blocks(self.part2(x))], dim=1))


class FeatherNetX(nn.Module):
    def __init__(self, num_classes=1000, stem_channels=24, channels=(48, 96, 192, 256),
                 layers=(2, 3, 5, 2), expand_ratio=3.0, drop_path_rate=0.0, width_mult=1.0, norm_head=True):
        super().__init__()
        stem_channels = _make_divisible(stem_channels * width_mult, 8)
        channels = tuple(_make_divisible(c * width_mult, 8) for c in channels)
        self.stem = nn.Sequential(
            ConvBNAct(3, stem_channels, k=3, s=2),
            ConvBNAct(stem_channels, stem_channels, k=3, g=stem_channels),
            ConvBNAct(stem_channels, stem_channels, k=1),
        )
        rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(layers))]
        starts = [0, layers[0], layers[0] + layers[1], layers[0] + layers[1] + layers[2]]
        ins = (stem_channels,) + channels[:3]
        for n in range(4):
            setattr(self, f'stage{n + 1}', CSPStage(
                ins[n], channels[n], layers[n], stride=2, expand_ratio=expand_ratio,
                drop_path_rate=rates[starts[n]] if layers[n] > 0 else 0.0))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.BatchNorm1d(channels[3]) if norm_head else nn.Identity(),
            nn.Linear(channels[3], num_classes, bias=True))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        return self.head(x)


def feathernetx_tiny(num_classes=1000):
    """The configuration the paper reports (0.739 M parameters with 4 classes)."""
    return FeatherNetX(num_classes=num_classes, stem_channels=16, channels=(48, 96, 160, 224),
                       layers=(2, 3, 4, 2), expand_ratio=3.0, drop_path_rate=0.0, width_mult=0.9)
