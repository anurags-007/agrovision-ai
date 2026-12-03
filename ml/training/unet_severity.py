"""Lightweight U-Net with MobileNetV3 encoder for 3-class Leaf + Lesion semantic segmentation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LeafLesionUNet(nn.Module):
    """3-class semantic segmentation U-Net (0=background, 1=healthy_leaf, 2=lesion) on MobileNetV3-Small."""

    def __init__(self, num_classes: int = 3, pretrained_encoder: bool = False) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained_encoder else None
        backbone = models.mobilenet_v3_small(weights=weights).features
        # Stage indices for MobileNetV3-Small multi-scale skip features
        self.enc1 = backbone[:2]   # /2, 16 ch
        self.enc2 = backbone[2:4]  # /4, 24 ch
        self.enc3 = backbone[4:9]  # /8, 48 ch
        self.enc4 = backbone[9:]   # /16, 576 ch

        self.up3 = _ConvBlock(576 + 48, 128)
        self.up2 = _ConvBlock(128 + 24, 64)
        self.up1 = _ConvBlock(64 + 16, 32)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)

        d3 = F.interpolate(s4, size=s3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.up3(torch.cat([d3, s3], dim=1))

        d2 = F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.up2(torch.cat([d2, s2], dim=1))

        d1 = F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.up1(torch.cat([d1, s1], dim=1))

        logits = self.head(d1)
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
