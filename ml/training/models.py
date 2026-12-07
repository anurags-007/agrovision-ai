"""Deep learning model architectures with penultimate feature extraction for OOD scoring."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


class BaselineCNN(nn.Module):
    """4-stage custom Convolutional Neural Network trained from scratch as an empirical baseline."""

    def __init__(self, num_classes: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.features(x), 1)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x)
        logits = self.classifier[1:](feat)
        return logits, feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def forward_with_features(
    model: nn.Module, arch: str, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, penultimate_embedding) in a single forward pass."""
    arch_norm = arch.lower().strip()
    net: Any = model
    if hasattr(net, "forward_with_features"):
        return net.forward_with_features(x)

    if arch_norm in {"mobilenet_v3_large", "mobilenet_v3_small", "efficientnet_b0", "efficientnet_v2_s"}:
        feat = torch.flatten(net.avgpool(net.features(x)), 1)
        logits = net.classifier(feat)
        return logits, feat
    if arch_norm in {"convnext_tiny", "convnext_small"}:
        feat = net.avgpool(net.features(x))
        normed = net.classifier[0](feat)
        logits = net.classifier[1:](normed)
        return logits, torch.flatten(normed, 1)
    if arch_norm == "swin_tiny":
        feat = net.features(x)
        feat = net.norm(feat)
        feat = net.permute(feat)
        feat = torch.flatten(net.avgpool(feat), 1)
        logits = net.head(feat)
        return logits, feat

    logits = net(x)
    return logits, logits


def _last_linear(mod: nn.Module) -> nn.Linear:
    if isinstance(mod, nn.Linear):
        return mod
    for child in reversed(list(mod.modules())):
        if isinstance(child, nn.Linear):
            return child
    raise ValueError("No Linear layer found in classifier head.")


def forward_with_features_and_cam(
    model: nn.Module, arch: str, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (logits, penultimate_embedding, spatial_cam[B, K, H, W]) in a single pass."""
    arch_norm = arch.lower().strip()
    net: Any = model
    if arch_norm == "baseline_cnn" and hasattr(net, "features"):
        spatial = net.features[:-1](x)
        feat = torch.flatten(net.features[-1](spatial), 1)
        logits = net.classifier[1:](feat)
        act = torch.relu(spatial).mean(dim=1, keepdim=True)
        cam = act.expand(-1, logits.shape[1], -1, -1)
        return logits, feat, cam

    if arch_norm in {"convnext_tiny", "convnext_small"}:
        spatial = net.features(x)
        feat = net.avgpool(spatial)
        normed = net.classifier[0](feat)
        logits = net.classifier[1:](normed)
        normed_spatial = net.classifier[0](spatial)
        head_linear = _last_linear(net.classifier)
        cam = F.conv2d(normed_spatial, head_linear.weight[:, :, None, None])
        return logits, torch.flatten(normed, 1), cam

    if arch_norm in {"efficientnet_b0", "efficientnet_v2_s"}:
        spatial = net.features(x)
        feat = torch.flatten(net.avgpool(spatial), 1)
        logits = net.classifier(feat)
        head_linear = _last_linear(net.classifier)
        cam = F.conv2d(spatial, head_linear.weight[:, :, None, None])
        return logits, feat, cam

    if arch_norm in {"mobilenet_v3_large", "mobilenet_v3_small"}:
        spatial = net.features(x)
        feat = torch.flatten(net.avgpool(spatial), 1)
        logits = net.classifier(feat)
        first_lin = net.classifier[0]
        last_lin = _last_linear(net.classifier)
        proj = F.hardswish(F.conv2d(spatial, first_lin.weight[:, :, None, None], first_lin.bias))
        cam = F.conv2d(proj, last_lin.weight[:, :, None, None])
        return logits, feat, cam

    if arch_norm == "swin_tiny":
        spatial_nhwc = net.norm(net.features(x))
        spatial = net.permute(spatial_nhwc)
        feat = torch.flatten(net.avgpool(spatial), 1)
        logits = net.head(feat)
        head_linear = _last_linear(net.head)
        cam = F.conv2d(spatial, head_linear.weight[:, :, None, None])
        return logits, feat, cam

    logits, feat = forward_with_features(model, arch, x)
    cam = logits[:, :, None, None].expand(-1, -1, 7, 7)
    return logits, feat, cam


def _set_trainable(module: nn.Module, trainable: bool) -> None:
    for param in module.parameters():
        param.requires_grad = trainable


SUPPORTED_ARCHS = (
    "baseline_cnn",
    "mobilenet_v3_large",
    "mobilenet_v3_small",
    "efficientnet_b0",
    "efficientnet_v2_s",
    "convnext_tiny",
    "convnext_small",
    "swin_tiny",
)


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Instantiate BaselineCNN or a modern pretrained vision backbone."""
    arch_norm = arch.lower().strip()
    if arch_norm == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes, dropout=dropout)

    if arch_norm == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        if freeze_backbone:
            _set_trainable(model.features, False)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
        return model

    if arch_norm == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        if freeze_backbone:
            _set_trainable(model.features, False)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )
        return model

    if arch_norm == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            _set_trainable(model.features, False)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch_norm == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        if freeze_backbone:
            _set_trainable(model.features, False)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch_norm == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        if freeze_backbone:
            _set_trainable(model.features, False)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch_norm == "convnext_small":
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        model = models.convnext_small(weights=weights)
        if freeze_backbone:
            _set_trainable(model.features, False)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch_norm == "swin_tiny":
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        model = models.swin_t(weights=weights)
        if freeze_backbone:
            _set_trainable(model.features, False)
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported architecture '{arch}'. Expected one of: {', '.join(SUPPORTED_ARCHS)}"
    )
