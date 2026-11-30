"""CNN classifier (torchvision EfficientNet / ResNet backbones) and the DANN components."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torchvision.models as tvm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Classifier(nn.Module):
    """Backbone -> global average pool -> dropout -> linear.

    Takes images in [0,1]; ImageNet normalization happens inside, so augmentation, Grad-CAM and
    visualization all work on plain images.
    """

    def __init__(self, arch: str = "efficientnet_b0", num_classes: int = 6, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.arch = arch
        weights = tvm.get_model_weights(arch).DEFAULT if pretrained else None
        m = tvm.get_model(arch, weights=weights)
        if arch.startswith("efficientnet"):
            self.features = m.features
            feat_dim = m.classifier[-1].in_features
        elif arch.startswith("resnet"):
            self.features = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
            feat_dim = m.fc.in_features
        else:
            raise ValueError(f"unsupported architecture {arch}; use efficientnet_b* or resnet*")
        self.feat_dim = feat_dim
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(feat_dim, num_classes)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """Last convolutional feature map (B,C,h,w) - the layer Grad-CAM explains."""
        return self.features((x - self.mean) / self.std)

    def head(self, fmap: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.pool(fmap).flatten(1)))

    def forward(self, x: torch.Tensor, return_features: bool = False):
        fmap = self.feature_map(x)
        feat = self.pool(fmap).flatten(1)
        logits = self.fc(self.drop(feat))
        return (logits, feat) if return_features else logits


def load_checkpoint(path, device="cpu", pretrained: bool = False) -> tuple[Classifier, dict]:
    """Rebuild a model from a checkpoint written by ``engine.save_model``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = Classifier(cfg["arch"], cfg["num_classes"], pretrained=pretrained, dropout=cfg.get("dropout", 0.2))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


# --------------------------------------------------------------------------------------
# DANN
# --------------------------------------------------------------------------------------
class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identity in the forward pass, gradient multiplied by -lam in the backward pass."""
    return _GradReverse.apply(x, lam)


class DomainDiscriminator(nn.Module):
    """Predicts source (0) vs target (1) from pooled backbone features."""

    def __init__(self, in_dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                 nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(1)


def dann_lambda(progress: float, max_lambda: float = 1.0, gamma: float = 10.0) -> float:
    """Ganin & Lempitsky schedule: ramps smoothly from 0 to ``max_lambda`` as training progresses (0..1)."""
    return max_lambda * (2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)
