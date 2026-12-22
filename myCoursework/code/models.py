"""Три модели: baseline CNN (с нуля), EfficientNet-B0 (transfer), DINOv2 + attention."""
from __future__ import annotations

import torch
import torch.nn as nn

import config


# ---------------------------------------------------------------- baseline ---
class BaselineCNN(nn.Module):
    """Компактная свёрточная сеть, обучаемая с нуля.

    4 блока Conv-BN-ReLU-Pool (32/64/128/256) -> GAP -> Dropout -> FC.
    """

    def __init__(self, num_classes: int = config.NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32),    # 224 -> 112
            self._block(32, 64),   # 112 -> 56
            self._block(64, 128),  # 56 -> 28
            self._block(128, 256), # 28 -> 14
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    @staticmethod
    def _block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


# ------------------------------------------------------- transfer learning ---
def build_efficientnet(num_classes: int = config.NUM_CLASSES,
                       pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0, предобученный на ImageNet, с новой головой."""
    from torchvision.models import (EfficientNet_B0_Weights,
                                    efficientnet_b0)
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features,
                                    num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Заморозить всё, кроме классификатора."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_backbone(model: nn.Module) -> None:
    """Разморозить всю сеть (для этапа дообучения)."""
    for p in model.parameters():
        p.requires_grad = True


# ------------------------------------------------------------------ DINOv2 ---
class DinoAttentionHead(nn.Module):
    """Attention-голова над замороженными признаками DINOv2.

    Вход: токены формы (B, T, D) — CLS-токен + 256 патч-токенов ViT-S/14.
    Механизм внимания с обучаемым запросом q формирует взвешенную сумму
    патч-токенов; она конкатенируется с CLS-токеном и подаётся в MLP-классификатор.
    """

    def __init__(self, dim: int = 384,
                 num_classes: int = config.NUM_CLASSES,
                 dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.scale = dim ** -0.5
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        # кэш весов внимания последнего прямого прохода (для визуализации)
        self.last_attention: torch.Tensor | None = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.norm(tokens)
        cls = x[:, 0, :]                            # CLS-токен
        patches = x[:, 1:, :]                       # патч-токены
        logits_attn = (self.q @ patches.transpose(-2, -1)) * self.scale
        attn = logits_attn.softmax(dim=-1)          # (B, 1, T-1)
        self.last_attention = attn.detach()
        pooled = (attn @ patches).squeeze(1)        # (B, D)
        return self.mlp(torch.cat([cls, pooled], dim=1))


def build_dino_backbone(device: torch.device) -> nn.Module:
    """Загрузить замороженный DINOv2 ViT-S/14 (реализация timm,
    веса с HuggingFace: timm/vit_small_patch14_dinov2.lvd142m)."""
    import timm
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m",
                              pretrained=True, dynamic_img_size=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model.to(device)
