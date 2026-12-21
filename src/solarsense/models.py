"""Model definitions: a small CNN trained from scratch (week 1) and ImageNet-pretrained
ResNet-18 / EfficientNet-B0 with a new final layer (SS-05). build_model() is the only
entry point, so the training code is the same for every model.
"""

from __future__ import annotations

import torch
import torchvision
from torch import nn


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, then halve the spatial size.

    Conv2d    : learns local patterns (edges first, then textures, then parts).
    BatchNorm : rescales activations batch by batch; makes training from
                scratch much more stable and lets us use a higher learning rate.
    ReLU      : the non-linearity.
    MaxPool2d : keeps the strongest response in each 2x2 window, halving
                height and width. Deeper layers therefore "see" a larger part
                of the image (a larger receptive field).
    bias=False: BatchNorm already adds a learnable shift, so a conv bias would
                be redundant.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )


class SmallCNN(nn.Module):
    """Baseline classifier: 4 conv blocks -> global average pool -> linear layer.

    Shapes for a 224x224 input (batch dimension omitted):
        input          3 x 224 x 224
        block 1       32 x 112 x 112
        block 2       64 x  56 x  56
        block 3      128 x  28 x  28
        block 4      256 x  14 x  14
        global pool  256              (average of each feature map)
        dropout + linear -> 6 class scores (logits)

    Global average pooling instead of flattening keeps the classifier tiny
    (256*6 weights rather than 256*14*14*6), which matters with < 1,000
    training images: fewer parameters means less room to memorise.
    """

    def __init__(self, num_classes: int = 6, channels=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in channels:
            blocks.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # No softmax here: nn.CrossEntropyLoss expects raw logits and applies
        # log-softmax internally (more numerically stable).
        return self.classifier(self.pool(self.features(x)))


def freeze_all_but(model: nn.Module, head: nn.Module) -> None:
    """Switch off training for every weight except those in `head`.

    requires_grad=False means the optimizer never changes that weight, so the
    pretrained features stay exactly as learned on ImageNet and only the new
    final layer learns. With few training images this means far fewer
    weights to fit, so less overfitting, and training is faster.
    """
    for p in model.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True


def build_model(
    name: str, num_classes: int = 6, pretrained: bool = True, freeze_backbone: bool = False
) -> nn.Module:
    if name == "small_cnn":
        if freeze_backbone:
            raise ValueError("small_cnn has no pretrained backbone to freeze")
        return SmallCNN(num_classes=num_classes)
    if name == "resnet18":
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        model = torchvision.models.resnet18(weights=weights)
        model.fc = nn.Linear(512, num_classes)
        if freeze_backbone:
            freeze_all_but(model, model.fc)
        return model
    if name == "efficientnet_b0":
        weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = torchvision.models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(1280, num_classes)
        if freeze_backbone:
            freeze_all_but(model, model.classifier)
        return model
    raise ValueError(f"Unknown model '{name}'. Available: small_cnn, resnet18, efficientnet_b0")
