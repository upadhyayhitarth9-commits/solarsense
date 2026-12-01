"""Model definitions. Week 1: a small CNN trained from scratch.

Next step (transfer learning) adds pretrained ResNet / EfficientNet models to
build_model(), so the training code never needs to change.
"""

from __future__ import annotations

import torch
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


def build_model(name: str, num_classes: int = 6) -> nn.Module:
    if name == "small_cnn":
        return SmallCNN(num_classes=num_classes)
    raise ValueError(f"Unknown model '{name}'. Available: small_cnn")
