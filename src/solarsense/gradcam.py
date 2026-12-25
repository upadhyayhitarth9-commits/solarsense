"""Grad-CAM: which part of a photo made the model choose its class (SS-06).

Idea (Selvaraju et al., 2017): the last convolutional layer still keeps a coarse
spatial map of the image (7 x 7 for a 224 x 224 input). For the chosen class we ask
how much the class score would change if each feature map changed (its gradient),
average that per feature map to get one importance weight per map, and add up the
maps with those weights. Places that pushed the score up light up.

We use it as a shortcut detector: a "Dusty" prediction should light up the dust on
the panel, not the roof tiles around it (see the shortcut risks in docs/data_card.md).
"""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import denormalize


def default_target_layer(model: nn.Module, name: str) -> nn.Module:
    """The last convolutional block of each architecture: the deepest layer that
    still has a spatial map, so the most "semantic" one we can still localise."""
    if name == "resnet18":
        return model.layer4
    if name in ("efficientnet_b0", "small_cnn"):
        return model.features[-1]
    raise ValueError(f"No Grad-CAM target layer known for model '{name}'")


def grad_cam(
    model: nn.Module, image: torch.Tensor, layer: nn.Module, class_idx: int | None = None
) -> tuple[np.ndarray, int, np.ndarray]:
    """Grad-CAM heatmap for one normalised image tensor of shape (3, H, W).

    Returns (heatmap, class_idx, probabilities):
      heatmap       : H x W array in [0, 1]; 1 = most important for the class
      class_idx     : the class explained (the predicted one if not given)
      probabilities : softmax over all classes, to show how confident the model was
    """
    model.eval()  # dropout off, BatchNorm uses its running averages
    device = next(model.parameters()).device
    saved = {}

    def keep_activation_and_gradient(module, inputs, output):
        saved["activation"] = output
        # A hook on the tensor (not the module) receives its gradient in backward().
        output.register_hook(lambda grad: saved.__setitem__("gradient", grad))

    handle = layer.register_forward_hook(keep_activation_and_gradient)
    try:
        # requires_grad on the input makes gradients flow even when every weight is
        # frozen (freeze_backbone=True), where nothing else would need a gradient.
        x = image.unsqueeze(0).to(device).requires_grad_(True)
        logits = model(x)
        probs = logits.softmax(dim=1)[0].detach().cpu().numpy()
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1))
        model.zero_grad(set_to_none=True)
        logits[0, class_idx].backward()
    finally:
        handle.remove()  # never leave hooks behind: they would run on every later forward pass

    activation = saved["activation"][0]  # (channels, h, w)
    gradient = saved["gradient"][0]  # (channels, h, w)
    weights = gradient.mean(dim=(1, 2))  # one importance weight per feature map
    # Weighted sum of the maps. ReLU keeps only evidence FOR the class.
    cam = F.relu((weights[:, None, None] * activation).sum(dim=0))
    # Upsample the coarse map (e.g. 7 x 7) to the image size so it can be overlaid.
    cam = F.interpolate(cam[None, None], size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.detach().cpu().numpy(), class_idx, probs


def overlay(image: torch.Tensor, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend the heatmap over the (de-normalised) photo. Returns an H x W x 3 RGB array
    in [0, 1], ready for plt.imshow.

    The 'inferno' colour scale runs dark (ignored) to bright yellow (most important).
    It is perceptually uniform, so equal steps in importance look like equal steps in
    colour, unlike the rainbow 'jet' scale often used for Grad-CAM.
    """
    photo = denormalize(image.detach().cpu()).permute(1, 2, 0).numpy()
    colours = matplotlib.colormaps["inferno"](heatmap)[..., :3]
    return np.clip((1 - alpha) * photo + alpha * colours, 0, 1)
