# 0001: PyTorch as the deep learning framework

**Status:** Proposed. Confirm that the course allows it (it teaches both TensorFlow/Keras and PyTorch).

## Context

The project spans classification, GANs/diffusion and time-series forecasting. Switching
frameworks mid-project would cost days. The course covers both TensorFlow/Keras and PyTorch.

## Decision

Use PyTorch + torchvision for all three parts.

## Reasons

* Part 2: the official StyleGAN2-ADA implementation (NVlabs) and Hugging Face `diffusers` are PyTorch.
* Part 3: the SKIPP'D dataset is distributed through TorchGeo / Hugging Face with a PyTorch loader.
* Grad-CAM (`pytorch-grad-cam`) and pretrained backbones (`torchvision`, `timm`) are mature in PyTorch.
* An explicit training loop (vs. `model.fit`) makes every step visible, which helps explain the code.

## Consequences

* We write and maintain our own training loop (`train.py`), covered by tests.
* Course examples written in Keras need translating when reused.
