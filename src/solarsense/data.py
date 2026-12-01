"""PyTorch side of the data pipeline: transforms, Dataset and DataLoaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .dataset_index import CLASS_TO_IDX, load_rgb, load_split

# ImageNet statistics. A small CNN trained from scratch does not strictly need
# these, but using them now means the exact same pipeline works for the
# pretrained ResNet/EfficientNet models later in Week 1.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int = 224, augment: bool = False) -> T.Compose:
    """Image -> normalised tensor of shape (3, image_size, image_size).

    Evaluation (augment=False): resize straight to a square. This squashes the
    aspect ratio slightly, but keeps the whole panel visible. A center crop
    could cut off a crack or bird dropping near the edge and change the label.

    Training with augment=True ("standard augmentation", condition (b) in
    Part 2): random, label-preserving changes so the model sees a slightly
    different version of each photo every epoch. Each one should be something
    that could plausibly happen in a real photo of the same panel:
      * RandomResizedCrop: zoom/crop a little (keeps >= 70% of the area)
      * RandomHorizontalFlip: a mirrored panel has the same condition
      * RandomRotation(10): camera not perfectly level
      * ColorJitter: lighting differences. Saturation and hue are kept mild on
        purpose: strong colour shifts could make a dusty (brownish) panel look
        clean, which would change the true label.
    """
    to_tensor = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not augment:
        return T.Compose([T.Resize((image_size, image_size)), *to_tensor])
    return T.Compose(
        [
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            *to_tensor,
        ]
    )


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo Normalize so a tensor can be shown with matplotlib (values in [0, 1])."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0, 1)


class SolarPanelDataset(Dataset):
    """Reads (image, label) pairs from a split CSV.

    A Dataset only needs two methods: __len__ (how many samples) and
    __getitem__ (return sample number i). The DataLoader takes care of
    shuffling, batching and loading in parallel worker processes.

    relpath may also be an absolute path. That is how we will add synthetic
    GAN images in Part 2: they live in a different folder, but go into the
    same kind of CSV.
    """

    def __init__(self, table: pd.DataFrame, root: str | Path, transform=None):
        self.table = table.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.targets = [CLASS_TO_IDX[c] for c in self.table["label"]]

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, i: int):
        path = Path(self.table.at[i, "relpath"])
        if not path.is_absolute():
            path = self.root / path
        img = load_rgb(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]


def make_loaders(
    splits_dir: str | Path,
    data_root: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    augment: bool = False,
    num_workers: int = 2,
    seed: int = 42,
) -> dict:
    """Build train/val/test DataLoaders from the split CSVs.

    Only the training set is augmented and shuffled. Validation and test images
    must be processed the same way every time, or the scores would be noisy.
    """
    loaders = {}
    for name in ("train", "val", "test"):
        is_train = name == "train"
        ds = SolarPanelDataset(
            load_split(splits_dir, name),
            data_root,
            build_transforms(image_size, augment=augment and is_train),
        )
        loaders[name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            # A seeded generator makes the shuffling order reproducible.
            generator=torch.Generator().manual_seed(seed) if is_train else None,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
        )
    return loaders
