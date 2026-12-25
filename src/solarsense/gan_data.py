"""Rare-class training images for the GAN (SS-10).

Part 2 asks whether generated images of the rare classes help the classifier. A
generator may only learn from **training** images (CLAUDE.md rule 3): if it saw a
validation or test photo, generated copies of it could end up in training and leak
the answer. Everything here therefore starts from splits/train.csv and checks it.

Pipeline:
  1. rare_training_images(): the rare-class rows of the training split
  2. export_rare_images(): square PNGs in data/gan/... (git-ignored) plus a manifest
     that records the original photo of every file
  3. make_gan_loader(): batches scaled to [-1, 1], the range of a generator's tanh output
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd
from PIL import Image

from .dataset_index import load_rgb, load_split

logger = logging.getLogger(__name__)

RARE_CLASSES = ("Physical-damage", "Electrical-damage")
MANIFEST = "manifest.csv"


def rare_training_images(
    splits_dir: str | Path, classes: Sequence[str] = RARE_CLASSES, one_per_group: bool = False
) -> pd.DataFrame:
    """Rows of the training split for the given classes.

    one_per_group=True keeps one image per near-duplicate group, so a photo that is
    in the data several times (cropped or resized copies) does not count extra in
    what the GAN learns.
    """
    train = load_split(splits_dir, "train")
    table = train[train["label"].isin(classes)]
    if one_per_group:
        table = table.drop_duplicates("dup_group")
    return table.reset_index(drop=True)


def check_training_only(relpaths: Iterable[str], splits_dir: str | Path) -> None:
    """Raise if any image is in the validation or test split (rule 3)."""
    held_out = set(load_split(splits_dir, "val")["relpath"]) | set(load_split(splits_dir, "test")["relpath"])
    leaked = sorted(set(relpaths) & held_out)
    if leaked:
        raise ValueError(f"{len(leaked)} validation/test image(s) must not reach the GAN, e.g. {leaked[:3]}")


def to_square(img: Image.Image, size: int) -> Image.Image:
    """Resize the shorter side to `size`, then cut the centre square.

    GANs need square images of one size. A centre crop keeps the aspect ratio
    (squashing would distort cracks and cell shapes) at the cost of the edges of
    wide photos; the panel and its defect are usually in the middle.
    """
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.Resampling.LANCZOS)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def export_rare_images(
    table: pd.DataFrame,
    class_root: str | Path,
    out_dir: str | Path,
    splits_dir: str | Path,
    size: int = 128,
) -> pd.DataFrame:
    """Write each image as a size x size PNG to out_dir/<class>/ and a manifest.csv.

    The manifest links every exported file to its original photo, so any generated
    image can later be traced back to the training photos it was learned from.
    """
    check_training_only(table["relpath"], splits_dir)
    out_dir = Path(out_dir)
    rows = []
    for label, group in table.groupby("label", sort=True):
        (out_dir / label).mkdir(parents=True, exist_ok=True)
        for k, (_, r) in enumerate(group.iterrows()):
            file = Path(label) / f"{k:03d}.png"
            to_square(load_rgb(Path(class_root) / r["relpath"]), size).save(out_dir / file)
            rows.append(
                {
                    "file": file.as_posix(),
                    "label": label,
                    "source_relpath": r["relpath"],
                    "dup_group": r["dup_group"],
                }
            )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / MANIFEST, index=False)
    logger.info(
        "Exported %d images (%s) at %dx%d to %s",
        len(manifest),
        manifest["label"].value_counts().to_dict(),
        size,
        size,
        out_dir,
    )
    return manifest


def gan_transforms(image_size: int = 64, flip: bool = True):
    """Image -> tensor in [-1, 1].

    [-1, 1] matches the tanh output of a DCGAN generator, so real and generated
    images live on the same scale for the discriminator. A horizontal flip is the
    only augmentation: a mirrored panel shows the same defect, and with ~50 images
    per class every extra variant helps.
    """
    import torchvision.transforms as T

    steps = [T.Resize(image_size), T.CenterCrop(image_size)]
    if flip:
        steps.append(T.RandomHorizontalFlip())
    return T.Compose([*steps, T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])


def denormalize_gan(x):
    """[-1, 1] -> [0, 1], for showing real or generated images."""
    return ((x + 1) / 2).clamp(0, 1)


class GanImageDataset:
    """The exported images, with labels as indices into `classes` (for a conditional GAN)."""

    def __init__(self, export_dir: str | Path, classes: Sequence[str] = RARE_CLASSES, transform=None):
        self.export_dir = Path(export_dir)
        manifest = pd.read_csv(self.export_dir / MANIFEST)
        self.table = manifest[manifest["label"].isin(classes)].reset_index(drop=True)
        self.classes = list(classes)
        self.transform = transform or gan_transforms()

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, i: int):
        img = Image.open(self.export_dir / self.table.at[i, "file"]).convert("RGB")
        return self.transform(img), self.classes.index(self.table.at[i, "label"])


def make_gan_loader(
    export_dir: str | Path,
    image_size: int = 64,
    batch_size: int = 32,
    classes: Sequence[str] = RARE_CLASSES,
    num_workers: int = 0,
    seed: int = 0,
    drop_last: bool = True,
):
    """Shuffled batches for GAN training.

    drop_last=True: a last, tiny batch gives BatchNorm in the GAN very noisy
    statistics, which can destabilise training.
    """
    import torch
    from torch.utils.data import DataLoader

    dataset = GanImageDataset(export_dir, classes, gan_transforms(image_size))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=num_workers,
        generator=generator,
    )
