"""Tests for the rare-class GAN data pipeline (SS-10)."""

from __future__ import annotations

import pandas as pd
import pytest
from PIL import Image

from solarsense import dataset_index as di
from solarsense.gan_data import (
    MANIFEST,
    RARE_CLASSES,
    check_training_only,
    export_rare_images,
    rare_training_images,
    to_square,
)

SIZE = 32


def test_only_rare_classes_from_the_training_split(splits_dir):
    table = rare_training_images(splits_dir)
    train = set(di.load_split(splits_dir, "train")["relpath"])
    assert len(table) > 0
    assert set(table["label"]) <= set(RARE_CLASSES)
    assert set(table["relpath"]) <= train


def test_one_per_group_keeps_one_image_per_duplicate_group(splits_dir):
    table = rare_training_images(splits_dir, one_per_group=True)
    assert table["dup_group"].is_unique
    assert len(table) <= len(rare_training_images(splits_dir))


def test_validation_and_test_images_are_refused(splits_dir):
    val_image = di.load_split(splits_dir, "val")["relpath"].iloc[0]
    with pytest.raises(ValueError, match="must not reach the GAN"):
        check_training_only([val_image], splits_dir)


def test_to_square_keeps_the_centre():
    img = Image.new("RGB", (300, 100), "black")
    img.paste((255, 0, 0), (125, 25, 175, 75))  # a red square in the middle
    out = to_square(img, SIZE)
    assert out.size == (SIZE, SIZE)
    assert out.getpixel((SIZE // 2, SIZE // 2)) == pytest.approx((255, 0, 0), abs=10)


def test_export_writes_square_pngs_and_a_traceable_manifest(splits_dir, class_root, tmp_path):
    table = rare_training_images(splits_dir)
    manifest = export_rare_images(table, class_root, tmp_path, splits_dir, size=SIZE)
    assert len(manifest) == len(table)
    assert set(manifest["source_relpath"]) == set(table["relpath"])
    assert pd.read_csv(tmp_path / MANIFEST).equals(manifest)
    for file in manifest["file"]:
        assert Image.open(tmp_path / file).size == (SIZE, SIZE)


def test_export_refuses_a_table_with_a_test_image(splits_dir, class_root, tmp_path):
    table = pd.concat([rare_training_images(splits_dir), di.load_split(splits_dir, "test").head(1)])
    with pytest.raises(ValueError, match="must not reach the GAN"):
        export_rare_images(table, class_root, tmp_path, splits_dir, size=SIZE)
    assert not (tmp_path / MANIFEST).exists()


# --- PyTorch side ---------------------------------------------------------------
def test_gan_loader_gives_batches_in_minus_one_to_one(splits_dir, class_root, tmp_path):
    torch = pytest.importorskip("torch")
    from solarsense.gan_data import denormalize_gan, make_gan_loader

    export_rare_images(rare_training_images(splits_dir), class_root, tmp_path, splits_dir, size=SIZE)
    loader = make_gan_loader(tmp_path, image_size=16, batch_size=4)
    images, labels = next(iter(loader))
    assert images.shape == (4, 3, 16, 16)
    assert images.min() >= -1 and images.max() <= 1
    assert set(labels.tolist()) <= {0, 1}
    assert torch.all((denormalize_gan(images) >= 0) & (denormalize_gan(images) <= 1))


def test_gan_loader_can_select_one_class(splits_dir, class_root, tmp_path):
    pytest.importorskip("torch")
    from solarsense.gan_data import make_gan_loader

    export_rare_images(rare_training_images(splits_dir), class_root, tmp_path, splits_dir, size=SIZE)
    loader = make_gan_loader(tmp_path, image_size=16, batch_size=2, classes=["Physical-damage"])
    assert set(loader.dataset.table["label"]) == {"Physical-damage"}
    _, labels = next(iter(loader))
    assert set(labels.tolist()) == {0}
