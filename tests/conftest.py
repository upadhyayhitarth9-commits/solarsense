"""Shared test fixtures.

The tests never touch the real Kaggle data. Instead they build a small
synthetic dataset with the same folder quirks as the real download (wrapper
folders, inconsistent capitalisation) plus planted problems that the pipeline
must catch: a corrupt file, exact/resized/mirrored copies, a photo filed under
two classes, a transparent PNG and nearly blank images.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

from solarsense import dataset_index as di

FOLDER_SIZES = {
    "Bird-drop": 24,
    "Clean": 22,
    "Dusty": 22,
    "Electrical-damage": 14,
    "Physical-Damage": 12,
    "Snow-Covered": 16,
}


def _smooth_image(rng: np.random.Generator, w: int, h: int) -> Image.Image:
    """A random but smooth image: distinct images get very different dHashes."""
    low = (rng.random((6, 6, 3)) * 255).astype(np.uint8)
    return Image.fromarray(low).resize((w, h), Image.Resampling.BICUBIC)


def make_fake_dataset(root: Path, seed: int = 0) -> Path:
    """Create the fake download under root. Returns the class-folder root."""
    rng = np.random.default_rng(seed)
    base = root / "versions" / "1" / "Faulty_solar_panel"
    for folder, n in FOLDER_SIZES.items():
        (base / folder).mkdir(parents=True)
        for i in range(n):
            w, h = int(rng.integers(80, 260)), int(rng.integers(80, 220))
            _smooth_image(rng, w, h).save(base / folder / f"{folder}_{i}.jpg", quality=90)

    # exact duplicate within a class
    shutil.copy(base / "Clean/Clean_0.jpg", base / "Clean/Clean_0_copy.jpg")
    # resized, re-compressed near-duplicate
    Image.open(base / "Dusty/Dusty_1.jpg").resize((90, 70)).save(base / "Dusty/Dusty_1_small.jpg", quality=70)
    # mirrored near-duplicate in a rare class
    ImageOps.mirror(Image.open(base / "Physical-Damage/Physical-Damage_2.jpg")).save(
        base / "Physical-Damage/Physical-Damage_2_mirror.jpg"
    )
    # the same photo under two classes
    shutil.copy(base / "Bird-drop/Bird-drop_3.jpg", base / "Dusty/conflict_from_bird.jpg")
    # truncated file
    data = (base / "Clean/Clean_5.jpg").read_bytes()
    (base / "Clean/broken.jpg").write_bytes(data[: len(data) // 3])
    # transparent PNG: top 20 rows fully transparent
    rgba = np.array(_smooth_image(rng, 120, 120).convert("RGBA"))
    rgba[:20, :, 3] = 0
    Image.fromarray(rgba).save(base / "Snow-Covered/transparent.png")
    # nearly blank images: must not be grouped as duplicates of each other
    for i in range(4):
        arr = np.full((90, 120, 3), 250, np.uint8) + rng.integers(0, 3, (90, 120, 3), dtype=np.uint8)
        Image.fromarray(arr).save(base / f"Snow-Covered/white_{i}.jpg", quality=95)
    # upper-case extension, junk folder, non-image file
    _smooth_image(rng, 150, 100).save(base / "Electrical-damage/UPPER.JPG")
    (base / "extras").mkdir()
    _smooth_image(rng, 60, 60).save(base / "extras/x.jpg")
    (base / "Clean/notes.txt").write_text("not an image")
    return base


@pytest.fixture(scope="session")
def fake_download(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("kaggle_download")
    make_fake_dataset(root)
    return root


@pytest.fixture(scope="session")
def class_root(fake_download) -> Path:
    return di.find_class_root(fake_download)


@pytest.fixture(scope="session")
def grouped(class_root):
    """Index -> audit -> duplicate groups, computed once for all tests."""
    return di.find_duplicates(di.audit_images(di.build_index(class_root), class_root), max_distance=5)


@pytest.fixture(scope="session")
def splits_dir(grouped, tmp_path_factory) -> Path:
    kept, excluded = di.clean_index(grouped)
    split = di.make_splits(kept, seed=42)
    out = tmp_path_factory.mktemp("splits")
    di.save_splits(split, excluded, out)
    return out


@pytest.fixture(autouse=True)
def _train_on_cpu(monkeypatch):
    """Run every test on the CPU, like CI, even on a Mac with an Apple GPU.

    Keeps results identical across machines. Tests that need another device
    override SOLARSENSE_DEVICE themselves.
    """
    monkeypatch.setenv("SOLARSENSE_DEVICE", "cpu")
