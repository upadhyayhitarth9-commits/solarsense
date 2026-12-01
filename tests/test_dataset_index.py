"""Tests for finding, auditing, de-duplicating and splitting the images."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from solarsense import dataset_index as di


def group_of(grouped: pd.DataFrame, relpath: str) -> int:
    return int(grouped.loc[grouped["relpath"] == relpath, "dup_group"].iloc[0])


# --- class names and folder discovery --------------------------------------
@pytest.mark.parametrize(
    "folder, expected",
    [
        ("Physical-Damage", "Physical-damage"),
        ("snow_covered", "Snow-covered"),
        (" Bird drop ", "Bird-drop"),
        ("CLEAN", "Clean"),
        ("extras", None),
    ],
)
def test_canonical_class(folder, expected):
    assert di.canonical_class(folder) == expected


def test_find_class_root_skips_wrapper_folders(fake_download, class_root):
    assert class_root.name == "Faulty_solar_panel"
    assert class_root != fake_download


def test_find_class_root_raises_without_class_folders(tmp_path):
    (tmp_path / "Clean").mkdir()
    with pytest.raises(FileNotFoundError):
        di.find_class_root(tmp_path)


def test_build_index_lists_images_only(class_root):
    index = di.build_index(class_root)
    assert set(index["label"]) == set(di.CLASSES)
    assert "Electrical-damage/UPPER.JPG" in set(index["relpath"])  # extension case
    assert not index["relpath"].str.startswith("extras").any()  # non-class folder
    assert not index["relpath"].str.endswith(".txt").any()  # non-image file
    assert index["relpath"].is_unique


# --- loading -----------------------------------------------------------------
def test_load_rgb_puts_transparency_on_white(class_root):
    img = di.load_rgb(class_root / "Snow-Covered/transparent.png")
    assert img.mode == "RGB"
    assert img.getpixel((5, 5)) == (255, 255, 255)


def test_load_rgb_applies_exif_rotation(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # EXIF orientation: "rotate 90 degrees to display"
    Image.new("RGB", (40, 20)).save(tmp_path / "phone.jpg", exif=exif)
    assert di.load_rgb(tmp_path / "phone.jpg").size == (20, 40)


# --- hashing -------------------------------------------------------------------
def test_hamming_matrix_matches_brute_force():
    rng = np.random.default_rng(0)
    a = (rng.random((5, 64)) > 0.5).astype(np.float32)
    b = (rng.random((7, 64)) > 0.5).astype(np.float32)
    expected = (a[:, None, :] != b[None, :, :]).sum(-1)
    np.testing.assert_array_equal(di.hamming_matrix(a, b), expected)


def test_dhash_has_64_bits():
    bits, bits_flip = di.dhash_bits(Image.new("RGB", (50, 30), (10, 200, 30)))
    assert len(bits) == len(bits_flip) == 64
    assert set(bits) <= {"0", "1"}


# --- audit and duplicates -------------------------------------------------------
def test_audit_flags_corrupt_file(grouped):
    row = grouped.loc[grouped["relpath"] == "Clean/broken.jpg"].iloc[0]
    assert not row["readable"]
    assert row["error"]
    assert grouped.loc[grouped["relpath"] != "Clean/broken.jpg", "readable"].all()


def test_exact_copy_detected(grouped):
    row = grouped.loc[grouped["relpath"] == "Clean/Clean_0_copy.jpg"].iloc[0]
    assert row["exact_dup_of"] == "Clean/Clean_0.jpg"


@pytest.mark.parametrize(
    "original, copy",
    [
        ("Clean/Clean_0.jpg", "Clean/Clean_0_copy.jpg"),
        ("Dusty/Dusty_1.jpg", "Dusty/Dusty_1_small.jpg"),
        ("Physical-Damage/Physical-Damage_2.jpg", "Physical-Damage/Physical-Damage_2_mirror.jpg"),
        ("Bird-drop/Bird-drop_3.jpg", "Dusty/conflict_from_bird.jpg"),
    ],
)
def test_planted_copies_share_a_group(grouped, original, copy):
    assert group_of(grouped, original) == group_of(grouped, copy)


def test_distinct_images_are_not_grouped(grouped):
    readable = grouped[grouped["readable"]]
    sizes = readable.groupby("dup_group").size()
    assert sizes.max() == 2  # only the planted pairs
    assert (sizes == 2).sum() == 4


def test_blank_images_are_low_detail_and_not_grouped(grouped):
    whites = grouped[grouped["relpath"].str.contains("white_")]
    assert whites["low_detail"].all()
    assert whites["dup_group"].nunique() == len(whites)


def test_duplicate_report(grouped):
    report = di.duplicate_report(grouped)
    assert report["exact_duplicates"] == 2  # Clean_0 copy and the cross-class copy
    assert report["groups_with_conflicting_labels"] == 1


def test_clean_index_exclusions(grouped):
    kept, excluded = di.clean_index(grouped)
    reasons = dict(zip(excluded["relpath"], excluded["reason"], strict=True))
    assert reasons["Clean/broken.jpg"].startswith("unreadable")
    assert reasons["Clean/Clean_0_copy.jpg"].startswith("exact duplicate")
    assert reasons["Bird-drop/Bird-drop_3.jpg"].startswith("label conflict")
    assert reasons["Dusty/conflict_from_bird.jpg"].startswith("label conflict")
    assert len(excluded) == 4
    assert len(kept) + len(excluded) == len(grouped)
    # near-duplicates with the same label are kept (they are split together instead)
    assert {"Dusty/Dusty_1.jpg", "Dusty/Dusty_1_small.jpg"} <= set(kept["relpath"])


# --- splitting ---------------------------------------------------------------------
def test_split_is_stratified_group_aware_and_complete(grouped):
    kept, _ = di.clean_index(grouped)
    split = di.make_splits(kept, val_frac=0.15, test_frac=0.15, seed=42)
    di.check_no_group_leakage(split)
    assert set(split["split"]) == {"train", "val", "test"}
    assert split["split"].notna().all()
    for label in di.CLASSES:
        for part in ("train", "val", "test"):
            assert ((split["label"] == label) & (split["split"] == part)).any(), (label, part)
    shares = split["split"].value_counts(normalize=True)
    assert 0.6 < shares["train"] < 0.8


def test_split_is_deterministic(grouped):
    kept, _ = di.clean_index(grouped)
    a = di.make_splits(kept, seed=7)["split"]
    b = di.make_splits(kept, seed=7)["split"]
    assert a.equals(b)


def test_leakage_check_catches_split_group():
    df = pd.DataFrame({"dup_group": [0, 0, 1], "split": ["train", "test", "val"]})
    with pytest.raises(AssertionError):
        di.check_no_group_leakage(df)


def test_saved_splits_round_trip(splits_dir, grouped):
    files = {p.name for p in splits_dir.glob("*.csv")}
    assert files == {"train.csv", "val.csv", "test.csv", "excluded.csv"}
    parts = [di.load_split(splits_dir, s) for s in ("train", "val", "test")]
    all_rows = pd.concat(parts)
    assert list(parts[0].columns) == di.SPLIT_COLUMNS
    assert all_rows["relpath"].is_unique
    summary = di.split_summary(splits_dir)
    assert summary.loc["TOTAL", "total"] == len(all_rows)
    assert list(summary.index[:-1]) == di.CLASSES


def test_closest_cross_split_pairs(splits_dir, grouped):
    split = pd.concat([di.load_split(splits_dir, s).assign(split=s) for s in ("train", "val", "test")])
    split = split.merge(grouped[["relpath", "dhash", "dhash_flip"]], on="relpath")
    pairs = di.closest_cross_split_pairs(split, "train", "test", k=3)
    assert len(pairs) == 3
    assert pairs["distance"].is_monotonic_increasing
    assert (pairs["distance"] > 5).all()  # no near-duplicates across the boundary
