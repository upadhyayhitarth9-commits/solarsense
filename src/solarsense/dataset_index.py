"""Find, audit, de-duplicate and split the solar panel image dataset.

This module has no PyTorch dependency on purpose. It only deals with files:
it finds the images, reads basic properties, detects duplicates, and writes
the train/val/test split as CSV files.

Every later experiment (Part 1 classifiers, Part 2 GAN augmentation) reads
those CSV files, so all of them see exactly the same images in the same split.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
# A fixed class order. A class's integer label is its position in this list,
# so every model, confusion matrix and report uses the same order.
CLASSES = [
    "Clean",
    "Dusty",
    "Bird-drop",
    "Snow-covered",
    "Electrical-damage",
    "Physical-damage",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def _normalise(name: str) -> str:
    return name.strip().lower().replace("_", "-").replace(" ", "-")


_CANONICAL = {_normalise(c): c for c in CLASSES}


def canonical_class(folder_name: str) -> str | None:
    """Map a folder name like 'Physical-Damage' to our spelling 'Physical-damage'.

    Returns None for folders that are not one of the six classes.
    """
    return _CANONICAL.get(_normalise(folder_name))


# ---------------------------------------------------------------------------
# Finding the images
# ---------------------------------------------------------------------------
def find_class_root(download_dir: str | Path) -> Path:
    """Return the folder that directly contains the six class folders.

    Kaggle downloads often wrap the class folders in one or more extra folders.
    Instead of hard-coding that layout, we search every folder and pick the
    shallowest one whose sub-folders match the most class names.
    """
    download_dir = Path(download_dir)
    candidates = [download_dir] + [p for p in download_dir.rglob("*") if p.is_dir()]
    candidates.sort(key=lambda p: (len(p.parts), str(p)))  # shallowest first

    scored = []
    for d in candidates:
        hits = sum(1 for c in d.iterdir() if c.is_dir() and canonical_class(c.name))
        scored.append((hits, d))
    best_hits = max(h for h, _ in scored)
    full_matches = [d for h, d in scored if h == len(CLASSES)]

    if best_hits < len(CLASSES):
        found = [str(d) for h, d in scored if h > 0]
        raise FileNotFoundError(
            f"No folder under {download_dir} contains all {len(CLASSES)} class folders. "
            f"Folders with some class sub-folders: {found}"
        )
    if len(full_matches) > 1:
        logger.warning(
            "%d folders contain all class folders (the download may include a duplicate copy). "
            "Using the shallowest: %s. Others: %s",
            len(full_matches),
            full_matches[0],
            [str(d) for d in full_matches[1:]],
        )
    return full_matches[0]


def build_index(class_root: str | Path) -> pd.DataFrame:
    """List every image file under the class folders.

    Returns one row per image with:
      relpath : path relative to class_root (portable across machines/sessions)
      label   : canonical class name
    """
    class_root = Path(class_root)
    rows, ignored = [], []
    for folder in sorted(p for p in class_root.iterdir() if p.is_dir()):
        label = canonical_class(folder.name)
        if label is None:
            ignored.append(folder.name)
            continue
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({"relpath": f.relative_to(class_root).as_posix(), "label": label})
    if ignored:
        logger.info("Ignored non-class folders: %s", ignored)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Loading an image safely
# ---------------------------------------------------------------------------
def load_rgb(path: str | Path) -> Image.Image:
    """Open any image as a 3-channel RGB PIL image.

    * exif_transpose: phone photos store rotation in EXIF metadata; without
      this, your own Boston photos could load sideways.
    * Transparent PNGs are pasted onto white. A plain .convert("RGB") would
      turn transparent areas black, which a model could learn as a shortcut.
    """
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
        if has_alpha:
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return img.convert("RGB")


# ---------------------------------------------------------------------------
# Auditing: sizes, formats, unreadable files, hashes
# ---------------------------------------------------------------------------
def dhash_bits(img: Image.Image, hash_size: int = 8) -> tuple[str, str]:
    """Difference hash ("dHash") of an image and of its mirror image.

    1. Convert to grayscale and shrink to (hash_size+1) x hash_size pixels.
       This throws away detail, colour and resolution, so resized or
       re-compressed copies of the same photo end up almost identical.
    2. For each row, compare each pixel to its right-hand neighbour:
       bit = 1 if the left pixel is brighter.
    The result is a 64-bit fingerprint. Two photos whose fingerprints differ
    in only a few bits are very likely the same picture.

    We also hash the mirrored image, because scraped datasets sometimes
    contain horizontally flipped copies.
    """
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, :-1] > px[:, 1:]).flatten()
    mirrored = px[:, ::-1]
    bits_flip = (mirrored[:, :-1] > mirrored[:, 1:]).flatten()
    return _bits_to_str(bits), _bits_to_str(bits_flip)


def _bits_to_str(bits: np.ndarray) -> str:
    return "".join("1" if b else "0" for b in bits)


def audit_images(index: pd.DataFrame, class_root: str | Path) -> pd.DataFrame:
    """Open every image once and record its properties.

    Adds columns: readable, error, width, height, mode, format, file_kb,
    md5 (exact-duplicate fingerprint), dhash, dhash_flip.
    """
    class_root = Path(class_root)
    records = []
    for relpath in index["relpath"]:
        path = class_root / relpath
        rec = {
            "readable": False,
            "error": "",
            "width": np.nan,
            "height": np.nan,
            "mode": "",
            "format": "",
            "file_kb": path.stat().st_size / 1024,
            "md5": "",
            "dhash": "",
            "dhash_flip": "",
        }
        try:
            rec["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
            with Image.open(path) as raw:
                rec["mode"], rec["format"] = raw.mode, raw.format or ""
            img = load_rgb(path)  # fully decodes the file, so truncated files fail here
            rec["width"], rec["height"] = img.size
            rec["dhash"], rec["dhash_flip"] = dhash_bits(img)
            rec["readable"] = True
        except Exception as e:  # corrupt, truncated or unsupported file
            rec["error"] = f"{type(e).__name__}: {e}"
        records.append(rec)
    return pd.concat([index.reset_index(drop=True), pd.DataFrame(records)], axis=1)


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------
def _bits_matrix(series: pd.Series) -> np.ndarray:
    return np.array([[c == "1" for c in s] for s in series], dtype=np.float32)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between rows of two 0/1 matrices.

    For 0/1 vectors x and y: (#bits that differ) = sum(x) + sum(y) - 2 * (x . y).
    Writing it this way turns a double loop into one matrix multiplication.
    """
    return a.sum(1)[:, None] + b.sum(1)[None, :] - 2 * (a @ b.T)


def find_duplicates(audited: pd.DataFrame, max_distance: int = 5) -> pd.DataFrame:
    """Group exact and near-duplicate images.

    Adds columns:
      exact_dup_of : relpath of the first identical file (byte-for-byte), else ""
      dup_group    : integer id; images in the same group are (near-)duplicates
                     and must all go into the same split
      low_detail   : hash has almost no information (e.g. a nearly blank image);
                     such images are only matched exactly, never by dHash,
                     because blank-ish images would all look "similar".

    max_distance: how many of the 64 hash bits may differ for two images to
    count as near-duplicates. Smaller = stricter. Check the result visually.
    """
    df = audited.reset_index(drop=True).copy()
    df["exact_dup_of"] = ""
    df["low_detail"] = False
    ok = df.index[df["readable"]].to_numpy()

    # Exact duplicates: identical file bytes give identical md5.
    first_seen = {}
    for i in ok:
        h = df.at[i, "md5"]
        if h in first_seen:
            df.at[i, "exact_dup_of"] = df.at[first_seen[h], "relpath"]
        else:
            first_seen[h] = i

    # Near duplicates via dHash distance (also comparing against mirrored copies).
    bits = _bits_matrix(df.loc[ok, "dhash"])
    bits_flip = _bits_matrix(df.loc[ok, "dhash_flip"])
    ones = bits.sum(1)
    low = (ones <= 4) | (ones >= bits.shape[1] - 4)
    df.loc[ok[low], "low_detail"] = True

    d = hamming_matrix(bits, bits)
    d_flip = hamming_matrix(bits, bits_flip)
    dist = np.minimum(d, np.minimum(d_flip, d_flip.T))
    close = dist <= max_distance
    close[low, :] = False
    close[:, low] = False

    # Exact duplicates are always linked, even if they are low-detail.
    md5 = df.loc[ok, "md5"].to_numpy()
    close |= md5[:, None] == md5[None, :]
    np.fill_diagonal(close, True)

    # Connected components: if A~B and B~C, then A, B and C form one group.
    rows, cols = np.nonzero(close)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ok), len(ok)))
    _, labels = connected_components(graph, directed=False)

    df["dup_group"] = -1
    df.loc[ok, "dup_group"] = labels
    # Unreadable files get their own unique group ids (they are excluded later anyway).
    bad = df.index[~df["readable"]]
    df.loc[bad, "dup_group"] = np.arange(len(bad)) + labels.max() + 1
    return df


def duplicate_report(df: pd.DataFrame) -> dict:
    """Summary numbers about duplicates, for printing in the notebook."""
    readable = df[df["readable"]]
    sizes = readable.groupby("dup_group").size()
    labels_per_group = readable.groupby("dup_group")["label"].nunique()
    return {
        "images_readable": len(readable),
        "exact_duplicates": int((readable["exact_dup_of"] != "").sum()),
        "groups_with_2plus_images": int((sizes > 1).sum()),
        "images_in_those_groups": int(sizes[sizes > 1].sum()),
        "largest_group_size": int(sizes.max()),
        "groups_with_conflicting_labels": int((labels_per_group > 1).sum()),
        "low_detail_images": int(readable["low_detail"].sum()),
    }


def clean_index(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decide which images to keep. Returns (kept, excluded-with-reason).

    Excluded:
      * unreadable files
      * all members of a duplicate group whose members carry different labels
        (the same photo labelled as two classes is a labelling error, and we
        cannot know which label is right without looking)
      * extra byte-identical copies (we keep the first copy)

    Near-duplicates with the SAME label are kept, but they share a dup_group so
    the split puts them together.
    """
    df = df.copy()
    df["reason"] = ""
    df.loc[~df["readable"], "reason"] = "unreadable: " + df.loc[~df["readable"], "error"]

    readable = df["readable"]
    n_labels = df[readable].groupby("dup_group")["label"].nunique()
    conflict_groups = n_labels[n_labels > 1].index
    conflict = readable & df["dup_group"].isin(conflict_groups)
    df.loc[conflict, "reason"] = "label conflict within duplicate group"

    exact_copy = readable & ~conflict & (df["exact_dup_of"] != "")
    df.loc[exact_copy, "reason"] = "exact duplicate of " + df.loc[exact_copy, "exact_dup_of"]

    keep = df["reason"] == ""
    return df[keep].drop(columns="reason").reset_index(drop=True), df[~keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def make_splits(
    df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, seed: int = 42
) -> pd.DataFrame:
    """Stratified, group-aware train/val/test split.

    * Stratified: each split keeps roughly the same class proportions. With
      imbalanced classes, a purely random split could leave a rare class with
      almost no test images.
    * Group-aware: we split duplicate *groups*, not images, so near-identical
      photos never end up on both sides of the train/test boundary. Otherwise
      the test set would partly measure memorisation and look better than it is.

    The fractions apply to groups; since most groups have one image, the image
    fractions come out very close.
    """
    groups = df.groupby("dup_group").agg(label=("label", "first")).reset_index()
    rest, test = train_test_split(groups, test_size=test_frac, stratify=groups["label"], random_state=seed)
    val_share_of_rest = val_frac / (1 - test_frac)
    train, val = train_test_split(
        rest, test_size=val_share_of_rest, stratify=rest["label"], random_state=seed
    )
    split_of_group = {
        **{g: "train" for g in train["dup_group"]},
        **{g: "val" for g in val["dup_group"]},
        **{g: "test" for g in test["dup_group"]},
    }
    out = df.copy()
    out["split"] = out["dup_group"].map(split_of_group)
    return out


def check_no_group_leakage(df: pd.DataFrame) -> None:
    """Fail loudly if any duplicate group appears in more than one split."""
    splits_per_group = df.groupby("dup_group")["split"].nunique()
    leaking = splits_per_group[splits_per_group > 1]
    assert leaking.empty, f"{len(leaking)} duplicate groups appear in several splits"


def closest_cross_split_pairs(
    df: pd.DataFrame, a: str = "train", b: str = "test", k: int = 8
) -> pd.DataFrame:
    """The k most similar image pairs between two splits (by dHash distance).

    Use this to eyeball the boundary. If the closest train/test pairs are
    clearly the same photo, raise max_distance in find_duplicates and rebuild
    the split. If they are clearly different photos, the split is clean.
    """
    A, B = df[df["split"] == a], df[df["split"] == b]
    d = hamming_matrix(_bits_matrix(A["dhash"]), _bits_matrix(B["dhash"]))
    d_flip = hamming_matrix(_bits_matrix(A["dhash"]), _bits_matrix(B["dhash_flip"]))
    dist = np.minimum(d, d_flip)
    flat = np.argsort(dist, axis=None)[:k]
    ia, ib = np.unravel_index(flat, dist.shape)
    return pd.DataFrame(
        {
            f"{a}_relpath": A["relpath"].to_numpy()[ia],
            f"{a}_label": A["label"].to_numpy()[ia],
            f"{b}_relpath": B["relpath"].to_numpy()[ib],
            f"{b}_label": B["label"].to_numpy()[ib],
            "distance": dist[ia, ib].astype(int),
        }
    )


SPLIT_COLUMNS = ["relpath", "label", "dup_group"]


def save_splits(df: pd.DataFrame, excluded: pd.DataFrame, out_dir: str | Path) -> None:
    """Write train.csv, val.csv, test.csv and excluded.csv."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        part = df[df["split"] == name].sort_values("relpath")
        part[SPLIT_COLUMNS].to_csv(out_dir / f"{name}.csv", index=False)
    excluded[["relpath", "label", "reason"]].to_csv(out_dir / "excluded.csv", index=False)


def load_split(splits_dir: str | Path, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(splits_dir) / f"{name}.csv")


def split_summary(splits_dir: str | Path) -> pd.DataFrame:
    """Images per class and split, as a table (classes in CLASSES order)."""
    parts = {n: load_split(splits_dir, n)["label"].value_counts() for n in ("train", "val", "test")}
    table = pd.DataFrame(parts).reindex(CLASSES).fillna(0).astype(int)
    table["total"] = table.sum(axis=1)
    table.loc["TOTAL"] = table.sum()
    return table
