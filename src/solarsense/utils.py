"""Small helpers used everywhere: seeding, device, logging, run tracking."""

from __future__ import annotations

import importlib
import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Send log messages from all solarsense modules to stdout.

    Library code uses `logging` instead of `print`, so callers decide how much
    they want to see (INFO in notebooks, WARNING in tests, DEBUG when hunting a bug).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def seed_everything(seed: int = 42) -> None:
    """Seed every random number generator we use.

    This makes runs repeatable (not bit-for-bit on a GPU, but close). For the
    Part 2 comparison we still train each setting with several seeds and
    report mean +/- std, because one run can be lucky or unlucky.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------------------
# Reproducibility metadata
# ---------------------------------------------------------------------------
def git_commit(repo_dir: str | Path | None = None) -> str:
    """Short hash of the current git commit, plus '-dirty' if tracked files
    have uncommitted changes. Returns 'unknown' outside a git repository.

    Stored with every run, so any number in the report can be traced back to
    the exact code that produced it.
    """
    cwd = Path(repo_dir) if repo_dir else Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if changes else "")


def environment_info() -> dict:
    """Library versions and hardware: results can change between versions."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "torchvision", "numpy", "sklearn", "PIL"):
        try:
            info[name] = importlib.import_module(name).__version__
        except ImportError:
            info[name] = None
    try:
        import torch

        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        info["gpu"] = None
    return info


# ---------------------------------------------------------------------------
# Run registry: one row per training run, in one CSV
# ---------------------------------------------------------------------------
def append_to_registry(path: str | Path, row: dict) -> None:
    """Append one run to the registry CSV (created on first use).

    New columns are added automatically, so later experiments can log extra
    fields without breaking older rows.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    table = pd.concat([pd.read_csv(path), new], ignore_index=True) if path.exists() else new
    table.to_csv(path, index=False)


def update_registry(path: str | Path, run_id: str, values: dict) -> None:
    """Fill in extra columns (e.g. test metrics) for an existing run."""
    path = Path(path)
    table = pd.read_csv(path)
    match = table["run_id"] == run_id
    if not match.any():
        raise KeyError(f"run_id {run_id!r} not found in {path}")
    for key, value in values.items():
        if key not in table.columns:
            table[key] = pd.Series([None] * len(table), dtype="object")
        table[key] = table[key].astype("object")
        table.loc[match, key] = value
    table.to_csv(path, index=False)
