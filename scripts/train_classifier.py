"""Train a classifier from a YAML config.

Usage (from the repo root):
    python scripts/train_classifier.py --config configs/baseline_cnn.yaml --data-root /path/to/class/folders
    python scripts/train_classifier.py --config configs/baseline_cnn.yaml --data-root ... \
        --set augment=true run_name=small_cnn_aug

Handy in Part 2, where you will train the same model under several
conditions and seeds: one command per run, no notebook editing.
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solarsense.train import TrainConfig, run_experiment  # noqa: E402
from solarsense.utils import setup_logging  # noqa: E402


def main():
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True, help="folder that contains the class folders")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. augment=true seed=1")
    args = ap.parse_args()

    values = yaml.safe_load(Path(args.config).read_text()) or {}
    for item in args.set:
        key, raw = item.split("=", 1)
        values[key] = yaml.safe_load(raw)  # "true" -> True, "3e-4" -> 0.0003, etc.
    cfg = TrainConfig(**values)
    run_experiment(cfg, args.data_root)


if __name__ == "__main__":
    main()
