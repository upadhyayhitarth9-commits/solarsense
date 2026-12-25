"""Train the conditional DCGAN from a YAML config (SS-11).

    python scripts/train_gan.py --config configs/dcgan_rare.yaml
    python scripts/train_gan.py --config configs/dcgan_rare.yaml --set diffaugment=false run_name=dcgan_noaug

Needs the exported rare-class images first: scripts/export_gan_data.py (SS-10).
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solarsense.gan import GanConfig, train_gan  # noqa: E402
from solarsense.utils import setup_logging  # noqa: E402


def main():
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. epochs=500 seed=1")
    args = ap.parse_args()
    values = yaml.safe_load(Path(args.config).read_text()) or {}
    for item in args.set:
        key, raw = item.split("=", 1)
        values[key] = yaml.safe_load(raw)
    if "classes" in values:
        values["classes"] = tuple(values["classes"])
    train_gan(GanConfig(**values))


if __name__ == "__main__":
    main()
