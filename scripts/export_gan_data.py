"""Export the rare-class training images for GAN training (SS-10).

    python scripts/export_gan_data.py --data-root /path/to/class/folders
    python scripts/export_gan_data.py --data-root ... --size 128 --out data/gan/rare_train_128

Only training images are exported (CLAUDE.md rule 3); data/ is git-ignored.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solarsense.gan_data import RARE_CLASSES, export_rare_images, rare_training_images  # noqa: E402
from solarsense.utils import setup_logging  # noqa: E402


def main():
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder that contains the class folders")
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--out", default="data/gan/rare_train_128")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--classes", nargs="+", default=list(RARE_CLASSES))
    ap.add_argument("--one-per-group", action="store_true", help="one image per near-duplicate group")
    args = ap.parse_args()
    table = rare_training_images(args.splits_dir, args.classes, args.one_per_group)
    export_rare_images(table, args.data_root, args.out, args.splits_dir, args.size)


if __name__ == "__main__":
    main()
