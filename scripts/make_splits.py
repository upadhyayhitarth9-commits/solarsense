"""Build the frozen train/val/test split from the downloaded Kaggle dataset.

Usage (from the repo root):
    python scripts/make_splits.py --download-dir /path/to/kagglehub/download --out splits

Run this ONCE, look at the result in the notebook, then commit splits/*.csv.
Re-running with a different seed or threshold changes the test set, which
would make earlier and later results incomparable.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solarsense import dataset_index as di  # noqa: E402
from solarsense.utils import setup_logging  # noqa: E402


def main():
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-dir", required=True, help="folder returned by kagglehub.dataset_download")
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--max-distance", type=int, default=5, help="dHash bits that may differ for near-duplicates"
    )
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    args = ap.parse_args()

    class_root = di.find_class_root(args.download_dir)
    print("Class folders found in:", class_root)
    index = di.build_index(class_root)
    print(f"{len(index)} image files")
    audited = di.audit_images(index, class_root)
    grouped = di.find_duplicates(audited, max_distance=args.max_distance)
    for k, v in di.duplicate_report(grouped).items():
        print(f"  {k}: {v}")
    kept, excluded = di.clean_index(grouped)
    print(f"Kept {len(kept)}, excluded {len(excluded)}")
    split = di.make_splits(kept, args.val_frac, args.test_frac, args.seed)
    di.check_no_group_leakage(split)
    di.save_splits(split, excluded, args.out)
    print(di.split_summary(args.out))


if __name__ == "__main__":
    main()
