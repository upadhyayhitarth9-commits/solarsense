"""Evaluate finished runs on the test set, once each (ADR 0003).

Only for final models, after every choice has been made on validation:

    python scripts/evaluate_test.py --data-root /path/to/class/folders outputs/ss08/*/

Writes test_metrics.json into each run folder and the test columns into the
runs.csv next to it. A run that already has test_metrics.json is refused.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from solarsense.train import evaluate_saved_run_on_test  # noqa: E402
from solarsense.utils import setup_logging  # noqa: E402


def main():
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder that contains the class folders")
    ap.add_argument("run_dirs", nargs="+", help="run folders (each with config.json and best.pt)")
    args = ap.parse_args()
    for run_dir in args.run_dirs:
        evaluate_saved_run_on_test(run_dir, args.data_root)


if __name__ == "__main__":
    main()
