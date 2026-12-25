#!/usr/bin/env bash
# SS-08: Part 1 model comparison, 4 settings x 3 seeds, into outputs/ss08/.
# Same code version, epochs and patience for every run (from the configs).
#
#   bash scripts/ss08_model_comparison.sh /path/to/class/folders
#
# Test-set evaluation is a separate, later step (scripts/evaluate_test.py), only
# after the comparison on validation is finished (ADR 0003).
set -euo pipefail
DATA_ROOT="$1"
OUT=outputs/ss08
for seed in 1 2 3; do
  python scripts/train_classifier.py --config configs/baseline_cnn.yaml --data-root "$DATA_ROOT" \
    --set seed=$seed output_dir=$OUT run_name=small_cnn_noaug
  python scripts/train_classifier.py --config configs/baseline_cnn.yaml --data-root "$DATA_ROOT" \
    --set seed=$seed output_dir=$OUT run_name=small_cnn_aug augment=true
  python scripts/train_classifier.py --config configs/resnet18_finetune.yaml --data-root "$DATA_ROOT" \
    --set seed=$seed output_dir=$OUT
  python scripts/train_classifier.py --config configs/efficientnet_b0_finetune.yaml --data-root "$DATA_ROOT" \
    --set seed=$seed output_dir=$OUT
done
