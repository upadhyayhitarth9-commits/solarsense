## What

<!-- One or two sentences. Link the ticket: Closes #<issue> (SS-xx) -->

## Why

<!-- The problem this solves or the question it answers. -->

## How it was tested

- [ ] `make check` passes locally
- [ ] New/changed logic has tests
- [ ] Ran on Colab (if it touches training or data): run_id(s) …

## Results (experiments and model changes)

<!-- Table from runs.csv: run_id, git commit, val macro-F1, rare-class recall, mean ± std over seeds. -->

## Checklist

- [ ] No data, checkpoints, secrets or large notebook outputs committed
- [ ] Test set untouched; synthetic data only in training; split files unchanged
- [ ] Settings live in a config, not hard-coded
- [ ] Docs / data card / ADR updated if behaviour or a decision changed
- [ ] I can explain every line of this change
