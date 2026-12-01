# 0004: Track runs in a CSV registry with git commit; defer W&B

**Status:** Accepted (revisit at the start of Week 2)

## Context

Week 2 alone involves roughly 3 conditions × 5 seeds × 1–2 architectures, plus GAN runs. Results
must be traceable to the exact code and settings, survive Colab disconnects, and be easy to turn
into report tables.

## Decision

Every `run_experiment()` call:

* gets a unique `run_id` (`<run_name>-<timestamp>`) and its own folder on Google Drive;
* saves `config.json`, `run_info.json` (git commit, library versions, GPU), `history.csv`,
  `best.pt`, `metrics.json`;
* appends one row to `outputs/runs.csv`; `evaluate_on_test()` adds test columns to that row.

Weights & Biases (free for students) gives live dashboards, but adds an account, an API key and a
network dependency. We defer it until the CSV registry proves insufficient.

## Consequences

* Zero extra dependencies; results are plain files on Drive.
* No live charts during training; the notebook plots history after each run.
* Report tables are built from `runs.csv` (ticket SS-07).
