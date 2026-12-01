# 0003: Select models by validation macro-F1; report per-class recall

**Status:** Accepted

## Context

Classes are imbalanced. Accuracy rewards getting the common classes right and can hide a model
that never detects physical damage. The project's purpose (and Part 2's question) is about the
rare defect classes.

## Decision

* **Model selection** (best epoch, hyperparameters, architecture): validation macro-F1.
* **Reporting:** accuracy, macro-F1, per-class precision/recall/F1, confusion matrix.
  The headline Part 2 metric is recall of the two rarest classes.
* **Comparisons** between settings use ≥ 3 seeds (5 for the final Part 2 experiment) and report
  mean ± std.
* The test set is evaluated once per final model, via `evaluate_on_test()`.

## Consequences

* More training runs (seeds), budgeted into the Week 2 plan.
* Reported numbers are honest about variance, which strengthens the conclusions even when the
  effect turns out small or negative.
