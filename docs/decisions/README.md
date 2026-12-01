# Architecture decision records (ADRs)

An ADR is a short note recording a significant decision: the context, what we chose, and the
consequences. When someone (Prof. Jin, a reviewer, you in four weeks) asks "why did you do it this
way?", the answer is here. They also feed directly into the report's methodology section.

**Format:** `NNNN-short-title.md` with *Status* (Proposed / Accepted / Superseded by NNNN),
*Context*, *Decision*, *Consequences*. Keep each under a page. Never edit an accepted ADR's
decision; write a new one that supersedes it.

| # | Decision | Status |
|---|---|---|
| [0001](0001-pytorch.md) | PyTorch as the deep learning framework | Proposed: confirm |
| [0002](0002-frozen-group-aware-split.md) | Frozen, stratified, duplicate-aware data split | Accepted |
| [0003](0003-model-selection-metric.md) | Select models by validation macro-F1; report per-class recall | Accepted |
| [0004](0004-run-tracking.md) | Track runs in a CSV registry with git commit; defer W&B | Accepted |
