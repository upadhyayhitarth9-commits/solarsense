---
name: Experiment
about: A question answered by training runs. Fill in everything above "Results" BEFORE running.
labels: experiment
---

**Ticket:** SS-xx  **Owner:**  **Reviewer:**

## Question and hypothesis

<!-- e.g. "Adding StyleGAN2-ADA images of Physical-damage raises its val recall over standard augmentation." -->

## Setup

- Configs / conditions:
- Seeds: <!-- at least 3 -->
- Code version (git commit):
- Data: frozen split in `splits/` (unchanged)

## Metric and decision rule

- Primary metric: <!-- e.g. val recall of the two rarest classes, mean ± std over seeds -->
- Secondary:
- Decision rule: <!-- e.g. "adopt synthetic data if mean gain > 1 std and macro-F1 does not drop" -->

---

## Results

<!-- run_ids and a table from runs.csv. Figures if helpful. -->

## Conclusion and decision

<!-- What we learned, what we do next. Negative results are results: write them down. -->
