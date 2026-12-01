# 0002: Frozen, stratified, duplicate-aware data split

**Status:** Accepted

## Context

The Kaggle dataset is small and imbalanced, and its images appear to be collected from many sources.
Web-collected datasets typically contain exact and near-duplicate photos (resized, re-compressed,
mirrored). Part 2's research question depends on small differences in rare-class recall, so any
leakage or split-to-split variation would swamp the effect we want to measure.

## Decision

* De-duplicate with MD5 (exact) and 64-bit dHash including mirrored copies (near, Hamming ≤ 5).
  Link near-duplicates into groups.
* Drop unreadable files, extra exact copies, and every image in a group whose members carry
  different labels.
* Split 70/15/15 **by group**, stratified by class, seed 42.
* Save as CSV in `splits/`, commit, and never regenerate. All experiments read these files.

## Consequences

* Test scores are not inflated by memorised duplicates.
* Results across all experiments and weeks are directly comparable.
* The rare-class test sets are small (likely around 10 images; confirm in SS-04), so single-run
  differences are noisy. Mitigated
  by repeating comparisons over several seeds (see ADR 0003).
* Changing the split (e.g. a different threshold) requires a new ADR and re-running every
  reported experiment.
