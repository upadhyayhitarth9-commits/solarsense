# Roadmap and backlog

Four one-week sprints. Each ticket has one **owner** and one **reviewer**. The ownership split is
a *proposal*: confirm it once Prof. Jin's AI-use policy is known (see CONTRIBUTING.md → Roles).
Copy tickets into GitHub Issues when the repo is up (SS-03).

**Status:** ⬜ backlog · 🟦 ready · 🟨 in progress · 🟪 in review · ✅ done

**Scope:** **Core** = part of the committed project · **Stretch** = only if time allows, after the
Core tickets of that part are done. Tickets added later are tagged; untagged tickets are Core.

## Sprint 1 (Week 1): foundations and Part 1 baseline

| ID | Ticket | Owner | Reviewer | Depends | Status |
|---|---|---|---|---|---|
| SS-01 | Repo scaffold, data pipeline, frozen split, baseline CNN, notebook 01 | Claude | You | | 🟪 |
| SS-02 | Engineering setup: tests, CI, pre-commit, run registry, docs | Claude | You | SS-01 | 🟪 |
| SS-03 | GitHub repo, branch protection, board, connect GitHub to Claude | You | Claude | SS-02 | 🟦 |
| SS-04 | Run notebook 01 on Colab, freeze and commit split, fill data card | You | Claude | SS-03 | 🟦 |
| SS-05 | Transfer learning: ResNet-18 and EfficientNet-B0 | You | Claude | SS-04 | 🟦 |
| SS-06 | Grad-CAM heatmaps (module + notebook) | You | Claude | SS-05 | ⬜ |
| SS-07 | Results aggregation: `runs.csv` → mean ± std tables and plots | Claude | You | SS-02 | ⬜ |
| SS-08 | Experiment: Part 1 model comparison (4 models × 3 seeds) | You | Claude | SS-05, SS-07 | ⬜ |
| SS-09 | **Core:** CLIP zero-shot baseline (no training), compared with the trained models | You | Claude | SS-04 | ⬜ |

## Sprint 2 (Week 2): Part 2, synthetic rare defects

| ID | Ticket | Owner | Reviewer | Depends | Status |
|---|---|---|---|---|---|
| SS-10 | Rare-class training-image export and GAN data pipeline | Claude | You | SS-04 | ⬜ |
| SS-11 | DCGAN on rare classes (baseline generator) | You | Claude | SS-10 | ⬜ |
| SS-12 | StyleGAN2-ADA (or diffusion) training on Colab | You | Claude (pairing) | SS-10 | ⬜ |
| SS-13 | FID evaluation module | Claude | You | SS-10 | ⬜ |
| SS-14 | Augmentation experiment harness: conditions a/b/c × seeds | Claude | You | SS-07 | ⬜ |
| SS-15 | Experiment: does synthetic data raise rare-class recall? | You | Claude | SS-12–14 | ⬜ |
| SS-16 | **Stretch:** small diffusion model (DDPM) on rare-class training images; FID and usefulness vs the GAN | You | Claude | SS-10, SS-13 | ⬜ |

## Sprint 3 (Week 3): Part 3, solar power forecasting

| ID | Ticket | Owner | Reviewer | Depends | Status |
|---|---|---|---|---|---|
| SS-20 | SKIPP'D download, dataset and loader with tests | Claude | You | | ⬜ |
| SS-21 | Persistence and pvlib smart-persistence baselines, clear-sky-index target, forecast metrics (RMSE, MAE, skill) | You | Claude | SS-20 | ⬜ |
| SS-22 | CNN on a single sky image | You | Claude | SS-21 | ⬜ |
| SS-23 | CNN + LSTM on image sequences | You | Claude | SS-22 | ⬜ |
| SS-24 | Transformer forecaster | You | Claude (pairing) | SS-23 | ⬜ |
| SS-25 | **Stretch:** next-frame "world model" that predicts the next sky image, vs copy-the-last-frame | You | Claude | SS-20 | ⬜ |
| SS-27 | **Stretch:** ETL upgrade: SKIPP'D to Parquet by day, DuckDB for runs and image metadata, data quality report | Claude | You | SS-20 | ⬜ |

## Sprint 4 (Week 4): product and delivery

| ID | Ticket | Owner | Reviewer | Depends | Status |
|---|---|---|---|---|---|
| SS-30 | Inference API (`predict.py`) and Streamlit app scaffold | Claude | You | SS-06 | ⬜ |
| SS-31 | Dashboard integration: condition, action, Grad-CAM, forecast chart | You | Claude | SS-30, SS-24 | ⬜ |
| SS-32 | Model cards and final data card | Claude drafts | You | SS-15, SS-24 | ⬜ |
| SS-33 | Report, slides, demo video | You | Claude | all | ⬜ |
| SS-34 | Release v1.0: reproduce key results from a clean clone, tag | Both | | SS-33 | ⬜ |

Buffer: Week 2 is the riskiest (GAN training). If it slips, SS-34's day and part of SS-32 absorb it.
Fallback if GANs fail: SS-15 compares augmentation strategies instead (see project plan).

---

## Ticket details: next up

### SS-03: GitHub setup (You)

**Goal:** the project lives on GitHub with protected `main`, CI running, and a board.

**Acceptance criteria**
- [ ] Repo created; initial commit `chore: initial project scaffold (SS-01, SS-02)` pushed to `main`
- [ ] CI ran on that push and is green (Actions tab)
- [ ] Branch protection on `main`: PR required, `lint-and-test` check required
- [ ] Labels and Project board created; SS-04 to SS-08 added as issues
- [ ] `make install-dev` done locally; `make check` green
- [ ] (Recommended) GitHub connected to Claude so PRs can be opened and reviewed directly

### SS-04: Run notebook 01 and freeze the split (You)

**Goal:** real data explored, split frozen and committed, baseline numbers recorded.

**Acceptance criteria**
- [ ] Notebook 01 runs top to bottom on Colab (T4) from a clean clone
- [ ] Duplicate groups and closest train/test pairs inspected visually; threshold kept at 5 or
      changed with a one-paragraph justification (and a new ADR if changed)
- [ ] `splits/*.csv` committed via a PR (`data: freeze train/val/test split (SS-04)`)
- [ ] `docs/data_card.md`: every TODO filled
- [ ] "My observations" cell filled in
- [ ] Baseline runs (no-aug, aug) appear in `runs.csv`; paste the rows in the PR

**Questions to answer in the PR description**
1. How many duplicates and label conflicts did you find? Any surprises when looking at them?
2. Which classes does the baseline confuse most, and does that match what you saw in the images?

### SS-05: Transfer learning (You)

**Goal:** fine-tune ImageNet-pretrained ResNet-18 and EfficientNet-B0 with the existing pipeline.

**Interface (fixed by the acceptance tests in `tests/test_transfer_learning.py`)**
```python
build_model(name: str, num_classes: int = 6, pretrained: bool = True,
            freeze_backbone: bool = False) -> nn.Module
# names: "small_cnn", "resnet18", "efficientnet_b0"
TrainConfig(..., pretrained: bool = True, freeze_backbone: bool = False)
```

**Steps**
1. Branch `feat/SS-05-transfer-learning`. Delete the `pytestmark = ...skip...` line in
   `tests/test_transfer_learning.py`, run `make test`, confirm the new tests fail.
2. Implement in `models.py`. Pointers, not answers: look up `torchvision.models.resnet18` and its
   `weights=` argument; find the name of the final layer of each model (`print(model)`) and
   replace it with a new `nn.Linear` with `num_classes` outputs; for `freeze_backbone`, think
   about `requires_grad`.
3. Add the two fields to `TrainConfig` and pass them through in `run_experiment`.
4. Add `configs/resnet18_finetune.yaml` and `configs/efficientnet_b0_finetune.yaml`. Fine-tuning
   usually wants a smaller learning rate than training from scratch; choose one and justify it.
5. `make check` green, then one Colab run per model; paste `runs.csv` rows in the PR.

**Be ready to explain (reviewer will ask)**
* Why replace the final layer instead of training the whole pretrained network as is?
* Why does the ImageNet normalisation in `data.py` matter now, when it didn't for the small CNN?
* What do you expect to change with `freeze_backbone=True`: speed, accuracy, overfitting?

### SS-07: Results aggregation (Claude)

**Goal:** turn `runs.csv` into report-ready tables and figures, grouped by setting, with mean ±
std over seeds. Needed before any multi-seed comparison (SS-08, SS-15).

**Acceptance criteria**
- [ ] `src/solarsense/reporting.py`: `summarise_runs(registry, group_by=[...], metrics=[...])`
      and a grouped bar plot with error bars
- [ ] Tests with a synthetic registry
- [ ] Excludes `-dirty` runs by default, with a flag to include them

---

## Ticket details: scope additions

### SS-09: CLIP zero-shot baseline (You) · Core · Part 1

Pretrained CLIP with one text prompt per class (e.g. "a photo of a dusty solar panel"), no
training. Choose the prompts on the **validation** set, then evaluate **once** on the frozen test
set (ADR 0003). Compare macro-F1 and per-class recall with the trained models (SS-08).

### SS-16: Small diffusion model (You) · Stretch · Part 2

A small DDPM trained on rare-class **training** images only (rule 3 in CLAUDE.md). Compare FID
(SS-13) and usefulness for rare-class recall with the GAN (SS-11/SS-12).

### SS-21 (extended): stronger forecasting baselines (You) · Part 3

Alongside plain persistence, add a pvlib "smart persistence" baseline (persist the clear-sky
index instead of raw power) and a clear-sky-index target, so later models are judged against a
baseline that already accounts for the sun's daily path.

### SS-25: Next-frame world model (You) · Stretch · Part 3

Predict the next sky image from the previous frames. Compare with "copy the last frame" and show
predicted vs actual frames side by side.

### SS-27: ETL upgrade (Claude) · Stretch · Part 3

Store SKIPP'D as Parquet partitioned by day, keep runs and image metadata in a DuckDB database,
and produce a data quality report.
