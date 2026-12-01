# SolarSense

<!-- After pushing to GitHub, replace YOUR-USERNAME to show the CI status badge -->
<!-- ![CI](https://github.com/YOUR-USERNAME/solarsense/actions/workflows/ci.yml/badge.svg) -->

Find what is reducing a solar panel's output, and forecast what comes next.
Course project for IE 7615 / DADS 7615, Deep Learning for AI (Northeastern University).

| Part | Question | Data |
|---|---|---|
| 1. Panel condition classifier | Which of 6 conditions is this panel in? | Kaggle "Solar Panel Images" |
| 2. Synthetic defect generator | Do GAN/diffusion images of rare defects improve rare-class recall? | Same, rare classes only |
| 3. Solar power forecaster | What will PV output be ~15 min from now? | Stanford SKIPP'D |

## Repository layout

```
solarsense/
├── src/solarsense/           # all reusable code (tested)
│   ├── dataset_index.py      #   find images, audit, de-duplicate, split (no PyTorch)
│   ├── data.py               #   transforms, Dataset, DataLoaders
│   ├── models.py             #   SmallCNN (+ pretrained models in SS-05)
│   ├── train.py              #   training loop, evaluation, run tracking
│   ├── metrics.py            #   accuracy, macro-F1, per-class recall, plots
│   └── utils.py              #   seeding, logging, git commit, run registry
├── tests/                    # pytest suite on a synthetic dataset; runs in CI
├── notebooks/                # numbered notebooks: orchestration and results only
├── configs/                  # one YAML per experiment
├── scripts/                  # command-line entry points
├── splits/                   # frozen train/val/test CSVs (committed, never regenerated)
├── docs/
│   ├── ROADMAP.md            #   sprints, tickets, owners, status
│   ├── data_card.md          #   what the dataset is and isn't
│   └── decisions/            #   ADRs: why we chose what we chose
├── reports/figures/          # figures for the report and slides
├── .github/                  # CI workflow, PR and issue templates
├── CONTRIBUTING.md           # how we work: workflow, definition of done, review checklist
├── CLAUDE.md                 # context and rules for Claude Code
├── .vscode/                  # shared editor settings and recommended extensions
├── Makefile                  # make check / test / lint / format
└── pyproject.toml            # package, dependencies, ruff and pytest config
```

Planned: `src/solarsense/gan/` (Part 2), `src/solarsense/forecast/` (Part 3), `app/` (Streamlit dashboard).

## Getting started

**Run experiments (Colab):** push the repo to GitHub, open
`notebooks/01_week1_setup_eda_baseline.ipynb` from Colab (*File → Open notebook → GitHub*),
choose a T4 GPU, run top to bottom.

**Develop (VS Code on your laptop):** open the repo folder, accept the recommended extensions
(Python, Jupyter, Ruff), then in the VS Code terminal:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # skip on Mac
make install-dev                     # or: pip install -e ".[dev]" && pre-commit install
make check                           # or: ruff check . && ruff format --check . && pytest
```

Select `.venv` as the Python interpreter (bottom-right of VS Code); tests appear in the Testing
panel. Claude Code reads `CLAUDE.md` for project context and rules. GPU training still happens on
Colab: push your code, then run the notebook in Colab (browser, or VS Code's Colab extension).

Then read [CONTRIBUTING.md](CONTRIBUTING.md) and pick a ticket from [docs/ROADMAP.md](docs/ROADMAP.md).

## Where things live

| What | Where | Why |
|---|---|---|
| Code | GitHub; cloned into `/content/solarsense` each Colab session | versioned, reviewed, the deliverable |
| Raw images | kagglehub cache on the Colab disk (re-downloaded each session) | too big for git; fast local reads |
| Splits | `splits/` in git | every experiment must use the same test set |
| Runs (checkpoints, metrics, `runs.csv`) | Google Drive: `MyDrive/SolarSense/outputs/` | survive Colab disconnects |

## Ground rules

1. **The split is frozen** ([ADR 0002](docs/decisions/0002-frozen-group-aware-split.md)).
2. **The test set is for final numbers only;** select on validation macro-F1 ([ADR 0003](docs/decisions/0003-model-selection-metric.md)).
3. **Synthetic images come from training images only** and are only added to training data.
4. **Every run is traceable:** unique run ID, config, git commit, registry row ([ADR 0004](docs/decisions/0004-run-tracking.md)).
5. **Comparisons use several seeds** and report mean ± std.

## Command line

```bash
make splits DOWNLOAD_DIR=<kagglehub path>
python scripts/train_classifier.py --config configs/baseline_cnn.yaml --data-root <class folder root>
python scripts/train_classifier.py --config configs/baseline_cnn.yaml --data-root <...> \
    --set augment=true run_name=small_cnn_aug seed=1
```
