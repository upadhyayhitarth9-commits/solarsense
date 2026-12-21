# CLAUDE.md: context and rules for Claude Code in this repo

## The project

SolarSense is a course project for Deep Learning for AI (IE 7615 / DADS 7615, Northeastern
University, Prof. Xuemin Jin), built like an industry project. It has three parts:

1. **Panel condition classifier:** photo → Clean, Dusty, Bird-drop, Snow-covered,
   Electrical-damage or Physical-damage (Kaggle `pythonafroz/solar-panel-images`), plus Grad-CAM.
2. **Synthetic defect generator (main research question):** does GAN/diffusion data for the rare
   classes raise rare-class recall? Classifier trained (a) real only, (b) + standard augmentation,
   (c) + standard augmentation + synthetic, over several seeds, same real test set. FID for quality.
3. **Solar power forecaster:** PV output 15 minutes ahead from sky images + past power (Stanford
   SKIPP'D). Persistence baseline → CNN → CNN+LSTM → Transformer. RMSE, MAE, skill vs persistence.

A Streamlit dashboard ties them together. Plan, tickets, owners and status: `docs/ROADMAP.md`.

## Who you are working with, and how to help

The user is a graduate student who **must understand and be able to defend every line** of this
project, and the course's AI-use policy is still being confirmed. Therefore:

* **Tickets owned by the user** (most modelling work, see `docs/ROADMAP.md`): act as a mentor and
  reviewer. Explain concepts in simple words, point to the right APIs and files, review their code,
  find bugs, suggest tests. **Do not write the implementation unless the user explicitly asks.**
  If they ask, keep it minimal and explain it line by line afterwards.
* **Tickets owned by Claude** (infrastructure, loaders, evaluation tooling, tests): implement
  fully, with tests, following the conventions below, and explain what you did.
* When unsure who owns something, ask.
* Prefer short, plain explanations. Check understanding with a question when teaching something new.

## Commands

```bash
make install-dev    # pip install -e ".[dev]" + pre-commit install
make check          # ruff lint + format check + pytest (what CI runs)
make test           # pytest only
make format         # auto-fix lint and formatting
```

Without `make` (e.g. Windows PowerShell): `pytest`, `ruff check .`, `ruff format --check .`,
`ruff check --fix . ; ruff format .`

Run `make check` (or the equivalents) before every commit you suggest.

## Code layout

* `src/solarsense/dataset_index.py`: find, audit, de-duplicate (MD5 + dHash) and split images. No PyTorch.
* `src/solarsense/data.py`: transforms, `SolarPanelDataset`, `make_loaders`.
* `src/solarsense/models.py`: `build_model()`; SmallCNN now, pretrained models in SS-05.
* `src/solarsense/train.py`: `TrainConfig`, training loop, `run_experiment`, `evaluate_on_test`.
* `src/solarsense/metrics.py`, `utils.py`: metrics/plots; seeding, logging, git commit, run registry.
* `tests/`: pytest on a synthetic dataset built in `tests/conftest.py`. PyTorch tests skip if torch
  is missing. `tests/test_transfer_learning.py` holds SS-05's acceptance tests (skipped until started).
* `notebooks/`: orchestration and results only. `scripts/`: CLI entry points. `configs/`: one YAML per experiment.

## Rules that must never be broken

1. **Never regenerate or edit `splits/*.csv`.** The split is frozen (ADR 0002). Changing it needs a new ADR.
2. **Never use the test set for any decision.** Select on validation macro-F1 (ADR 0003).
   `evaluate_on_test()` is only for final models.
3. **Synthetic images come only from training images** and are only added to training data.
4. **Never commit data, images, checkpoints, `kaggle.json` or other secrets.**
5. Every training run goes through `run_experiment()` so it gets a run ID, config, git commit and
   a row in `runs.csv` (ADR 0004). Don't bypass it.
6. Don't commit to `main` or push without the user's go-ahead.

## Conventions

* Logic in `src/solarsense/`, never only in a notebook; library code uses `logging`, not `print`.
* Type hints on public functions; docstrings explain *why*.
* New experiment = new config / `TrainConfig` values, not edited defaults.
* New logic gets tests. Keep `TrainConfig` loadable from old `config.json` files (add fields with defaults).
* Ruff formatting, line length 110 (pinned ruff version in `pyproject.toml`).
* Branches `feat/SS-xx-short-name`, `fix/…`, `exp/…`; Conventional Commits with the ticket ID,
  e.g. `feat(models): add resnet18 backbone (SS-05)`. PRs use `.github/pull_request_template.md`.

## Environment

* The user runs notebooks **locally in VS Code** (`.venv` kernel) on an Apple-silicon Mac.
  `get_device()` picks CUDA > Apple GPU (MPS) > CPU; MPS trains a ResNet-18 about 5x faster than the
  CPU. Override with `SOLARSENSE_DEVICE=cpu|mps|cuda`; tests always force `cpu`, like CI.
  **Google Colab** (browser or the VS Code Colab extension) stays the option for jobs too heavy
  for the laptop, e.g. GAN training.
* On Colab: a runtime cannot see local files. Code gets there only via `git push` → the notebook's
  setup cell clones/pulls the repo. Data is downloaded on the runtime with `kagglehub`. Run outputs
  (checkpoints, `runs.csv`) live on Google Drive under `MyDrive/SolarSense/`.
* When the user pastes Colab errors or `runs.csv` rows, interpret them in the context of the ticket.

## Further reading

`CONTRIBUTING.md` (workflow, definition of done, review checklist), `docs/decisions/` (ADRs),
`docs/data_card.md`, `README.md`.
