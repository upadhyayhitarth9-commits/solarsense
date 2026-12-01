# How we work

SolarSense is run like a small industry ML team: every change goes through a ticket, a branch,
a pull request, automated checks and a review. It takes a few extra minutes per change. In return,
`main` always works, every result can be reproduced, and the report writes itself from the history.

## Team and roles

| | **You** (repo owner) | **Claude** (tech lead / pair) |
|---|---|---|
| Owns | Final decisions, `main` branch, all GPU runs on Colab | Architecture, interfaces, infrastructure, tests |
| Writes | Core modelling code (transfer learning, Grad-CAM, GANs, forecasters), experiments, report | Scaffolding, data loaders, evaluation tooling, tests/specs, docs drafts |
| Reviews | Every Claude PR | Every PR you open |
| Merges | Yes | Never |

**Rules**

* Every ticket has exactly **one owner**; the other person reviews.
* Nothing reaches `main` without a pull request, green CI and a review.
* You author the core modelling code, because you have to explain and defend it (and the course's
  AI-use policy may require it). Adjust the split once Prof. Jin's policy is confirmed.
* Claude cannot see your Colab session. When something fails, paste the full error and the cell;
  when an experiment finishes, paste the new rows of `outputs/runs.csv`.

## The workflow: ticket → branch → PR → review → merge

1. **Pick a ticket** from `docs/ROADMAP.md` (or the GitHub board) and mark it *In progress*.
2. **Branch from the latest `main`:**
   ```bash
   git switch main && git pull
   git switch -c feat/SS-05-transfer-learning
   ```
   Prefixes: `feat/` new capability, `fix/` bug, `exp/` experiment, `test/`, `docs/`, `refactor/`, `chore/`.
3. **Commit small and often**, using [Conventional Commits](https://www.conventionalcommits.org/):
   ```
   feat(models): add resnet18 backbone with replaceable head (SS-05)
   fix(data): convert palette PNGs with transparency correctly
   exp(part2): run conditions a/b/c with 5 seeds (SS-15)
   ```
4. **Run `make check`** (lint + tests) before pushing. The pre-commit hook already formats your code.
5. **Open a pull request.** The template asks for what, why, how it was tested and results.
   Link the ticket (`Closes #12`). Aim for < 400 changed lines; split bigger work.
6. **Review → fix → approve.** CI must be green.
7. **Squash-merge**, delete the branch, `git pull` in Colab.

## Definition of done

A ticket is done when **all** of these hold:

- [ ] Logic lives in `src/solarsense/` (notebooks only orchestrate and display)
- [ ] New logic has tests; `make check` passes locally and CI is green
- [ ] Public functions have type hints and a docstring that explains *why*, not just *what*
- [ ] Reviewed and approved
- [ ] For experiments: run from committed code (no `-dirty` in `run_info.json`), rows present in
      `runs.csv`, results and conclusion written in the ticket/PR
- [ ] Docs updated if behaviour or a decision changed (README, data card, ADR)

## Review checklist

Reviewer, check in this order:

1. **Leakage:** is the test set untouched? Are synthetic images only ever added to *training* data?
   Are the frozen split files unchanged?
2. **Correctness:** does the code do what the ticket says? Edge cases (empty class, odd image modes)?
3. **Reproducibility:** seeds set, settings in a config (not hard-coded), runs registered?
4. **Tests:** would a test fail if this code broke?
5. **Clarity:** could the author explain every line in the report or to Prof. Jin?
6. **Hygiene:** no data, checkpoints, secrets or large outputs committed.

Write comments as questions or suggestions. Prefix optional ones with `nit:`.

## Experiment protocol

Experiments are where projects quietly go wrong, so they get extra rules.

1. **Write the plan before running** (experiment issue template): hypothesis, setup, metric, and
   the *decision rule*, i.e. what result would make you choose what. Deciding afterwards invites
   cherry-picking.
2. **Settings go in a config** (`configs/*.yaml` or `TrainConfig`), not in edited code.
3. **Run from committed code.** Every run records its git commit; `-dirty` runs are exploration only.
4. **Repeat with seeds** (≥ 3, ideally 5) whenever comparing settings, and report mean ± std.
5. **Record results in the ticket:** the `run_id`s, a table built from `runs.csv`, the conclusion,
   and the decision.

**Never:** choose anything based on test results; regenerate the split; train a generative model
on validation or test images.

## Code conventions

* `src/solarsense/` holds all reusable logic. If a notebook cell has more than ~20 lines of
  logic, move it into a module and test it.
* Library code uses `logging`, not `print`.
* Notebooks are numbered (`02_transfer_learning.ipynb`). Commit them with outputs when they
  document results, but keep them under 2 MB (the pre-commit hook blocks larger files).
* New experiment = new config, not an edited default.
* Formatting is automatic (ruff). Don't argue with the formatter.

## Data and secrets

* Never commit images, datasets, checkpoints or `kaggle.json` (blocked by `.gitignore` and pre-commit).
* `splits/*.csv` are committed and frozen. Changing them requires a decision record (ADR).

## Cadence

* **Session start (stand-up):** tell Claude *Done / Next / Blockers*, plus any errors or new
  `runs.csv` rows. Claude replies with the plan for the session.
* **End of each week (sprint review):** compare results with the plan, update `docs/ROADMAP.md`,
  and do a two-line retro: one thing to keep, one thing to change.
* **Significant decisions** get a short ADR in `docs/decisions/`.

## One-time setup

**Local machine**

```bash
make install-dev      # pip install -e ".[dev]"  +  pre-commit install
make check            # lint + tests: should be green before you change anything
```

**GitHub**

1. Create the `solarsense` repository and push the initial commit.
2. *Settings → Branches → Add rule* for `main`: require a pull request and require the
   `lint-and-test` status check. (GitHub doesn't let you approve your own PR, so don't require an
   approval while you're the only GitHub user; Claude's review happens in the PR conversation.)
3. Create labels: `feature`, `experiment`, `bug`, `part-1`, `part-2`, `part-3`, `dashboard`.
4. Create a Project board with columns *Backlog / Ready / In progress / In review / Done*, and add
   the tickets from `docs/ROADMAP.md` as issues.
5. Connect GitHub to Claude (claude.ai → Settings → Connectors → GitHub). Claude can then open
   PRs and review yours directly. Until then, Claude sends changes as patch or zip files and you
   share `git diff` output for review.
