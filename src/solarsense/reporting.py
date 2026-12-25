"""Turn the run registry (runs.csv) into report-ready tables and figures.

One training run is one sample: a different seed gives a different number. So
every comparison in the report (SS-08 model comparison, SS-15 synthetic-data
experiment) is reported as mean +/- standard deviation over seeds, grouped by
the setting being compared. This module does that grouping in one place, so
every table and figure is computed the same way. No PyTorch needed.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solarsense.metrics import SERIES_COLORS
from solarsense.utils import read_registry

logger = logging.getLogger(__name__)

DIRTY_SUFFIX = "-dirty"


def load_registry(registry: str | Path | pd.DataFrame, include_dirty: bool = False) -> pd.DataFrame:
    """Read runs.csv (or take an already loaded table) and drop dirty runs.

    A run whose git commit ends in '-dirty' was trained with uncommitted code,
    so nobody can reproduce it or see exactly what it ran. Those runs are left
    out by default; `include_dirty=True` keeps them (e.g. for a quick look
    while debugging, never for the report).
    """
    table = registry.copy() if isinstance(registry, pd.DataFrame) else read_registry(registry)
    if include_dirty:
        return table
    if "git_commit" not in table.columns:
        logger.warning("Registry has no git_commit column, so dirty runs cannot be detected")
        return table
    dirty = table["git_commit"].astype(str).str.endswith(DIRTY_SUFFIX)
    if dirty.any():
        logger.info("Excluding %d dirty run(s) (uncommitted code): %s", dirty.sum(), _run_ids(table[dirty]))
    return table[~dirty].reset_index(drop=True)


def summarise_runs(
    registry: str | Path | pd.DataFrame,
    group_by: Sequence[str],
    metrics: Sequence[str],
    include_dirty: bool = False,
) -> pd.DataFrame:
    """Mean and standard deviation of each metric, one row per setting.

    Args:
        registry: path to runs.csv, or the table itself.
        group_by: the columns that define a setting, e.g. ["model"] for SS-08
            or ["model", "augment"] for SS-15. Runs that differ only in seed
            end up in the same group.
        metrics: registry columns to summarise, e.g. ["val_macro_f1",
            "val_recall_Physical-damage"].
        include_dirty: keep runs trained with uncommitted code (see load_registry).

    Returns:
        One row per group: the group_by columns, `n_runs`, `seeds` (so a
        missing seed is easy to spot), then `<metric>_mean` and `<metric>_std`
        for each metric. The std is the sample std (ddof=1), i.e. an estimate
        of how much the result moves from seed to seed; it is NaN for a group
        with a single run, because one run says nothing about spread.
    """
    group_by, metrics = list(group_by), list(metrics)
    if not group_by:
        raise ValueError("group_by needs at least one column")
    if not metrics:
        raise ValueError("metrics needs at least one column")

    table = load_registry(registry, include_dirty=include_dirty)
    missing = [c for c in group_by + metrics if c not in table.columns]
    if missing:
        raise KeyError(f"Columns not in the registry: {missing}. Available: {list(table.columns)}")
    if table.empty:
        raise ValueError("No runs left to summarise (all dirty? try include_dirty=True to check)")

    _warn_about_repeated_seeds(table, group_by)
    for metric in metrics:  # a blank cell can make pandas read a column as text
        table[metric] = pd.to_numeric(table[metric], errors="coerce")

    # dropna=False: a column added later (e.g. a new TrainConfig field) is empty
    # for older runs. Those runs form their own group instead of silently vanishing.
    grouped = table.groupby(group_by, dropna=False, sort=True)
    summary = grouped.size().rename("n_runs").to_frame()
    if "seed" in table.columns:
        summary["seeds"] = grouped["seed"].agg(lambda s: ", ".join(str(v) for v in sorted(s.dropna())))
    for metric in metrics:
        values = grouped[metric]
        summary[f"{metric}_mean"] = values.mean()
        summary[f"{metric}_std"] = values.std(ddof=1)
        n_present = values.count()
        short = n_present < summary["n_runs"]
        if short.any():
            # Typical for test metrics: only final models are evaluated on the test set.
            logger.warning(
                "%s is missing for some runs in %d group(s); mean/std use the runs that have it",
                metric,
                short.sum(),
            )
    return summary.reset_index()


def format_mean_std(summary: pd.DataFrame, metrics: Sequence[str], decimals: int = 3) -> pd.DataFrame:
    """Replace each metric's mean/std column pair with one "0.812 ± 0.014" column.

    This is the table that goes into the report. A group with one run shows
    "0.812 (n=1)" instead of a misleading "± nan".
    """
    table = summary.copy()
    for metric in metrics:
        mean, std = table.pop(f"{metric}_mean"), table.pop(f"{metric}_std")
        table[metric] = [
            "–"
            if pd.isna(m)
            else (f"{m:.{decimals}f} (n=1)" if pd.isna(s) else f"{m:.{decimals}f} ± {s:.{decimals}f}")
            for m, s in zip(mean, std, strict=True)
        ]
    return table


def plot_grouped_bars(
    summary: pd.DataFrame,
    metrics: Sequence[str],
    group_by: Sequence[str],
    metric_labels: dict[str, str] | None = None,
    ax=None,
    title: str = "",
    ylabel: str = "",
):
    """Bar chart of the summary: metrics along the x-axis, one coloured bar per
    setting, error bars = std over seeds.

    Colour stands for the setting (e.g. condition a/b/c), not the metric, so
    the same setting keeps the same colour across every figure, as long as
    the summaries list the groups in the same order (summarise_runs sorts them).

    What to look for: if two settings' error bars overlap a lot, the
    difference between them may just be seed noise. With 3 seeds, treat it as
    a hint, not proof.
    """
    group_by, metrics = list(group_by), list(metrics)
    metric_labels = metric_labels or {}
    n_groups = len(summary)
    if n_groups > len(SERIES_COLORS):
        raise ValueError(
            f"{n_groups} settings but only {len(SERIES_COLORS)} distinguishable colours: "
            "split the figure (e.g. one per model family) instead of reusing colours"
        )

    ax = ax or plt.subplots(figsize=(max(6.0, 1.4 * len(metrics) + 2), 4.5))[1]
    x = np.arange(len(metrics))
    width = 0.8 / n_groups
    for i, (_, row) in enumerate(summary.iterrows()):
        means = [row[f"{m}_mean"] for m in metrics]
        stds = [0.0 if pd.isna(row[f"{m}_std"]) else row[f"{m}_std"] for m in metrics]
        ax.bar(
            x - 0.4 + width * (i + 0.5),
            means,
            width,
            yerr=stds,
            color=SERIES_COLORS[i],
            edgecolor="white",  # thin gap between neighbouring bars
            linewidth=1,
            capsize=3,
            error_kw={"elinewidth": 1, "ecolor": "#333333"},
            label=_group_label(row, group_by),
        )

    ax.set_xticks(x, [metric_labels.get(m, m) for m in metrics], rotation=20 if len(metrics) > 3 else 0)
    values = summary[[f"{m}_mean" for m in metrics]].to_numpy(dtype=float)
    if np.nanmin(values) >= 0 and np.nanmax(values) <= 1:
        ax.set_ylim(0, 1.05)  # the scores in this project lie in [0, 1]: keep that scale honest
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    # Outside the plot: scores near 1.0 would otherwise sit under the legend.
    ax.legend(
        frameon=False, title=", ".join(group_by), fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0)
    )
    if title:
        ax.set_title(title)
    return ax


def _group_label(row: pd.Series, group_by: list[str]) -> str:
    """'resnet18' for one grouping column, 'model=resnet18, augment=True' for several."""
    if len(group_by) == 1:
        return str(row[group_by[0]])
    return ", ".join(f"{c}={row[c]}" for c in group_by)


def _warn_about_repeated_seeds(table: pd.DataFrame, group_by: list[str]) -> None:
    """The same setting run twice with the same seed is usually a re-run that
    should replace the old one. Counting both makes the std look smaller than
    it is, so flag it and let the user decide which to drop."""
    if "seed" not in table.columns:
        return
    repeated = table[table.duplicated(group_by + ["seed"], keep=False)]
    if not repeated.empty:
        logger.warning(
            "Same setting and seed appear more than once (re-runs?): %s. Both are counted; "
            "drop the one you don't want before summarising.",
            _run_ids(repeated),
        )


def _run_ids(table: pd.DataFrame) -> list:
    return list(table["run_id"]) if "run_id" in table.columns else list(table.index)
