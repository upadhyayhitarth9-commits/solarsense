"""Tests for results aggregation (SS-07), on a small synthetic run registry."""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.container import BarContainer

from solarsense.reporting import format_mean_std, load_registry, plot_grouped_bars, summarise_runs
from solarsense.utils import append_to_registry

RARE = "val_recall_Physical-damage"


@pytest.fixture
def registry() -> pd.DataFrame:
    """Two models x 3 seeds, plus one dirty run that would distort the numbers."""
    rows = []
    for model, f1s, recalls in [
        ("resnet18", [0.80, 0.82, 0.84], [0.50, 0.60, 0.70]),
        ("small_cnn", [0.60, 0.60, 0.60], [0.20, 0.30, 0.40]),
    ]:
        for seed, f1, rec in zip([1, 2, 3], f1s, recalls, strict=True):
            rows.append(
                {
                    "run_id": f"{model}-{seed}",
                    "git_commit": "abc1234",
                    "model": model,
                    "augment": False,
                    "seed": seed,
                    "val_macro_f1": f1,
                    RARE: rec,
                }
            )
    rows.append(
        {
            "run_id": "resnet18-dirty",
            "git_commit": "abc1234-dirty",
            "model": "resnet18",
            "augment": False,
            "seed": 4,
            "val_macro_f1": 0.0,
            RARE: 0.0,
        }
    )
    return pd.DataFrame(rows)


def test_mean_and_sample_std_per_group(registry):
    s = summarise_runs(registry, ["model"], ["val_macro_f1", RARE]).set_index("model")
    assert list(s.index) == ["resnet18", "small_cnn"]
    assert s.loc["resnet18", "n_runs"] == 3
    assert s.loc["resnet18", "seeds"] == "1, 2, 3"
    assert s.loc["resnet18", "val_macro_f1_mean"] == pytest.approx(0.82)
    assert s.loc["resnet18", "val_macro_f1_std"] == pytest.approx(0.02)  # ddof=1
    assert s.loc["resnet18", f"{RARE}_std"] == pytest.approx(0.1)
    assert s.loc["small_cnn", "val_macro_f1_std"] == pytest.approx(0.0)


def test_dirty_runs_excluded_by_default_and_included_on_request(registry):
    assert "resnet18-dirty" not in set(load_registry(registry)["run_id"])
    clean = summarise_runs(registry, ["model"], ["val_macro_f1"]).set_index("model")
    with_dirty = summarise_runs(registry, ["model"], ["val_macro_f1"], include_dirty=True).set_index("model")
    assert clean.loc["resnet18", "n_runs"] == 3
    assert with_dirty.loc["resnet18", "n_runs"] == 4
    assert with_dirty.loc["resnet18", "val_macro_f1_mean"] == pytest.approx(0.615)


def test_reads_registry_written_by_append_to_registry(tmp_path, registry):
    path = tmp_path / "runs.csv"
    for row in registry.to_dict("records"):
        append_to_registry(path, row)
    from_csv = summarise_runs(path, ["model"], ["val_macro_f1"])
    from_df = summarise_runs(registry, ["model"], ["val_macro_f1"])
    pd.testing.assert_frame_equal(from_csv, from_df)


def test_several_grouping_columns(registry):
    registry.loc[registry["seed"] == 3, "augment"] = True
    s = summarise_runs(registry, ["model", "augment"], ["val_macro_f1"])
    assert len(s) == 4
    assert s["n_runs"].tolist() == [2, 1, 2, 1]


def test_single_run_group_has_nan_std_and_is_marked_in_table(registry):
    one = registry[registry["seed"] == 1]
    s = summarise_runs(one, ["model"], ["val_macro_f1"])
    assert s["val_macro_f1_std"].isna().all()
    table = format_mean_std(s, ["val_macro_f1"])
    assert table.loc[0, "val_macro_f1"] == "0.800 (n=1)"


def test_format_mean_std_replaces_metric_columns(registry):
    s = summarise_runs(registry, ["model"], ["val_macro_f1", RARE])
    table = format_mean_std(s, ["val_macro_f1", RARE], decimals=2)
    assert list(table.columns) == ["model", "n_runs", "seeds", "val_macro_f1", RARE]
    assert table.loc[0, "val_macro_f1"] == "0.82 ± 0.02"


def test_missing_values_in_a_group_column_form_their_own_group(registry):
    # A column added later (new TrainConfig field) is empty for older runs.
    registry["freeze_backbone"] = [np.nan] * 3 + [True] * 3 + [np.nan]
    s = summarise_runs(registry, ["freeze_backbone"], ["val_macro_f1"])
    assert s["n_runs"].sum() == 6
    assert s["freeze_backbone"].isna().sum() == 1


def test_metric_missing_for_some_runs_uses_available_ones_and_warns(registry, caplog):
    registry["test_macro_f1"] = [0.7, np.nan, np.nan, 0.5, 0.6, np.nan, np.nan]
    with caplog.at_level(logging.WARNING, logger="solarsense.reporting"):
        s = summarise_runs(registry, ["model"], ["test_macro_f1"]).set_index("model")
    assert s.loc["resnet18", "test_macro_f1_mean"] == pytest.approx(0.7)
    assert s.loc["small_cnn", "test_macro_f1_mean"] == pytest.approx(0.55)
    assert "missing for some runs" in caplog.text


def test_repeated_seed_is_flagged(registry, caplog):
    rerun = registry.iloc[[0]].assign(run_id="resnet18-1-rerun")
    with caplog.at_level(logging.WARNING, logger="solarsense.reporting"):
        summarise_runs(pd.concat([registry, rerun]), ["model"], ["val_macro_f1"])
    assert "resnet18-1-rerun" in caplog.text


def test_unknown_column_raises_key_error(registry):
    with pytest.raises(KeyError, match="val_typo"):
        summarise_runs(registry, ["model"], ["val_typo"])


def test_all_runs_dirty_raises_clear_error(registry):
    registry["git_commit"] = "abc1234-dirty"
    with pytest.raises(ValueError, match="include_dirty"):
        summarise_runs(registry, ["model"], ["val_macro_f1"])


def test_grouped_bar_plot_one_series_per_group(registry):
    s = summarise_runs(registry, ["model"], ["val_macro_f1", RARE])
    ax = plot_grouped_bars(s, ["val_macro_f1", RARE], ["model"], metric_labels={RARE: "recall (phys.)"})
    bars = [c for c in ax.containers if isinstance(c, BarContainer)]
    assert len(bars) == 2  # one set of bars per model
    assert all(len(c.patches) == 2 for c in bars)  # one bar per metric
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["resnet18", "small_cnn"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["val_macro_f1", "recall (phys.)"]
    assert bars[0].patches[0].get_height() == pytest.approx(0.82)
    plt.close("all")


def test_grouped_bar_plot_refuses_to_reuse_colours():
    many = pd.DataFrame({"model": [f"m{i}" for i in range(9)], "x_mean": 0.5, "x_std": 0.1})
    with pytest.raises(ValueError, match="split the figure"):
        plot_grouped_bars(many, ["x"], ["model"])
