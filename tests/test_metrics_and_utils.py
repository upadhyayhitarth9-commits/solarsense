"""Tests for metrics and run-tracking helpers (no PyTorch needed)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from solarsense.metrics import compute_metrics, per_class_table, plot_confusion_matrix
from solarsense.utils import append_to_registry, git_commit, update_registry

CLASSES = ["a", "b", "c"]


def test_perfect_predictions():
    y = np.array([0, 1, 2, 2])
    m = compute_metrics(y, y, CLASSES)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]


def test_known_values():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    m = compute_metrics(y_true, y_pred, CLASSES)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class"]["a"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["b"]["recall"] == pytest.approx(1.0)
    assert m["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["c"]["support"] == 2


def test_class_absent_from_predictions_and_labels_does_not_crash():
    m = compute_metrics([0, 0, 1], [0, 0, 1], CLASSES)
    assert m["per_class"]["c"]["recall"] == 0.0
    assert m["per_class"]["c"]["support"] == 0
    assert per_class_table(m).shape == (3, 4)


def test_confusion_plot_runs():
    ax = plot_confusion_matrix([[2, 1, 0], [0, 3, 0], [0, 0, 0]], CLASSES)
    assert ax.get_xlabel() == "Predicted"


def test_registry_append_and_update(tmp_path):
    path = tmp_path / "runs.csv"
    append_to_registry(path, {"run_id": "r1", "val_macro_f1": 0.5})
    append_to_registry(path, {"run_id": "r2", "val_macro_f1": 0.6, "new_field": "x"})
    update_registry(path, "r1", {"test_macro_f1": 0.55})
    table = pd.read_csv(path)
    assert list(table["run_id"]) == ["r1", "r2"]
    assert table.loc[0, "test_macro_f1"] == pytest.approx(0.55)
    assert pd.isna(table.loc[1, "test_macro_f1"])
    assert table.loc[1, "new_field"] == "x"
    with pytest.raises(KeyError):
        update_registry(path, "missing", {"x": 1})


def test_git_commit_outside_repo(tmp_path):
    assert git_commit(tmp_path) == "unknown"


def test_registry_keeps_commit_hashes_as_text(tmp_path):
    """'9e60371' looks like scientific notation and '0123456' like an integer to pandas;
    both must survive being appended to and re-read from the registry unchanged."""
    from solarsense.reporting import load_registry
    from solarsense.utils import read_registry

    path = tmp_path / "runs.csv"
    append_to_registry(path, {"run_id": "r1", "git_commit": "9e60371", "val_macro_f1": 0.5})
    append_to_registry(path, {"run_id": "r2", "git_commit": "0123456", "val_macro_f1": 0.6})
    update_registry(path, "r1", {"test_macro_f1": 0.55})
    assert list(read_registry(path)["git_commit"]) == ["9e60371", "0123456"]
    assert list(load_registry(path)["git_commit"]) == ["9e60371", "0123456"]
