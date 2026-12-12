"""Evaluation metrics and plots (no PyTorch needed)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

# A colour-blind-safe categorical order, always used in this order so the same
# series keeps the same colour in every figure of the report. Neighbouring
# colours stay distinguishable for colour-blind readers, which is what matters
# for side-by-side bars and lines. More than 8 series is never "cycle the
# colours": split the figure instead.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def compute_metrics(y_true, y_pred, classes: list[str]) -> dict:
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix.

    * Accuracy can look good on imbalanced data just by getting the big
      classes right.
    * Macro-F1 averages the F1 of each class with equal weight, so a rare
      class counts as much as a common one. This is our main model-selection
      metric.
    * Per-class recall answers the Part 2 question directly: of the real
      physical-damage panels, what fraction did we catch?
    """
    labels = list(range(len(classes)))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            c: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def per_class_table(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(metrics["per_class"]).T.round(3)


def plot_confusion_matrix(cm, classes: list[str], normalize: bool = True, ax=None, title: str = ""):
    """Rows = true class, columns = predicted class.

    With normalize=True each row sums to 1, so the diagonal is per-class recall
    and the off-diagonal cells show which classes get confused with which.
    """
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    ax = ax or plt.subplots(figsize=(6.5, 5.5))[1]
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(classes)):
        for j in range(len(classes)):
            text = f"{shown[i, j]:.2f}\n({int(cm[i, j])})" if normalize else f"{int(cm[i, j])}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if shown[i, j] > (0.5 if normalize else shown.max() / 2) else "black",
            )
    ax.set_title(title or ("Confusion matrix (row-normalised)" if normalize else "Confusion matrix"))
    plt.colorbar(im, ax=ax, fraction=0.046)
    return ax


def plot_history(history: pd.DataFrame, title: str = ""):
    """Learning curves: loss, and accuracy/macro-F1, per epoch.

    What to look for:
      * train loss falling while val loss rises -> overfitting
      * both flat and high -> underfitting (model too small, LR too low, bug)
      * very jagged val curves -> the val set is small; don't over-read single epochs
    """
    blue, orange, aqua = SERIES_COLORS[:3]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["epoch"], history["train_loss"], color=blue, lw=2, label="train")
    axes[0].plot(history["epoch"], history["val_loss"], color=orange, lw=2, label="val")
    axes[0].set_title("Cross-entropy loss")
    axes[1].plot(history["epoch"], history["train_acc"], color=blue, lw=2, label="train accuracy")
    axes[1].plot(history["epoch"], history["val_acc"], color=orange, lw=2, label="val accuracy")
    axes[1].plot(
        history["epoch"], history["val_macro_f1"], color=aqua, lw=2, linestyle="--", label="val macro-F1"
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Accuracy / macro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
