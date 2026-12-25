"""Training and evaluation loops for the panel-condition classifier."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import make_loaders
from .dataset_index import CLASSES
from .metrics import compute_metrics
from .models import build_model
from .utils import (
    append_to_registry,
    count_parameters,
    environment_info,
    get_device,
    git_commit,
    save_json,
    seed_everything,
    timestamp,
    update_registry,
)

logger = logging.getLogger(__name__)

REGISTRY_NAME = "runs.csv"


@dataclass
class TrainConfig:
    """Everything that defines one training run. Saved next to the results,
    so six weeks from now you can still tell exactly how a number was made."""

    run_name: str = "small_cnn_noaug"
    model: str = "small_cnn"
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 40
    lr: float = 1e-3
    weight_decay: float = 1e-4
    augment: bool = False  # Part 2 condition (a) = False, (b) = True
    class_weighted_loss: bool = False
    pretrained: bool = True  # start from ImageNet weights (ignored by small_cnn)
    freeze_backbone: bool = False  # train only the new final layer
    patience: int = 12  # early stopping: epochs without val macro-F1 improvement
    num_workers: int = 2  # Colab gives you 2 CPU cores
    seed: int = 42
    amp: bool = True  # mixed precision on GPU (about 2x faster on a T4)
    splits_dir: str = "splits"
    output_dir: str = "outputs"


def class_weights(train_labels: list[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights: w_c = N / (K * n_c).

    A mistake on a rare class then costs more in the loss than a mistake on a
    common class. An alternative to (not a replacement for) more data.
    """
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    return torch.tensor(counts.sum() / (num_classes * np.maximum(counts, 1)))


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp: bool):
    """One pass over the training set. Returns (mean loss, accuracy)."""
    model.train()  # turns on dropout and batch-statistics mode in BatchNorm
    total_loss, correct, n = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)  # gradients accumulate unless cleared
        # autocast runs the forward pass in float16 where it is safe to do so.
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        # The scaler multiplies the loss before backward so small float16
        # gradients do not round to zero, then un-scales before the update.
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        n += images.size(0)
    return total_loss / n, correct / n


@torch.no_grad()  # no gradients needed for evaluation: faster, less memory
def predict(model, loader, device, criterion=None, use_amp: bool = False):
    """Returns (y_true, y_pred, probabilities, mean loss)."""
    model.eval()  # dropout off; BatchNorm uses its running averages
    ys, probs, total_loss, n = [], [], 0.0, 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images).float()
        if criterion is not None:
            total_loss += criterion(logits, targets).item() * images.size(0)
        probs.append(logits.softmax(dim=1).cpu())
        ys.append(targets.cpu())
        n += images.size(0)
    probs = torch.cat(probs).numpy()
    return torch.cat(ys).numpy(), probs.argmax(axis=1), probs, total_loss / max(n, 1)


def evaluate(model, loader, device=None) -> dict:
    device = device or get_device()
    y, pred, _, _ = predict(model, loader, device)
    return compute_metrics(y, pred, CLASSES)


def overfit_one_batch(model, loader, device=None, steps: int = 150, lr: float = 1e-3) -> list[float]:
    """Sanity check: a correct model + loss + optimizer can memorise one batch.

    If the loss does not go to ~0 here, there is a bug (wrong labels, a
    missing optimizer.step(), a broken transform...). Much cheaper to find it
    now than after a 20-minute training run.
    """
    device = device or get_device()
    model = model.to(device).train()
    images, targets = next(iter(loader))
    images, targets = images.to(device), targets.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def _metric_columns(prefix: str, metrics: dict) -> dict:
    cols = {f"{prefix}_accuracy": metrics["accuracy"], f"{prefix}_macro_f1": metrics["macro_f1"]}
    for c in CLASSES:
        cols[f"{prefix}_recall_{c}"] = metrics["per_class"][c]["recall"]
    return cols


def run_experiment(cfg: TrainConfig, data_root: str | Path) -> dict:
    """Train one model end to end; keep the checkpoint with the best val macro-F1.

    Every call gets a unique run_id (run_name + timestamp), so re-running never
    overwrites earlier results. Writes to {output_dir}/{run_id}/:
      config.json   the TrainConfig (can be loaded back into TrainConfig(**...))
      run_info.json git commit, library versions, GPU, start time
      history.csv   per-epoch losses and metrics
      best.pt       weights of the best epoch
      metrics.json  validation metrics of the best epoch
    and appends one row to {output_dir}/runs.csv, the registry of all runs.

    The test set is NOT touched here; see evaluate_on_test().
    """
    seed_everything(cfg.seed)
    device = get_device()
    # Mixed precision only on NVIDIA GPUs. On a Mac (MPS) training stays in float32:
    # float16 support there is less mature, and MPS is already ~5x faster than the CPU.
    use_amp = cfg.amp and device.type == "cuda"
    logger.info("Training on %s (mixed precision: %s)", device, use_amp)
    run_id = f"{cfg.run_name}-{timestamp()}"
    while (Path(cfg.output_dir) / run_id).exists():  # two runs started in the same second
        run_id += "b"
    run_dir = Path(cfg.output_dir) / run_id
    run_dir.mkdir(parents=True)

    commit = git_commit()
    if commit == "unknown" or commit.endswith("-dirty"):
        logger.warning(
            "Code version is '%s'. Results are only reproducible from committed code: "
            "commit (or pull) before runs you intend to report.",
            commit,
        )
    save_json(asdict(cfg), run_dir / "config.json")
    save_json(
        {
            "run_id": run_id,
            "git_commit": commit,
            "started_at": timestamp(),
            "device": str(device),
            "environment": environment_info(),
        },
        run_dir / "run_info.json",
    )

    loaders = make_loaders(
        cfg.splits_dir, data_root, cfg.image_size, cfg.batch_size, cfg.augment, cfg.num_workers, cfg.seed
    )
    model = build_model(
        cfg.model, num_classes=len(CLASSES), pretrained=cfg.pretrained, freeze_backbone=cfg.freeze_backbone
    ).to(device)

    weight = None
    if cfg.class_weighted_loss:
        weight = class_weights(loaders["train"].dataset.targets, len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    # AdamW = Adam with weight decay applied correctly (a mild L2-style penalty).
    # Only trainable weights go to the optimizer: with freeze_backbone that is just the new head.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    # Cosine schedule: start at lr, smoothly decay towards 0 by the last epoch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    logger.info(
        "Run %s on %s | commit %s | %s parameters | train/val/test = %d/%d/%d images",
        run_id,
        device,
        commit,
        f"{count_parameters(model):,}",
        len(loaders["train"].dataset),
        len(loaders["val"].dataset),
        len(loaders["test"].dataset),
    )

    best_f1, best_epoch, history = -1.0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, use_amp
        )
        y, pred, _, val_loss = predict(model, loaders["val"], device, criterion, use_amp)
        val = compute_metrics(y, pred, CLASSES)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
                "lr": lr_now,
                "seconds": time.time() - t0,
            }
        )
        marker = ""
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, marker = val["macro_f1"], epoch, "  <- best so far, saved"
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": asdict(cfg),
                    "classes": CLASSES,
                    "epoch": epoch,
                    "val_macro_f1": best_f1,
                    "git_commit": commit,
                },
                run_dir / "best.pt",
            )
        logger.info(
            "epoch %3d | train loss %.3f acc %.3f | val loss %.3f acc %.3f macro-F1 %.3f | %.0fs%s",
            epoch,
            train_loss,
            train_acc,
            val_loss,
            val["accuracy"],
            val["macro_f1"],
            history[-1]["seconds"],
            marker,
        )
        if epoch - best_epoch >= cfg.patience:
            logger.info("Early stopping: no val macro-F1 improvement for %d epochs.", cfg.patience)
            break

    history = pd.DataFrame(history)
    history.to_csv(run_dir / "history.csv", index=False)

    # Reload the best weights (not the last ones) before reporting.
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    val_metrics = evaluate(model, loaders["val"], device)
    results = {
        "run_id": run_id,
        "run_name": cfg.run_name,
        "git_commit": commit,
        "best_epoch": best_epoch,
        "val": val_metrics,
    }
    save_json(results, run_dir / "metrics.json")

    registry = Path(cfg.output_dir) / REGISTRY_NAME
    append_to_registry(
        registry,
        {
            "run_id": run_id,
            "run_name": cfg.run_name,
            "git_commit": commit,
            "model": cfg.model,
            "augment": cfg.augment,
            "class_weighted_loss": cfg.class_weighted_loss,
            "pretrained": cfg.pretrained,
            "freeze_backbone": cfg.freeze_backbone,
            "seed": cfg.seed,
            "device": str(device),
            "lr": cfg.lr,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            **_metric_columns("val", val_metrics),
        },
    )
    logger.info(
        "Best epoch %d: val accuracy %.3f, val macro-F1 %.3f. Logged to %s",
        best_epoch,
        val_metrics["accuracy"],
        val_metrics["macro_f1"],
        registry,
    )
    return {
        "run_id": run_id,
        "model": model,
        "history": history,
        "results": results,
        "loaders": loaders,
        "run_dir": run_dir,
        "registry": registry,
        "device": device,
    }


def evaluate_on_test(run: dict) -> dict:
    """Evaluate a finished run on the test set: once, for a final model.

    Saves test_metrics.json in the run folder and adds the test numbers to that
    run's row in the registry, so every reported test number has a run_id and
    a git commit attached.
    """
    metrics = evaluate(run["model"], run["loaders"]["test"], run["device"])
    save_json(metrics, run["run_dir"] / "test_metrics.json")
    update_registry(run["registry"], run["run_id"], _metric_columns("test", metrics))
    return metrics


def load_trained_model(run_dir: str | Path, device=None) -> tuple[nn.Module, TrainConfig]:
    """Rebuild a finished run's best model from its folder (config.json + best.pt).

    Used for analysis after training (Grad-CAM, the dashboard), so a model can be
    reloaded from its run ID alone, with exactly the settings it was trained with.
    """
    run_dir = Path(run_dir)
    device = device or get_device()
    cfg = TrainConfig(**json.loads((run_dir / "config.json").read_text()))
    # pretrained=False: the trained weights come from best.pt, so nothing is downloaded.
    model = build_model(cfg.model, num_classes=len(CLASSES), pretrained=False)
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), cfg


def evaluate_saved_run_on_test(run_dir: str | Path, data_root: str | Path, num_workers: int = 0) -> dict:
    """Evaluate a finished run (from its folder) on the test set: once, for a final model.

    Same effect as evaluate_on_test(), but works on runs trained earlier, e.g. by
    scripts/train_classifier.py. Refuses to run twice for the same run: looking at
    test results, changing something and testing again would quietly turn the test
    set into a second validation set (ADR 0003).
    """
    run_dir = Path(run_dir)
    if (run_dir / "test_metrics.json").exists():
        raise RuntimeError(f"{run_dir.name} was already evaluated on the test set (test_metrics.json exists)")
    model, cfg = load_trained_model(run_dir)
    device = next(model.parameters()).device
    loaders = make_loaders(
        cfg.splits_dir, data_root, cfg.image_size, cfg.batch_size, False, num_workers, cfg.seed
    )
    metrics = evaluate(model, loaders["test"], device)
    save_json(metrics, run_dir / "test_metrics.json")
    update_registry(run_dir.parent / REGISTRY_NAME, run_dir.name, _metric_columns("test", metrics))
    logger.info("%s: test macro-F1 %.3f", run_dir.name, metrics["macro_f1"])
    return metrics
