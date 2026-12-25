"""Tests for the PyTorch side: transforms, Dataset, model, training loop.

Skipped automatically where PyTorch is not installed; CI installs a CPU build,
so these always run on every pull request.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from solarsense import dataset_index as di  # noqa: E402
from solarsense.data import (  # noqa: E402
    SolarPanelDataset,
    build_transforms,
    denormalize,
    make_loaders,
)
from solarsense.models import SmallCNN, build_model  # noqa: E402
from solarsense.train import (  # noqa: E402
    TrainConfig,
    class_weights,
    evaluate_on_test,
    overfit_one_batch,
    run_experiment,
)
from solarsense.utils import get_device  # noqa: E402

SIZE = 64  # small images keep the CPU tests fast


# --- transforms and dataset -----------------------------------------------------
@pytest.mark.parametrize("augment", [False, True])
def test_transforms_give_fixed_size_tensor(class_root, augment):
    img = di.load_rgb(class_root / "Clean/Clean_1.jpg")
    x = build_transforms(SIZE, augment=augment)(img)
    assert x.shape == (3, SIZE, SIZE)
    assert x.dtype == torch.float32


def test_eval_transform_is_deterministic(class_root):
    img = di.load_rgb(class_root / "Clean/Clean_1.jpg")
    tf = build_transforms(SIZE, augment=False)
    assert torch.equal(tf(img), tf(img))


def test_denormalize_returns_unit_range(class_root):
    img = di.load_rgb(class_root / "Clean/Clean_1.jpg")
    x = denormalize(build_transforms(SIZE)(img))
    assert x.min() >= 0.0 and x.max() <= 1.0


def test_dataset_items(splits_dir, class_root):
    table = di.load_split(splits_dir, "train")
    ds = SolarPanelDataset(table, class_root, build_transforms(SIZE))
    x, y = ds[0]
    assert len(ds) == len(table)
    assert x.shape == (3, SIZE, SIZE)
    assert di.CLASSES[y] == table.loc[0, "label"]


def test_dataset_accepts_absolute_paths(class_root):
    # Part 2 will add synthetic images that live outside the class folders
    table = pd.DataFrame({"relpath": [str(class_root / "Dusty/Dusty_2.jpg")], "label": ["Dusty"]})
    x, y = SolarPanelDataset(table, "/nonexistent/root", build_transforms(SIZE))[0]
    assert x.shape == (3, SIZE, SIZE)
    assert y == di.CLASS_TO_IDX["Dusty"]


def test_loaders(splits_dir, class_root):
    loaders = make_loaders(splits_dir, class_root, image_size=SIZE, batch_size=8, num_workers=0)
    images, targets = next(iter(loaders["train"]))
    assert images.shape == (8, 3, SIZE, SIZE)
    assert targets.dtype == torch.int64
    assert len(loaders["test"].dataset) == len(di.load_split(splits_dir, "test"))


# --- model ---------------------------------------------------------------------------
@pytest.mark.parametrize("size", [64, 224])
def test_small_cnn_output_shape(size):
    model = SmallCNN(num_classes=6).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, size, size)).shape == (2, 6)


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_model("not_a_model")


def test_class_weights_favour_rare_classes():
    w = class_weights([0, 0, 0, 1], num_classes=2)
    assert w[1] > w[0]
    assert float((w * torch.tensor([3.0, 1.0])).sum()) == pytest.approx(4.0)


# --- training --------------------------------------------------------------------------
def test_overfit_one_batch(splits_dir, class_root):
    loaders = make_loaders(splits_dir, class_root, image_size=SIZE, batch_size=8, num_workers=0)
    torch.manual_seed(0)
    losses = overfit_one_batch(SmallCNN(6), loaders["train"], torch.device("cpu"), steps=100)
    assert losses[-1] < 0.1 * losses[0]


def test_run_experiment_end_to_end(splits_dir, class_root, tmp_path):
    cfg = TrainConfig(
        run_name="smoke",
        image_size=SIZE,
        batch_size=16,
        epochs=2,
        num_workers=0,
        amp=False,
        splits_dir=str(splits_dir),
        output_dir=str(tmp_path),
    )
    run = run_experiment(cfg, class_root)
    run_dir = run["run_dir"]
    for name in ("config.json", "run_info.json", "history.csv", "best.pt", "metrics.json"):
        assert (run_dir / name).exists(), name

    # config.json loads straight back into a TrainConfig
    assert TrainConfig(**json.loads((run_dir / "config.json").read_text())) == cfg
    info = json.loads((run_dir / "run_info.json").read_text())
    assert {"git_commit", "environment", "run_id"} <= set(info)

    registry = pd.read_csv(tmp_path / "runs.csv")
    assert list(registry["run_id"]) == [run["run_id"]]
    assert 0.0 <= registry.loc[0, "val_macro_f1"] <= 1.0
    assert registry.loc[0, "device"] == "cpu"
    assert info["device"] == "cpu"

    test = evaluate_on_test(run)
    assert (run_dir / "test_metrics.json").exists()
    registry = pd.read_csv(tmp_path / "runs.csv")
    assert registry.loc[0, "test_macro_f1"] == pytest.approx(test["macro_f1"])

    # a second run never overwrites the first
    run2 = run_experiment(cfg, class_root)
    assert run2["run_dir"] != run_dir
    assert len(pd.read_csv(tmp_path / "runs.csv")) == 2


# --- device selection -------------------------------------------------------------
def test_device_override_is_respected():
    assert get_device().type == "cpu"  # conftest sets SOLARSENSE_DEVICE=cpu


def test_device_override_rejects_unknown_name(monkeypatch):
    monkeypatch.setenv("SOLARSENSE_DEVICE", "tpu")
    with pytest.raises(ValueError, match="tpu"):
        get_device()


def test_device_override_rejects_unavailable_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("SOLARSENSE_DEVICE", "cuda")
    with pytest.raises(RuntimeError, match="not available"):
        get_device()


@pytest.mark.parametrize(
    "cuda, mps, expected", [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_default_device_prefers_nvidia_then_apple_gpu(monkeypatch, cuda, mps, expected):
    monkeypatch.delenv("SOLARSENSE_DEVICE")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert get_device().type == expected


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU (MPS)")
def test_run_experiment_on_mps(splits_dir, class_root, tmp_path, monkeypatch):
    """A real (tiny) training run on the Apple GPU. amp=True is left on to check
    that mixed precision is switched off on MPS instead of crashing."""
    monkeypatch.setenv("SOLARSENSE_DEVICE", "mps")
    cfg = TrainConfig(
        run_name="smoke_mps",
        image_size=SIZE,
        batch_size=16,
        epochs=1,
        num_workers=0,
        amp=True,
        splits_dir=str(splits_dir),
        output_dir=str(tmp_path),
    )
    run = run_experiment(cfg, class_root)
    assert run["device"].type == "mps"
    assert pd.read_csv(tmp_path / "runs.csv").loc[0, "device"] == "mps"
    assert 0.0 <= evaluate_on_test(run)["macro_f1"] <= 1.0


def test_saved_run_is_evaluated_on_test_exactly_once(splits_dir, class_root, tmp_path):
    from solarsense.train import evaluate_saved_run_on_test

    cfg = TrainConfig(
        run_name="smoke",
        image_size=SIZE,
        batch_size=16,
        epochs=1,
        num_workers=0,
        amp=False,
        splits_dir=str(splits_dir),
        output_dir=str(tmp_path),
    )
    run = run_experiment(cfg, class_root)
    metrics = evaluate_saved_run_on_test(run["run_dir"], class_root)
    registry = pd.read_csv(tmp_path / "runs.csv")
    assert registry.loc[0, "test_macro_f1"] == pytest.approx(metrics["macro_f1"])
    assert (run["run_dir"] / "test_metrics.json").exists()
    with pytest.raises(RuntimeError, match="already evaluated"):
        evaluate_saved_run_on_test(run["run_dir"], class_root)
