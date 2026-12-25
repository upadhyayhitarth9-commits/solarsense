"""Acceptance tests for ticket SS-05 (transfer learning).

Written before the implementation, as the ticket's spec. They are skipped
until you start SS-05: delete the `pytestmark` line, run `make test`, watch
them fail, then implement until they pass.

pretrained=False is used so the tests never download weights.
"""

from __future__ import annotations

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from solarsense.data import make_loaders  # noqa: E402
from solarsense.models import build_model  # noqa: E402
from solarsense.train import TrainConfig, run_experiment, train_one_epoch  # noqa: E402


@pytest.mark.parametrize("name", ["resnet18", "efficientnet_b0"])
def test_pretrained_architectures_output_six_classes(name):
    model = build_model(name, num_classes=6, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 6)


def test_small_cnn_accepts_the_same_arguments():
    model = build_model("small_cnn", num_classes=6, pretrained=False)
    assert model(torch.randn(1, 3, 224, 224)).shape == (1, 6)


@pytest.mark.parametrize("name, head_prefix", [("resnet18", "fc."), ("efficientnet_b0", "classifier.")])
def test_freeze_backbone_leaves_only_the_head_trainable(name, head_prefix):
    model = build_model(name, num_classes=6, pretrained=False, freeze_backbone=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "the new head must stay trainable"
    assert all(n.startswith(head_prefix) for n in trainable)


def test_train_config_exposes_the_new_options():
    cfg = TrainConfig(model="resnet18", pretrained=True, freeze_backbone=False)
    assert cfg.pretrained and not cfg.freeze_backbone


def test_frozen_backbone_does_not_change_during_training(splits_dir, class_root):
    """The point of freezing: after an epoch the backbone is unchanged, the head is not."""
    model = build_model("resnet18", num_classes=6, pretrained=False, freeze_backbone=True)
    backbone_before = model.conv1.weight.detach().clone()
    head_before = model.fc.weight.detach().clone()

    loader = make_loaders(splits_dir, class_root, image_size=64, batch_size=16, num_workers=0)["train"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    criterion = torch.nn.CrossEntropyLoss()
    train_one_epoch(model, loader, criterion, optimizer, scaler, torch.device("cpu"), use_amp=False)

    assert torch.equal(model.conv1.weight, backbone_before)
    assert not torch.equal(model.fc.weight, head_before)


def test_run_experiment_records_transfer_settings(splits_dir, class_root, tmp_path):
    cfg = TrainConfig(
        run_name="smoke_resnet",
        model="resnet18",
        pretrained=False,
        freeze_backbone=True,
        image_size=64,
        batch_size=16,
        epochs=1,
        num_workers=0,
        amp=False,
        splits_dir=str(splits_dir),
        output_dir=str(tmp_path),
    )
    run_experiment(cfg, class_root)
    row = pd.read_csv(tmp_path / "runs.csv").iloc[0]
    assert row["model"] == "resnet18"
    assert not row["pretrained"]
    assert row["freeze_backbone"]
