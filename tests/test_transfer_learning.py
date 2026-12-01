"""Acceptance tests for ticket SS-05 (transfer learning).

Written before the implementation, as the ticket's spec. They are skipped
until you start SS-05: delete the `pytestmark` line, run `make test`, watch
them fail, then implement until they pass.

pretrained=False is used so the tests never download weights.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(reason="SS-05 not started: delete this line when you pick up the ticket")

torch = pytest.importorskip("torch")

from solarsense.models import build_model  # noqa: E402
from solarsense.train import TrainConfig  # noqa: E402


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
