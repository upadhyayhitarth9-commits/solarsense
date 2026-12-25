"""Tests for Grad-CAM (SS-06) and reloading a trained run."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from solarsense.gradcam import default_target_layer, grad_cam, overlay  # noqa: E402
from solarsense.models import build_model  # noqa: E402
from solarsense.train import TrainConfig, load_trained_model, run_experiment  # noqa: E402

SIZE = 64


@pytest.mark.parametrize("name", ["small_cnn", "resnet18", "efficientnet_b0"])
def test_heatmap_has_image_size_and_unit_range(name):
    model = build_model(name, num_classes=6, pretrained=False)
    torch.manual_seed(0)
    image = torch.randn(3, SIZE, SIZE)
    cam, cls, probs = grad_cam(model, image, default_target_layer(model, name))
    assert cam.shape == (SIZE, SIZE)
    assert cam.min() >= 0 and cam.max() <= 1
    assert probs.shape == (6,) and probs.sum() == pytest.approx(1, abs=1e-5)
    assert cls == int(probs.argmax())  # explains the predicted class by default


def test_explains_the_requested_class():
    model = build_model("resnet18", num_classes=6, pretrained=False)
    _, cls, _ = grad_cam(model, torch.randn(3, SIZE, SIZE), model.layer4, class_idx=3)
    assert cls == 3


def test_works_with_a_frozen_backbone():
    """With every backbone weight frozen, gradients must still reach the target layer."""
    model = build_model("resnet18", num_classes=6, pretrained=False, freeze_backbone=True)
    cam, _, _ = grad_cam(model, torch.randn(3, SIZE, SIZE), model.layer4)
    assert cam.shape == (SIZE, SIZE)


def test_leaves_no_hooks_behind():
    model = build_model("small_cnn", num_classes=6, pretrained=False)
    layer = default_target_layer(model, "small_cnn")
    grad_cam(model, torch.randn(3, SIZE, SIZE), layer)
    assert not layer._forward_hooks


class _HalfImageModel(nn.Module):
    """Toy model: one 1x1 conv (all weights 1), then global average -> 2 scores.
    The conv output is zero wherever the input is zero."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, kernel_size=1, bias=False))
        nn.init.ones_(self.features[0].weight)
        self.head = nn.Linear(4, 2)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


def test_heatmap_lights_up_where_the_evidence_is():
    """Only the left half of the image has content, so only the left half can matter."""
    model = _HalfImageModel()
    with torch.no_grad():
        model.head.weight.fill_(1.0)
    image = torch.zeros(3, SIZE, SIZE)
    image[:, :, : SIZE // 2] = 1.0
    cam, _, _ = grad_cam(model, image, model.features, class_idx=0)
    assert cam[:, : SIZE // 2 - 2].mean() > 0.9
    assert cam[:, SIZE // 2 + 2 :].max() == pytest.approx(0.0, abs=1e-6)


def test_overlay_is_an_rgb_image_in_unit_range():
    rgb = overlay(torch.randn(3, SIZE, SIZE), torch.rand(SIZE, SIZE).numpy())
    assert rgb.shape == (SIZE, SIZE, 3)
    assert rgb.min() >= 0 and rgb.max() <= 1


def test_load_trained_model_reproduces_the_run(splits_dir, class_root, tmp_path):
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
    model, loaded_cfg = load_trained_model(run["run_dir"])
    assert loaded_cfg == cfg
    x = torch.randn(2, 3, SIZE, SIZE)
    with torch.no_grad():
        assert torch.allclose(model(x), run["model"].eval()(x), atol=1e-6)
