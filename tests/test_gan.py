"""Tests for the conditional DCGAN (SS-11)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from solarsense.gan import (  # noqa: E402
    GAN_REGISTRY,
    Discriminator,
    GanConfig,
    Generator,
    diff_augment,
    generate,
    init_weights,
    load_generator,
    train_gan,
)
from solarsense.gan_data import export_rare_images, rare_training_images  # noqa: E402


def test_generator_makes_64px_images_in_minus_one_to_one():
    G = Generator(nz=16, num_classes=2, ngf=8)
    out = G(torch.randn(4, 16), torch.tensor([0, 1, 0, 1]))
    assert out.shape == (4, 3, 64, 64)
    assert out.min() >= -1 and out.max() <= 1


def test_the_class_label_changes_the_image():
    torch.manual_seed(0)
    G = Generator(nz=16, num_classes=2, ngf=8).eval()
    z = torch.randn(1, 16)
    assert not torch.allclose(G(z, torch.tensor([0])), G(z, torch.tensor([1])))


def test_discriminator_gives_one_score_per_image():
    D = Discriminator(num_classes=2, ndf=8)
    assert D(torch.randn(5, 3, 64, 64), torch.tensor([0, 1, 1, 0, 1])).shape == (5,)


def test_dcgan_initialisation():
    G = Generator(nz=16, num_classes=2, ngf=32)
    G.apply(init_weights)
    conv = G.net[0]
    assert conv.weight.std().item() == pytest.approx(0.02, abs=0.005)


def test_diff_augment_keeps_shape_changes_pixels_and_passes_gradients():
    x = torch.rand(3, 3, 64, 64, requires_grad=True)
    y = diff_augment(x)
    assert y.shape == x.shape
    assert not torch.allclose(y, x)
    y.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


@pytest.fixture
def gan_export(splits_dir, class_root, tmp_path):
    out = tmp_path / "export"
    export_rare_images(rare_training_images(splits_dir), class_root, out, splits_dir, size=64)
    return out


def test_train_gan_smoke_run_is_tracked(gan_export, tmp_path):
    cfg = GanConfig(
        export_dir=str(gan_export),
        nz=16,
        ngf=8,
        ndf=8,
        batch_size=4,
        epochs=2,
        sample_every=1,
        output_dir=str(tmp_path / "gan"),
    )
    run = train_gan(cfg)
    run_dir = run["run_dir"]
    for name in ("config.json", "run_info.json", "history.csv", "generator.pt", "samples_epoch_0002.png"):
        assert (run_dir / name).exists(), name
    assert len(pd.read_csv(run_dir / "history.csv")) == 2
    registry = pd.read_csv(tmp_path / "gan" / GAN_REGISTRY, dtype={"git_commit": str})
    assert list(registry["run_id"]) == [run["run_id"]]
    saved = json.loads((run_dir / "config.json").read_text())
    assert GanConfig(**{**saved, "classes": tuple(saved["classes"])}) == cfg


def test_reloaded_generator_reproduces_and_generate_is_deterministic(gan_export, tmp_path):
    cfg = GanConfig(
        export_dir=str(gan_export),
        nz=16,
        ngf=8,
        ndf=8,
        batch_size=4,
        epochs=1,
        sample_every=1,
        output_dir=str(tmp_path / "gan"),
    )
    run = train_gan(cfg)
    G, loaded = load_generator(run["run_dir"])
    assert loaded == cfg
    a = generate(G, 3, class_idx=1, seed=7)
    assert a.shape == (3, 3, 64, 64)
    assert torch.equal(a, generate(G, 3, class_idx=1, seed=7))
    assert torch.allclose(a, generate(run["generator"], 3, class_idx=1, seed=7), atol=1e-5)
