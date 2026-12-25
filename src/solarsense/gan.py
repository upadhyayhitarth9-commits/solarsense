"""Conditional DCGAN for the rare defect classes (SS-11).

Two networks compete (Goodfellow et al., 2014; DCGAN: Radford et al., 2015):
  * the Generator turns random noise + a class label into a 64 x 64 image,
  * the Discriminator gets an image + a class label and outputs "real or fake".
They train in turns: D learns to catch the fakes, then G learns to fool D.

"Conditional": one GAN for both rare classes, told which one to draw. With only
~110 training images, sharing what it learns between the classes helps.

DiffAugment (Zhao et al., 2020): with this little data, D quickly memorises the real
photos and G stops learning. Random shifts, colour changes and cut-out squares are
applied to BOTH real and fake images before D sees them, so D cannot memorise; the
operations are differentiable, so G still gets useful gradients through them.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .gan_data import RARE_CLASSES, denormalize_gan, make_gan_loader
from .utils import (
    append_to_registry,
    environment_info,
    get_device,
    git_commit,
    save_json,
    seed_everything,
    timestamp,
)

logger = logging.getLogger(__name__)

GAN_REGISTRY = "gan_runs.csv"


@dataclass
class GanConfig:
    """Everything that defines one GAN training run (saved as config.json)."""

    run_name: str = "dcgan_rare"
    export_dir: str = "data/gan/rare_train_128"  # from scripts/export_gan_data.py (SS-10)
    classes: tuple[str, ...] = RARE_CLASSES
    image_size: int = 64  # the architecture below is built for 64 x 64
    nz: int = 100  # length of the random noise vector
    ngf: int = 64  # generator width (feature maps in its last hidden layer)
    ndf: int = 64  # discriminator width
    batch_size: int = 32
    epochs: int = 1500  # ~110 images = 3 batches per epoch, so ~4,500 updates
    lr: float = 2e-4  # DCGAN paper values: Adam, lr 2e-4, beta1 0.5
    beta1: float = 0.5
    real_label: float = 0.9  # "one-sided label smoothing": D aims for 0.9, not 1.0, on real images
    diffaugment: bool = True
    sample_every: int = 100  # save a grid of samples every N epochs
    seed: int = 42
    output_dir: str = "outputs/gan"


def init_weights(module: nn.Module) -> None:
    """DCGAN initialisation: conv weights ~ N(0, 0.02), BatchNorm scale ~ N(1, 0.02)."""
    if isinstance(module, nn.Conv2d | nn.ConvTranspose2d):
        nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class Generator(nn.Module):
    """Noise (nz) + class label -> 3 x 64 x 64 image in [-1, 1].

    Each ConvTranspose2d doubles the height and width: 1 -> 4 -> 8 -> 16 -> 32 -> 64,
    while the number of feature maps shrinks. tanh puts the output in [-1, 1], the
    same range as the real images from make_gan_loader().
    """

    def __init__(self, nz: int = 100, num_classes: int = 2, ngf: int = 64):
        super().__init__()
        self.nz = nz
        self.label_embedding = nn.Embedding(num_classes, nz)  # a learned vector per class

        def up(cin: int, cout: int, first: bool = False) -> list[nn.Module]:
            stride, pad = (1, 0) if first else (2, 1)
            return [
                nn.ConvTranspose2d(cin, cout, 4, stride, pad, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(True),
            ]

        self.net = nn.Sequential(
            *up(2 * nz, ngf * 8, first=True),  # 4 x 4
            *up(ngf * 8, ngf * 4),  # 8 x 8
            *up(ngf * 4, ngf * 2),  # 16 x 16
            *up(ngf * 2, ngf),  # 32 x 32
            nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),  # 64 x 64
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, self.label_embedding(labels)], dim=1)  # noise + "which class"
        return self.net(x[:, :, None, None])


class Discriminator(nn.Module):
    """3 x 64 x 64 image + class label -> one score (logit): high = "looks real".

    The label enters as an extra image channel (a learned 64 x 64 map per class), so
    D judges "is this a real Physical-damage image?", not just "is this real?".
    Each strided Conv2d halves the size: 64 -> 32 -> 16 -> 8 -> 4 -> 1.
    LeakyReLU (not ReLU) keeps a small gradient for negative inputs, which DCGAN
    found important for the discriminator.
    """

    def __init__(self, num_classes: int = 2, ndf: int = 64, image_size: int = 64):
        super().__init__()
        self.image_size = image_size
        self.label_map = nn.Embedding(num_classes, image_size * image_size)

        def down(cin: int, cout: int, bn: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not bn)]
            if bn:
                layers.append(nn.BatchNorm2d(cout))
            return [*layers, nn.LeakyReLU(0.2, True)]

        self.net = nn.Sequential(
            *down(4, ndf, bn=False),  # 32 x 32 (no BatchNorm on the first layer, as in DCGAN)
            *down(ndf, ndf * 2),  # 16 x 16
            *down(ndf * 2, ndf * 4),  # 8 x 8
            *down(ndf * 4, ndf * 8),  # 4 x 4
            nn.Conv2d(ndf * 8, 1, 4, 1, 0),  # 1 x 1: the score
        )

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        label_channel = self.label_map(labels).view(-1, 1, self.image_size, self.image_size)
        return self.net(torch.cat([images, label_channel], dim=1)).view(-1)


def diff_augment(x: torch.Tensor) -> torch.Tensor:
    """Random brightness/saturation/contrast, shift and cut-out, per image.

    Built from differentiable tensor operations only, so gradients flow through it
    back to the generator.
    """
    n = x.size(0)
    # colour: brightness, saturation, contrast
    x = x + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5)
    mean = x.mean(dim=1, keepdim=True)
    x = (x - mean) * (torch.rand(n, 1, 1, 1, device=x.device) * 2) + mean
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    x = (x - mean) * (torch.rand(n, 1, 1, 1, device=x.device) + 0.5) + mean
    # shift by up to 1/8 of the image, filling with zeros
    h, w = x.shape[2:]
    shift = max(1, h // 8)
    padded = F.pad(x, [shift] * 4)
    dx, dy = torch.randint(0, 2 * shift + 1, (2,)).tolist()
    x = padded[:, :, dy : dy + h, dx : dx + w]
    # cut-out: zero a random square of half the image size
    size = h // 2
    cy, cx = torch.randint(0, h - size + 1, (2,)).tolist()
    mask = torch.ones_like(x[:, :1])
    mask[:, :, cy : cy + size, cx : cx + size] = 0
    return x * mask


def sample_grid(generator: Generator, z: torch.Tensor, labels: torch.Tensor):
    """Generated images for fixed noise and labels, as a [0, 1] image grid tensor."""
    from torchvision.utils import make_grid

    generator.eval()
    with torch.no_grad():
        images = generator(z, labels)
    generator.train()
    return make_grid(denormalize_gan(images.cpu()), nrow=8, padding=2)


def train_gan(cfg: GanConfig) -> dict:
    """Train the conditional DCGAN and track the run like a classifier run (ADR 0004):
    outputs/gan/<run_id>/ gets config.json, run_info.json, history.csv, sample grids
    and generator.pt, and gan_runs.csv gets one row.
    """
    from torchvision.utils import save_image

    seed_everything(cfg.seed)
    device = get_device()
    run_id = f"{cfg.run_name}-{timestamp()}"
    while (Path(cfg.output_dir) / run_id).exists():
        run_id += "b"
    run_dir = Path(cfg.output_dir) / run_id
    run_dir.mkdir(parents=True)
    commit = git_commit()
    save_json(asdict(cfg), run_dir / "config.json")
    save_json(
        {
            "run_id": run_id,
            "git_commit": commit,
            "device": str(device),
            "started_at": timestamp(),
            "environment": environment_info(),
        },
        run_dir / "run_info.json",
    )

    loader = make_gan_loader(cfg.export_dir, cfg.image_size, cfg.batch_size, cfg.classes, seed=cfg.seed)
    G = Generator(cfg.nz, len(cfg.classes), cfg.ngf).to(device)
    D = Discriminator(len(cfg.classes), cfg.ndf, cfg.image_size).to(device)
    G.apply(init_weights)
    D.apply(init_weights)
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy in one stable step
    augment = diff_augment if cfg.diffaugment else (lambda x: x)

    # Fixed noise: the same 32 "seeds" (16 per class) in every sample grid, so the
    # grids over time show how the generator's drawings of the SAME inputs improve.
    fixed_z = torch.randn(32, cfg.nz, device=device)
    fixed_labels = torch.arange(len(cfg.classes), device=device).repeat_interleave(32 // len(cfg.classes))

    logger.info(
        "GAN run %s on %s | commit %s | %d training images | G %s, D %s weights",
        run_id,
        device,
        commit,
        len(loader.dataset),
        f"{sum(p.numel() for p in G.parameters()):,}",
        f"{sum(p.numel() for p in D.parameters()):,}",
    )
    history, start = [], time.time()
    for epoch in range(1, cfg.epochs + 1):
        sums = {"loss_d": 0.0, "loss_g": 0.0, "d_real": 0.0, "d_fake": 0.0}
        for real, labels in loader:
            real, labels = real.to(device), labels.to(device)
            n = real.size(0)
            z = torch.randn(n, cfg.nz, device=device)
            fake = G(z, labels)

            # 1) Discriminator: real -> real_label (0.9), fake -> 0.
            #    fake.detach(): this step must not change the generator.
            opt_d.zero_grad(set_to_none=True)
            out_real = D(augment(real), labels)
            out_fake = D(augment(fake.detach()), labels)
            loss_d = bce(out_real, torch.full_like(out_real, cfg.real_label)) + bce(
                out_fake, torch.zeros_like(out_fake)
            )
            loss_d.backward()
            opt_d.step()

            # 2) Generator: make D call the fakes real (target 1).
            opt_g.zero_grad(set_to_none=True)
            out = D(augment(fake), labels)
            loss_g = bce(out, torch.ones_like(out))
            loss_g.backward()
            opt_g.step()

            sums["loss_d"] += loss_d.item()
            sums["loss_g"] += loss_g.item()
            sums["d_real"] += torch.sigmoid(out_real).mean().item()  # D's average "real" score on real images
            sums["d_fake"] += torch.sigmoid(out_fake).mean().item()  # ... and on fakes
        row = {"epoch": epoch, **{k: v / len(loader) for k, v in sums.items()}}
        history.append(row)
        if epoch % cfg.sample_every == 0 or epoch in (1, cfg.epochs):
            save_image(sample_grid(G, fixed_z, fixed_labels), run_dir / f"samples_epoch_{epoch:04d}.png")
            logger.info(
                "epoch %4d | loss D %.3f G %.3f | D(real) %.2f D(fake) %.2f | %.0fs",
                epoch,
                row["loss_d"],
                row["loss_g"],
                row["d_real"],
                row["d_fake"],
                time.time() - start,
            )

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    torch.save({"generator_state": G.state_dict(), "config": asdict(cfg)}, run_dir / "generator.pt")
    last = history[-1]
    append_to_registry(
        Path(cfg.output_dir) / GAN_REGISTRY,
        {
            "run_id": run_id,
            "run_name": cfg.run_name,
            "git_commit": commit,
            "device": str(device),
            "epochs": cfg.epochs,
            "diffaugment": cfg.diffaugment,
            "seed": cfg.seed,
            "lr": cfg.lr,
            "final_loss_d": last["loss_d"],
            "final_loss_g": last["loss_g"],
            "final_d_real": last["d_real"],
            "final_d_fake": last["d_fake"],
            "minutes": round((time.time() - start) / 60, 2),
        },
    )
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "generator": G,
        "history": pd.DataFrame(history),
        "device": device,
    }


def load_generator(run_dir: str | Path, device=None) -> tuple[Generator, GanConfig]:
    """Rebuild a trained generator from its run folder (generator.pt)."""
    device = device or get_device()
    ckpt = torch.load(Path(run_dir) / "generator.pt", map_location=device)
    cfg = GanConfig(**{**ckpt["config"], "classes": tuple(ckpt["config"]["classes"])})
    G = Generator(cfg.nz, len(cfg.classes), cfg.ngf)
    G.load_state_dict(ckpt["generator_state"])
    return G.to(device).eval(), cfg


@torch.no_grad()
def generate(generator: Generator, n: int, class_idx: int, seed: int = 0) -> torch.Tensor:
    """n generated images of one class, in [-1, 1], on the CPU. Same seed = same images."""
    device = next(generator.parameters()).device
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, generator.nz, generator=g).to(device)
    labels = torch.full((n,), class_idx, dtype=torch.long, device=device)
    generator.eval()
    return generator(z, labels).cpu()
