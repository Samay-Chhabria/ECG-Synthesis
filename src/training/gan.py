"""Training loop for the conditional GAN.

Losses
  bce     : standard GAN (paper Eq. 1) with the non-saturating generator loss,
            max log D(G(z)) (paper Section 3.1). Optional one-sided label smoothing.
  wgan-gp : Wasserstein loss with gradient penalty (Gulrajani et al. 2017), the
            stabilisation fallback named in the proposal / paper's future work.

The discriminator is updated ``d_steps`` times per generator update (paper:
"trained multiple times for a single generator training phase"), Adam optimiser.

Batches are class-balanced by default, so the rare S class is seen as often
as N during training (the point of the project is generating minority beats).
Every ``eval_every`` epochs the per-class squared MMD between generated beats
and held-out real beats is computed; the checkpoint with the lowest mean MMD
is kept as "best" alongside the last one.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.evaluation.fidelity import mmd2


@dataclass
class GANConfig:
    epochs: int = 60
    batch_size: int = 128
    iters_per_epoch: int | None = None    # default: len(train) // batch_size
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    betas: tuple = (0.5, 0.999)
    d_steps: int = 2
    loss: str = "bce"                     # "bce" | "wgan-gp"
    gp_weight: float = 10.0
    real_label: float = 1.0               # < 1.0 enables one-sided label smoothing
    balanced: bool = True
    eval_every: int = 1
    n_eval_per_class: int = 500
    seed: int = 42


@dataclass
class GANHistory:
    epochs: list = field(default_factory=list)
    best_epoch: int = 0
    best_score: float = math.inf
    diverged: bool = False
    seconds: float = 0.0


def gradient_penalty(D: nn.Module, real: torch.Tensor, fake: torch.Tensor,
                     labels: torch.Tensor) -> torch.Tensor:
    """E[(||grad_x D(x_hat)||_2 - 1)^2] on random interpolates of real and fake."""
    eps = torch.rand(real.size(0), *([1] * (real.dim() - 1)), device=real.device)
    x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    out = D(x_hat, labels)
    grad, = torch.autograd.grad(out.sum(), x_hat, create_graph=True)
    return ((grad.flatten(1).norm(dim=1) - 1) ** 2).mean()


class BatchSampler:
    """Draws (indices, labels); class-balanced or uniform over the training set."""

    def __init__(self, y: np.ndarray, n_classes: int, balanced: bool, seed: int):
        self.rng = np.random.default_rng(seed)
        self.y, self.n_classes, self.balanced = y, n_classes, balanced
        self.by_class = [np.flatnonzero(y == c) for c in range(n_classes)]

    def labels(self, n: int) -> np.ndarray:
        if self.balanced:
            return self.rng.integers(0, self.n_classes, n)
        return self.y[self.rng.integers(0, len(self.y), n)]

    def batch(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if not self.balanced:
            idx = self.rng.integers(0, len(self.y), n)
            return idx, self.y[idx]
        labels = self.labels(n)
        idx = np.array([self.by_class[c][self.rng.integers(len(self.by_class[c]))] for c in labels])
        return idx, labels


class GANTrainer:
    def __init__(self, G: nn.Module, D: nn.Module, cfg: GANConfig, device="cpu"):
        if cfg.loss not in ("bce", "wgan-gp"):
            raise ValueError(f"Unknown GAN loss: {cfg.loss}")
        self.G, self.D, self.cfg, self.device = G.to(device), D.to(device), cfg, device
        self.opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr_g, betas=tuple(cfg.betas))
        self.opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr_d, betas=tuple(cfg.betas))

    # --- single updates -------------------------------------------------------
    def d_step(self, real: torch.Tensor, labels: torch.Tensor) -> float:
        cfg = self.cfg
        with torch.no_grad():
            fake = self.G(self.G.sample_noise(len(labels), self.device), labels)
        d_real, d_fake = self.D(real, labels), self.D(fake, labels)
        if cfg.loss == "bce":
            loss = (F.binary_cross_entropy_with_logits(d_real, torch.full_like(d_real, cfg.real_label))
                    + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
        else:
            loss = d_fake.mean() - d_real.mean() + cfg.gp_weight * gradient_penalty(self.D, real, fake, labels)
        self.opt_d.zero_grad()
        loss.backward()
        self.opt_d.step()
        return loss.item()

    def g_step(self, labels: torch.Tensor) -> float:
        fake = self.G(self.G.sample_noise(len(labels), self.device), labels)
        d_fake = self.D(fake, labels)
        if self.cfg.loss == "bce":
            loss = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
        else:
            loss = -d_fake.mean()
        self.opt_g.zero_grad()
        loss.backward()
        self.opt_g.step()
        return loss.item()

    # --- evaluation -----------------------------------------------------------
    def evaluate(self, X_ref: np.ndarray, y_ref: np.ndarray, rng: np.random.Generator) -> dict:
        """Per-class squared MMD between generated and reference beats."""
        out = {}
        n_classes = self.G.n_classes
        for c in range(n_classes):
            ref = X_ref[y_ref == c]
            n = min(self.cfg.n_eval_per_class, len(ref))
            ref = ref[rng.choice(len(ref), n, replace=False)]
            gen = self.G.generate(torch.full((n,), c, dtype=torch.long)).numpy()
            out[f"mmd_{c}"] = mmd2(gen, ref)
        out["mmd_mean"] = float(np.mean([out[f"mmd_{c}"] for c in range(n_classes)]))
        return out

    # --- full training --------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, X_ref: np.ndarray, y_ref: np.ndarray,
            ckpt_dir: str | Path | None = None, extra: dict | None = None,
            log: Callable = print, on_eval: Callable | None = None) -> GANHistory:
        cfg = self.cfg
        X_t = torch.as_tensor(X, dtype=torch.float32)
        sampler = BatchSampler(y, self.G.n_classes, cfg.balanced, cfg.seed)
        eval_rng = np.random.default_rng(cfg.seed + 1)
        iters = cfg.iters_per_epoch or max(1, len(X) // cfg.batch_size)
        hist, t0 = GANHistory(), time.time()

        for epoch in range(1, cfg.epochs + 1):
            d_losses, g_losses = [], []
            for _ in range(iters):
                for _ in range(cfg.d_steps):
                    idx, lab = sampler.batch(cfg.batch_size)
                    d_losses.append(self.d_step(X_t[idx].to(self.device),
                                                torch.as_tensor(lab, device=self.device)))
                lab = torch.as_tensor(sampler.labels(cfg.batch_size), device=self.device)
                g_losses.append(self.g_step(lab))

            rec = {"epoch": epoch, "d_loss": float(np.mean(d_losses)), "g_loss": float(np.mean(g_losses))}
            if not (math.isfinite(rec["d_loss"]) and math.isfinite(rec["g_loss"])):
                hist.diverged = True
                hist.epochs.append(rec)
                log(f"epoch {epoch}: non-finite loss, stopping")
                break

            msg = f"epoch {epoch:3d}  D {rec['d_loss']:.4f}  G {rec['g_loss']:.4f}"
            if cfg.eval_every and epoch % cfg.eval_every == 0:
                rec.update(self.evaluate(X_ref, y_ref, eval_rng))
                msg += "  MMD " + " ".join(f"{rec[f'mmd_{c}']:.4f}" for c in range(self.G.n_classes))
                if rec["mmd_mean"] < hist.best_score:
                    hist.best_score, hist.best_epoch = rec["mmd_mean"], epoch
                    if ckpt_dir:
                        self.save(Path(ckpt_dir) / "best.pt", epoch, extra)
                    msg += "  *"
                if on_eval:
                    on_eval(epoch, self)
            hist.epochs.append(rec)
            log(msg)

        hist.seconds = time.time() - t0
        if ckpt_dir:
            self.save(Path(ckpt_dir) / "last.pt", len(hist.epochs), extra)
        return hist

    def save(self, path: Path, epoch: int, extra: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"G": self.G.state_dict(), "D": self.D.state_dict(), "epoch": epoch,
                    "train_config": asdict(self.cfg), **(extra or {})}, path)
