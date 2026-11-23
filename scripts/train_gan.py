"""Train the conditional BiLSTM-CNN GAN.

    python scripts/train_gan.py --data ecg                 # MIT-BIH N/S/V beats (use a GPU)
    python scripts/train_gan.py --data sine --epochs 20    # conditional sine sanity check
    python scripts/train_gan.py --data ecg --epochs 2 --iters 50 --tag smoke   # quick CPU check
    python scripts/train_gan.py --data ecg --loss wgan-gp --d-steps 5 --tag wgangp

Outputs (per run tag):
    outputs/checkpoints/gan/<tag>/{best,last}.pt
    outputs/results/gan/<tag>.json          history (losses, per-class MMD)
    outputs/figures/gan/<tag>/epoch_XXX.png generated vs real samples
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_split_beats  # noqa: E402
from src.data.sine import SINE_BANDS, dominant_frequency, make_sines  # noqa: E402
from src.models.gan import build_gan  # noqa: E402
from src.training.gan import GANConfig, GANTrainer  # noqa: E402
from src.utils.config import ensure_dirs, get_device, load_config, set_seed  # noqa: E402

CLASS_NAMES = {"ecg": ("N", "S", "V"), "sine": tuple(f"{lo}-{hi} rad" for lo, hi in SINE_BANDS)}


def load_data(cfg, which: str):
    if which == "sine":
        X, y = make_sines(3334, seed=cfg["seed"])        # ~10k training waves (paper)
        Xr, yr = make_sines(1000, seed=cfg["seed"] + 1)  # ~3k test waves (paper)
        return X, y, Xr, yr
    norm = cfg["gan"]["normalization"]
    pdir = cfg["paths"]["processed_data"]
    tr = load_split_beats(pdir, "train", norm)
    ref_split = cfg["gan"]["mmd_reference"]
    if ref_split == "train":
        return tr["X"], tr["y"], tr["X"], tr["y"]
    ref = load_split_beats(pdir, ref_split, norm)
    return tr["X"], tr["y"], ref["X"], ref["y"]


def sample_figure(G, X_ref, y_ref, names, path, n=6, seed=0):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, len(names), figsize=(4.5 * len(names), 5.5), sharey=True)
    for c, name in enumerate(names):
        gen = G.generate(torch.full((n,), c, dtype=torch.long)).numpy()
        real = X_ref[y_ref == c][rng.choice((y_ref == c).sum(), n, replace=False)]
        axes[0, c].plot(real.T, lw=0.8)
        axes[0, c].set_title(f"real {name}")
        axes[1, c].plot(gen.T, lw=0.8)
        axes[1, c].set_title(f"generated {name}")
        for a in axes[:, c]:
            a.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--data", choices=["ecg", "sine"], default="ecg")
    p.add_argument("--tag", default=None, help="run name (default: data name)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--iters", type=int, help="iterations per epoch")
    p.add_argument("--loss", choices=["bce", "wgan-gp"])
    p.add_argument("--d-steps", type=int)
    p.add_argument("--minibatch", type=int, help="minibatch-discrimination kernels (0 = off)")
    p.add_argument("--seed", type=int)
    p.add_argument("--fig-every", type=int, default=5, help="save a sample figure every N epochs")
    args = p.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)
    device = get_device()
    tag = args.tag or args.data

    model_cfg = dict(cfg["gan"]["model"])
    train_cfg = dict(cfg["gan"]["train"], seed=seed)
    if args.data == "sine":  # paper's best sine model: BiLSTM generator + 1CNN discriminator
        model_cfg["disc_layers"] = "paper_1cnn"
        train_cfg["batch_size"] = 50                     # paper: batches of 50 records
    overrides = {"epochs": args.epochs, "iters_per_epoch": args.iters, "loss": args.loss,
                 "d_steps": args.d_steps}
    train_cfg.update({k: v for k, v in overrides.items() if v is not None})
    if args.minibatch is not None:
        model_cfg["minibatch_kernels"] = args.minibatch

    X, y, X_ref, y_ref = load_data(cfg, args.data)
    seq_len = X.shape[1]
    G, D = build_gan(seq_len, model_cfg)
    gcfg = GANConfig(**train_cfg)
    print(f"[{tag}] data={args.data} X={X.shape} device={device} "
          f"G params={sum(p.numel() for p in G.parameters()):,} "
          f"D params={sum(p.numel() for p in D.parameters()):,}\n  {gcfg}")

    names = CLASS_NAMES[args.data]
    fig_dir = cfg["paths"]["figures"] / "gan" / tag
    ckpt_dir = cfg["paths"]["checkpoints"] / "gan" / tag

    def on_eval(epoch, trainer):
        if epoch % args.fig_every == 0 or epoch == gcfg.epochs:
            sample_figure(trainer.G, X_ref, y_ref, names, fig_dir / f"epoch_{epoch:03d}.png", seed=seed)

    extra = {"seq_len": seq_len, "n_classes": 3, "model_config": model_cfg, "data": args.data,
             "normalization": cfg["gan"]["normalization"] if args.data == "ecg" else None}
    trainer = GANTrainer(G, D, gcfg, device)
    hist = trainer.fit(X, y, X_ref, y_ref, ckpt_dir=ckpt_dir, extra=extra, on_eval=on_eval)
    print(f"done in {hist.seconds:.0f}s  best epoch {hist.best_epoch} (mean MMD {hist.best_score:.4f})"
          f"  diverged={hist.diverged}")

    result = {"tag": tag, "data": args.data, "model_config": model_cfg, "train_config": asdict(gcfg),
              "best_epoch": hist.best_epoch, "best_mmd_mean": hist.best_score,
              "diverged": hist.diverged, "seconds": hist.seconds, "history": hist.epochs}

    if args.data == "sine":  # conditioning check: dominant frequency of generated waves per class
        freq_acc = {}
        for c, (lo, hi) in enumerate(SINE_BANDS):
            f = dominant_frequency(trainer.G.generate(torch.full((1000,), c, dtype=torch.long)).numpy())
            freq_acc[names[c]] = float(((f >= lo - 0.25) & (f <= hi + 0.25)).mean())
        result["frequency_in_band"] = freq_acc
        print("fraction of generated waves whose dominant frequency is in the class band:", freq_acc)

    out = cfg["paths"]["results"] / "gan"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
