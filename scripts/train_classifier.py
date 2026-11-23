"""Train the 1D-CNN beat classifier with a given augmentation method and evaluate
it on the unseen test patients.

Usage:
    python scripts/train_classifier.py --augment none --seed 42
    python scripts/train_classifier.py --augment smote --seeds 0 1 2

Writes outputs/results/classifier/<augment>_seed<seed>.json and
outputs/checkpoints/classifier/<augment>_seed<seed>.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.augment import apply_augmentation  # noqa: E402
from src.data.dataset import load_split_beats  # noqa: E402
from src.evaluation.classification import classification_report, format_report  # noqa: E402
from src.models.classifier import BeatCNN  # noqa: E402
from src.training.classifier import TrainConfig, predict, train_classifier  # noqa: E402
from src.utils.config import ensure_dirs, get_device, load_config, set_seed  # noqa: E402


def run(cfg, augment: str, seed: int, epochs: int | None = None) -> dict:
    set_seed(seed)
    device = get_device()
    norm = cfg["data"]["normalization"]
    pdir = cfg["paths"]["processed_data"]
    train = load_split_beats(pdir, "train", norm)
    val = load_split_beats(pdir, "validation", norm)
    test = load_split_beats(pdir, "test", norm)

    X_tr, y_tr = apply_augmentation(augment, train["X"], train["y"],
                                    cfg["augmentation"]["target_ratio"], seed)
    counts = np.bincount(y_tr, minlength=3).tolist()
    print(f"[{augment} | seed {seed}] train class counts N/S/V = {counts}  device={device}")

    ccfg = dict(cfg["classifier"])
    if epochs is not None:
        ccfg["epochs"] = epochs
    tcfg = TrainConfig(seed=seed, **ccfg)
    res = train_classifier(BeatCNN(), X_tr, y_tr, val["X"], val["y"], tcfg, device)

    test_rep = classification_report(test["y"], predict(res.model, test["X"], device))
    print(f"selected epoch {res.selected_epoch} ({tcfg.selection})  ({res.seconds:.0f}s)\n"
          f"TEST (unseen patients):\n{format_report(test_rep)}")

    tag = f"{augment}_seed{seed}"
    ckpt_dir = cfg["paths"]["checkpoints"] / "classifier"
    res_dir = cfg["paths"]["results"] / "classifier"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    torch.save(res.model.state_dict(), ckpt_dir / f"{tag}.pt")
    out = {
        "augment": augment, "seed": seed, "train_counts": counts,
        "train_config": tcfg.__dict__, "selected_epoch": res.selected_epoch, "seconds": res.seconds,
        "validation": res.val, "test": test_rep, "history": res.history,
    }
    with open(res_dir / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--augment", default="none", choices=["none", "oversample", "smote"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    for seed in args.seeds or [cfg["seed"]]:
        run(cfg, args.augment, seed, args.epochs)


if __name__ == "__main__":
    main()
