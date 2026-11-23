"""Non-generative minority-class augmentation baselines.

All methods (and, later, the GAN/VAE augmentation) raise every minority class
to the same target count, so the comparison is only about *what* the extra
beats are, not how many there are.
"""

from __future__ import annotations

import numpy as np


def minority_targets(y: np.ndarray, ratio: float, majority: int = 0) -> dict[int, int]:
    """Target count per minority class = ratio * majority count (never below current count)."""
    counts = np.bincount(y)
    target = int(round(ratio * counts[majority]))
    return {c: max(target, int(counts[c])) for c in range(len(counts)) if c != majority}


def random_oversample(X: np.ndarray, y: np.ndarray, targets: dict[int, int], seed: int = 0):
    """Duplicate randomly chosen real beats (with replacement) up to each target."""
    rng = np.random.default_rng(seed)
    X_parts, y_parts = [X], [y]
    for c, target in targets.items():
        idx = np.flatnonzero(y == c)
        extra = target - len(idx)
        if extra > 0:
            pick = rng.choice(idx, size=extra, replace=True)
            X_parts.append(X[pick])
            y_parts.append(y[pick])
    return np.concatenate(X_parts), np.concatenate(y_parts)


def smote_oversample(X: np.ndarray, y: np.ndarray, targets: dict[int, int], seed: int = 0,
                     k_neighbors: int = 5):
    """SMOTE (Chawla et al. 2002): interpolate between a beat and one of its
    k nearest same-class neighbours, up to each target."""
    from imblearn.over_sampling import SMOTE

    sm = SMOTE(sampling_strategy=targets, k_neighbors=k_neighbors, random_state=seed)
    X_res, y_res = sm.fit_resample(X.reshape(len(X), -1), y)
    return X_res.reshape(-1, *X.shape[1:]).astype(X.dtype), y_res


def apply_augmentation(method: str, X: np.ndarray, y: np.ndarray, ratio: float, seed: int = 0):
    """Dispatch to a baseline. Generative methods are added in later iterations."""
    if method == "none":
        return X, y
    targets = minority_targets(y, ratio)
    if method == "oversample":
        return random_oversample(X, y, targets, seed)
    if method == "smote":
        return smote_oversample(X, y, targets, seed)
    raise ValueError(f"Unknown augmentation method: {method}")
