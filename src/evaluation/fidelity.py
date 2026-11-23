"""Distribution-level fidelity metrics (extended in Iteration 6)."""

from __future__ import annotations

import numpy as np
import torch


def _pairwise_sq(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cdist(a, b).pow(2)


def mmd2(x, y, scales=(0.25, 0.5, 1.0, 2.0, 4.0)) -> float:
    """Unbiased squared MMD (paper Eq. 11) with a sum of Gaussian RBF kernels.

    Bandwidths are multiples of the median pairwise distance of the pooled
    samples ("bandwidth equal to the pairwise distance between the joint data").
    """
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64).flatten(1)
    y = torch.as_tensor(np.asarray(y), dtype=torch.float64).flatten(1)
    n, m = len(x), len(y)
    if n < 2 or m < 2:
        raise ValueError("MMD needs at least two samples per set")
    dxx, dyy, dxy = _pairwise_sq(x, x), _pairwise_sq(y, y), _pairwise_sq(x, y)
    pooled = torch.cat([dxx[~torch.eye(n, dtype=bool)], dyy[~torch.eye(m, dtype=bool)], dxy.flatten()])
    sigma2 = pooled.median().clamp_min(1e-12)

    def k(d):
        return sum(torch.exp(-d / (2 * s * s * sigma2)) for s in scales)

    kxx, kyy, kxy = k(dxx), k(dyy), k(dxy)
    term_x = (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
    term_y = (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
    return float(term_x + term_y - 2 * kxy.mean())
