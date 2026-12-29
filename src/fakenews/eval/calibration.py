"""Temperature scaling and expected calibration error (pure NumPy)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def softmax_2class(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    """Numerically stable softmax over binary logits shaped (N, 2)."""
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"Expected logits shape (N, 2), got {logits.shape}")
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs: NDArray[np.float64] = exp / np.sum(exp, axis=1, keepdims=True)
    return probs


def _nll(logits: NDArray[np.float64], y_true: NDArray[np.int64], temp: float) -> float:
    probs = softmax_2class(logits / temp)
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def fit_temperature(
    logits: NDArray[np.float64],
    y_true: NDArray[np.int64],
    *,
    t_min: float = 0.05,
    t_max: float = 10.0,
) -> float:
    """Minimize validation NLL over scalar temperature T using log-grid + golden refinement."""
    y = np.asarray(y_true, dtype=np.int64)
    grid = np.geomspace(t_min, t_max, num=80)
    losses = [_nll(logits, y, float(t)) for t in grid]
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    phi = (5.0**0.5 - 1.0) / 2.0
    for _ in range(32):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if _nll(logits, y, c) < _nll(logits, y, d):
            hi = d
        else:
            lo = c
    return (lo + hi) / 2.0


def expected_calibration_error(
    y_true: NDArray[np.int64],
    probs_pos: NDArray[np.float64],
    *,
    n_bins: int = 10,
) -> float:
    """Compute binary ECE using predicted top-class confidence and correctness."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs_pos, dtype=np.float64), 0.0, 1.0)
    preds = (p >= 0.5).astype(np.int64)
    conf = np.where(preds == 1, p, 1.0 - p)
    acc = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(acc[mask]) - np.mean(conf[mask])))
    return ece
