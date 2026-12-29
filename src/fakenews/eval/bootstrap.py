"""Vectorized paired bootstrap confidence intervals using an isolated NumPy RNG."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def _batch_macro_f1(y_true: NDArray[np.int64], y_pred: NDArray[np.int64]) -> NDArray[np.float64]:
    """Compute binary macro-F1 row-wise with zero_division=0 parity against scikit-learn."""
    y0 = y_true == 0
    y1 = y_true == 1
    p0 = y_pred == 0
    p1 = y_pred == 1

    tp1 = np.sum(y1 & p1, axis=1, dtype=np.float64)
    fp1 = np.sum(y0 & p1, axis=1, dtype=np.float64)
    fn1 = np.sum(y1 & p0, axis=1, dtype=np.float64)
    denom1 = 2.0 * tp1 + fp1 + fn1
    f1_1 = np.divide(2.0 * tp1, denom1, out=np.zeros_like(denom1), where=denom1 > 0.0)

    tp0 = np.sum(y0 & p0, axis=1, dtype=np.float64)
    denom0 = 2.0 * tp0 + fn1 + fp1
    f1_0 = np.divide(2.0 * tp0, denom0, out=np.zeros_like(denom0), where=denom0 > 0.0)

    n_present = (denom0 > 0.0).astype(np.float64) + (denom1 > 0.0).astype(np.float64)
    total_f1 = f1_0 + f1_1
    out: NDArray[np.float64] = np.divide(
        total_f1, n_present, out=np.zeros_like(total_f1), where=n_present > 0.0
    )
    return out


def paired_bootstrap_f1_ci(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap CI for macro-F1(pred_b) - macro-F1(pred_a)."""
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a, and pred_b must have equal length")
    if n_resamples < 1 or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid n_resamples or alpha")

    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)
    n = len(yt)

    obs_a = float(_batch_macro_f1(yt[None, :], pa[None, :])[0])
    obs_b = float(_batch_macro_f1(yt[None, :], pb[None, :])[0])
    observed = obs_b - obs_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    yt_s = yt[idx]
    deltas = _batch_macro_f1(yt_s, pb[idx]) - _batch_macro_f1(yt_s, pa[idx])

    ci_low = float(np.quantile(deltas, alpha / 2.0))
    ci_high = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    p_value = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "delta": observed,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": min(1.0, p_value),
    }
