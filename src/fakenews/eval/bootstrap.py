"""Paired bootstrap confidence intervals using an isolated NumPy RNG."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score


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

    observed = float(f1_score(yt, pb, average="macro") - f1_score(yt, pa, average="macro"))
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_s = yt[idx]
        deltas[i] = float(
            f1_score(yt_s, pb[idx], average="macro") - f1_score(yt_s, pa[idx], average="macro")
        )

    ci_low = float(np.quantile(deltas, alpha / 2.0))
    ci_high = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    p_value = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "delta": observed,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": min(1.0, p_value),
    }
