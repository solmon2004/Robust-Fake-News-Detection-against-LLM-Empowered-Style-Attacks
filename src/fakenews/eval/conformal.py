"""Distribution-shift-aware Split Conformal Prediction for binary veracity."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

ALLOWED_CALIBRATION_SPLITS = frozenset({"val_clean", "val_a2"})


def _validate_calibration_splits(split_names: Sequence[str], n_samples: int) -> None:
    if len(split_names) != n_samples:
        raise ValueError("split_names length must match number of calibration samples")
    invalid = sorted({name for name in split_names if name not in ALLOWED_CALIBRATION_SPLITS})
    if invalid:
        raise ValueError(
            "Conformal calibration allows only {'val_clean', 'val_a2'} splits "
            f"(never A1 test or A3 unseen generator); got {invalid}"
        )


def fit_split_conformal(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    *,
    alpha: float,
    split_names: Sequence[str],
) -> float:
    """Compute finite-sample nonconformity quantile q_hat on val_clean + val_a2 only."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if probs.ndim != 2 or probs.shape[1] != 2:
        raise ValueError(f"Expected probs shape (N, 2), got {probs.shape}")
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    if probs.shape[0] != n or n == 0:
        raise ValueError("Calibration probs and labels must be non-empty with equal length")
    _validate_calibration_splits(split_names, n)

    scores = 1.0 - probs[np.arange(n), y]
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def predict_conformal_set(probs_row: NDArray[np.float64], q_hat: float) -> list[int]:
    """Return binary prediction set {c in {0, 1} : 1 - p_c <= q_hat}."""
    return [c for c in (0, 1) if float(1.0 - probs_row[c]) <= q_hat]


def verdict_from_set(pred_set: Sequence[int]) -> str:
    """Map conformal prediction set to 'real', 'fake', or 'needs_review'."""
    if list(pred_set) == [0]:
        return "real"
    if list(pred_set) == [1]:
        return "fake"
    return "needs_review"


def evaluate_conformal_coverage(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    q_hat: float,
) -> dict[str, float]:
    """Report empirical coverage, empty/ambiguous abstention rates, and selective error."""
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    covered = 0
    empty = 0
    ambiguous = 0
    accepted = 0
    accepted_errors = 0
    for i in range(n):
        pset = predict_conformal_set(probs[i], q_hat)
        yi = int(y[i])
        if yi in pset:
            covered += 1
        if len(pset) == 1:
            accepted += 1
            if pset[0] != yi:
                accepted_errors += 1
        elif len(pset) == 0:
            empty += 1
        else:
            ambiguous += 1
    return {
        "coverage": covered / n,
        "empty_rate": empty / n,
        "ambiguous_rate": ambiguous / n,
        "abstention_rate": (empty + ambiguous) / n,
        "selective_error_rate": (accepted_errors / accepted) if accepted else 0.0,
    }


def sweep_conformal_alphas(
    probs: NDArray[np.float64],
    labels: NDArray[np.int64],
    split_names: Sequence[str],
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
) -> list[dict[str, float]]:
    """Sweep target error levels alpha to build the risk-coverage table."""
    rows: list[dict[str, float]] = []
    for alpha in alphas:
        q_hat = fit_split_conformal(probs, labels, alpha=alpha, split_names=split_names)
        stats = evaluate_conformal_coverage(probs, labels, q_hat)
        rows.append({"alpha": float(alpha), "q_hat": q_hat, **stats})
    return rows
