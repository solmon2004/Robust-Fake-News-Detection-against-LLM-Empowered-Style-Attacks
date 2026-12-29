"""Core classification and adversarial robustness metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob_fake: Sequence[float],
) -> dict[str, float]:
    """Return accuracy, macro-F1, and AUROC for binary veracity predictions."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    probs = np.asarray(y_prob_fake, dtype=np.float64)
    auroc = float(roc_auc_score(y_t, probs)) if len(np.unique(y_t)) == 2 else 0.0
    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "macro_f1": float(f1_score(y_t, y_p, average="macro")),
        "auroc": auroc,
    }


def compute_attack_success_rate(
    y_true: Sequence[int],
    y_pred_clean: Sequence[int],
    y_pred_adv: Sequence[int],
) -> float:
    """Share of originally correct predictions flipped incorrect by one attack."""
    if not (len(y_true) == len(y_pred_clean) == len(y_pred_adv)):
        raise ValueError("y_true, y_pred_clean, and y_pred_adv must have equal length")
    originally_correct = [
        i for i, (yt, yc) in enumerate(zip(y_true, y_pred_clean, strict=True)) if yt == yc
    ]
    if not originally_correct:
        return 0.0
    flipped = sum(1 for i in originally_correct if y_pred_adv[i] != y_true[i])
    return flipped / len(originally_correct)


def compute_union_asr(
    y_true: Sequence[int],
    y_pred_clean: Sequence[int],
    adv_preds_by_attack: Mapping[str, Sequence[int]],
) -> float:
    """Share of originally correct predictions flipped by at least one attack."""
    if not adv_preds_by_attack:
        return 0.0
    for name, preds in adv_preds_by_attack.items():
        if len(preds) != len(y_true):
            raise ValueError(f"Attack '{name}' predictions length mismatch")
    originally_correct = [
        i for i, (yt, yc) in enumerate(zip(y_true, y_pred_clean, strict=True)) if yt == yc
    ]
    if not originally_correct:
        return 0.0
    flipped_any = sum(
        1
        for i in originally_correct
        if any(preds[i] != y_true[i] for preds in adv_preds_by_attack.values())
    )
    return flipped_any / len(originally_correct)
