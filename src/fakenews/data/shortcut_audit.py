"""Style-only shortcut probe quantifying surface leakage before vs. after cleaning."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def extract_style_features(text: str) -> list[float]:
    """Return 6 surface-style features: length, !, ?, upper ratio, quotes, digits."""
    n_chars = max(1, len(text))
    n_words = max(1, len(text.split()))
    n_alpha = max(1, sum(1 for ch in text if ch.isalpha()))
    return [
        float(n_words),
        text.count("!") / n_chars,
        text.count("?") / n_chars,
        sum(1 for ch in text if ch.isupper()) / n_alpha,
        (text.count('"') + text.count("'")) / n_chars,
        sum(1 for ch in text if ch.isdigit()) / n_chars,
    ]


def run_shortcut_probe(
    texts: list[str],
    labels: list[int],
    seed: int = 42,
    n_splits: int = 5,
) -> dict[str, float]:
    """Cross-validate a style-only logistic regression probe on surface features."""
    x = np.asarray([extract_style_features(t) for t in texts], dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    preds = np.zeros_like(y)
    probs = np.zeros(len(y), dtype=np.float64)
    for train_idx, val_idx in skf.split(x, y):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[train_idx])
        x_va = scaler.transform(x[val_idx])
        clf = LogisticRegression(random_state=seed, max_iter=500)
        clf.fit(x_tr, y[train_idx])
        preds[val_idx] = clf.predict(x_va)
        probs[val_idx] = clf.predict_proba(x_va)[:, 1]

    return {
        "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "auroc": round(float(roc_auc_score(y, probs)), 4),
    }
