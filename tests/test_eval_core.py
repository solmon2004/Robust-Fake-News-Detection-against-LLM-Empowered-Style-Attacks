import numpy as np
import pytest

from fakenews.eval.bootstrap import paired_bootstrap_f1_ci
from fakenews.eval.calibration import expected_calibration_error, fit_temperature, softmax_2class
from fakenews.eval.conformal import (
    evaluate_conformal_coverage,
    fit_split_conformal,
    predict_conformal_set,
    sweep_conformal_alphas,
    verdict_from_set,
)
from fakenews.eval.metrics import (
    compute_attack_success_rate,
    compute_classification_metrics,
    compute_union_asr,
)


def test_classification_metrics_and_asr_and_union_asr() -> None:
    y_true = [0, 0, 1, 1]
    y_clean = [0, 0, 1, 0]  # 3/4 correct (indices 0, 1, 2)
    y_prob = [0.1, 0.2, 0.9, 0.4]
    cls_m = compute_classification_metrics(y_true, y_clean, y_prob)
    assert cls_m["accuracy"] == pytest.approx(0.75)
    assert 0.7 < cls_m["macro_f1"] < 0.8
    assert cls_m["auroc"] == pytest.approx(1.0)

    # Index 0 flips under A, index 2 flips under B -> ASR_A=1/3, ASR_B=1/3, UASR=2/3
    adv_a = [1, 0, 1, 0]
    adv_b = [0, 0, 0, 0]
    assert compute_attack_success_rate(y_true, y_clean, adv_a) == pytest.approx(1 / 3)
    assert compute_attack_success_rate(y_true, y_clean, adv_b) == pytest.approx(1 / 3)
    assert compute_union_asr(y_true, y_clean, {"A": adv_a, "B": adv_b}) == pytest.approx(2 / 3)
    assert compute_attack_success_rate([0, 1], [1, 0], [0, 1]) == 0.0


def test_paired_bootstrap_f1_ci_is_deterministic_and_detects_gain() -> None:
    y_true = [0] * 30 + [1] * 30
    pred_weak = [0] * 20 + [1] * 10 + [0] * 10 + [1] * 20
    pred_strong = list(y_true)
    res_a = paired_bootstrap_f1_ci(y_true, pred_weak, pred_strong, n_resamples=400, seed=42)
    res_b = paired_bootstrap_f1_ci(y_true, pred_weak, pred_strong, n_resamples=400, seed=42)
    assert res_a == res_b
    assert res_a["delta"] > 0.3
    assert res_a["ci_low"] > 0.0
    assert res_a["ci_high"] >= res_a["delta"]


def test_temperature_scaling_reduces_ece_on_overconfident_logits() -> None:
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, size=200)
    # Deliberately overconfident logits: scale 4.0 gives sharp wrong probabilities ~20% of time
    raw_signal = np.where(y_true == 1, 1.0, -1.0) + rng.normal(0.0, 1.1, size=200)
    logits = np.stack([-2.5 * raw_signal, 2.5 * raw_signal], axis=1)
    probs_before = softmax_2class(logits)[:, 1]
    ece_before = expected_calibration_error(y_true, probs_before, n_bins=10)

    temp = fit_temperature(logits, y_true)
    probs_after = softmax_2class(logits / temp)[:, 1]
    ece_after = expected_calibration_error(y_true, probs_after, n_bins=10)

    assert temp > 1.0
    assert ece_after < ece_before


def test_split_conformal_rejects_test_or_unseen_generator_calibration_splits() -> None:
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([0, 1])
    for forbidden in ("test", "a1", "adv_A", "a3", "qwen"):
        with pytest.raises(ValueError, match="val_clean"):
            fit_split_conformal(probs, labels, alpha=0.1, split_names=["val_clean", forbidden])


def test_split_conformal_prediction_sets_sweep_and_separate_coverage() -> None:
    rng = np.random.default_rng(123)
    labels = rng.integers(0, 2, size=120)
    p_true = np.clip(rng.normal(0.85, 0.14, size=120), 0.1, 0.99)
    probs = np.zeros((120, 2), dtype=np.float64)
    probs[np.arange(120), labels] = p_true
    probs[np.arange(120), 1 - labels] = 1.0 - p_true
    splits = ["val_clean"] * 60 + ["val_a2"] * 60

    q_hat = fit_split_conformal(probs, labels, alpha=0.10, split_names=splits)
    assert 0.0 <= q_hat <= 1.0
    assert predict_conformal_set(np.array([0.97, 0.03]), q_hat) == [0]
    assert verdict_from_set([0]) == "real"
    assert verdict_from_set([1]) == "fake"
    assert verdict_from_set([0, 1]) == "needs_review"

    sweep = sweep_conformal_alphas(probs, labels, splits, alphas=(0.05, 0.10, 0.15, 0.20))
    assert [row["alpha"] for row in sweep] == [0.05, 0.10, 0.15, 0.20]
    assert sweep[0]["q_hat"] >= sweep[-1]["q_hat"]
    assert sweep[0]["coverage"] >= sweep[-1]["coverage"]
    for row in sweep:
        assert row["coverage"] >= 1.0 - row["alpha"]
        assert row["abstention_rate"] == pytest.approx(row["empty_rate"] + row["ambiguous_rate"])

    clean_eval = evaluate_conformal_coverage(probs, labels, q_hat)
    assert clean_eval["coverage"] >= 0.90
    shifted_probs = np.column_stack([probs[:, 1], probs[:, 0]])
    attacked_eval = evaluate_conformal_coverage(shifted_probs, labels, q_hat)
    assert attacked_eval["coverage"] < clean_eval["coverage"]


def test_split_conformal_uses_exact_k_minus_1_rank_and_returns_one_when_k_gt_n() -> None:
    # Scores s_i = 1 - p_true = [0.00, 0.05, 0.10, ..., 0.45] (n = 10)
    s = np.linspace(0.0, 0.45, 10)
    probs = np.column_stack([1.0 - s, s])
    labels = np.zeros(10, dtype=np.int64)
    splits = ["val_clean"] * 10
    # alpha=0.20 -> k = ceil(11 * 0.8) = 9 -> exact order stat s[8] = 0.40 (not 0.45)
    assert fit_split_conformal(probs, labels, alpha=0.20, split_names=splits) == pytest.approx(0.40)
    # alpha=0.05 -> k = ceil(11 * 0.95) = 11 > 10 -> returns 1.0 ceiling (not max(s)=0.45)
    assert fit_split_conformal(probs, labels, alpha=0.05, split_names=splits) == 1.0


def test_vectorized_macro_f1_matches_sklearn_exact_and_runs_1000_resamples_fast() -> None:
    import time

    from sklearn.metrics import f1_score

    from fakenews.eval.bootstrap import _batch_macro_f1

    edge_cases = [
        ([0, 0, 1, 1], [0, 0, 1, 0]),
        ([0, 0, 0, 0], [0, 0, 0, 0]),  # zero positives in y_true and pred
        ([1, 1, 1, 1], [0, 0, 0, 0]),  # zero true positives for both classes
        ([0, 1, 0, 1], [1, 1, 1, 1]),  # class 0 has zero predicted positives
        ([0, 1, 0, 1], [0, 0, 0, 0]),  # class 1 has zero predicted positives
    ]
    for yt, yp in edge_cases:
        y_arr = np.array([yt], dtype=np.int64)
        p_arr = np.array([yp], dtype=np.int64)
        got = float(_batch_macro_f1(y_arr, p_arr)[0])
        exp = float(f1_score(yt, yp, average="macro", zero_division=0))
        assert abs(got - exp) < 1e-12

    rng = np.random.default_rng(7)
    yt_big = rng.integers(0, 2, size=500).tolist()
    pa_big = rng.integers(0, 2, size=500).tolist()
    pb_big = rng.integers(0, 2, size=500).tolist()
    t0 = time.perf_counter()
    res = paired_bootstrap_f1_ci(yt_big, pa_big, pb_big, n_resamples=1000, seed=42)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert res["ci_low"] <= res["delta"] <= res["ci_high"]
