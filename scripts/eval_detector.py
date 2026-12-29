"""Evaluate exported INT8 ONNX model vs. B0 across clean, A1 (A-D), A5 dilution, and A6 noise.

Strictly torch-free and runs batch_size=1 so dynamic-INT8 logits match calibration/serving exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fakenews.attacks.dilution import apply_dilution_attack
from fakenews.attacks.noise import apply_surface_noise
from fakenews.data.cleaning import clean_article
from fakenews.data.datasets import load_sheepdog_articles, read_jsonl
from fakenews.eval.bootstrap import paired_bootstrap_f1_ci
from fakenews.eval.calibration import expected_calibration_error, softmax_2class
from fakenews.eval.conformal import evaluate_conformal_coverage
from fakenews.eval.metrics import (
    compute_attack_success_rate,
    compute_classification_metrics,
    compute_union_asr,
)
from fakenews.models.numpy_head import load_head_weights

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from calibrate_onnx import _score_rows_ort  # noqa: E402

ADV_SETS = ("A", "B", "C", "D")


def _assert_aligned(
    clean_rows: Sequence[dict[str, Any]], adv_rows: Sequence[dict[str, Any]], view: str
) -> None:
    if len(clean_rows) != len(adv_rows):
        raise ValueError(f"Row count mismatch between clean and {view}")
    for c, a in zip(clean_rows, adv_rows, strict=True):
        if c["article_id"] != a["article_id"] or int(c["label"]) != int(a["label"]):
            raise ValueError(
                f"Alignment mismatch in {view}: {c['article_id']} vs {a['article_id']}"
            )


def _score_view_metrics(
    logits: Any,
    labels: Any,
    clean_preds: list[int],
    *,
    temperature: float,
    q_hat: float,
    is_clean: bool,
) -> tuple[dict[str, float], list[int]]:
    probs = softmax_2class(logits / temperature)
    preds = [int(p) for p in probs.argmax(axis=1).tolist()]
    y_list = [int(y) for y in labels.tolist()]

    cls_m = compute_classification_metrics(y_list, preds, probs[:, 1].tolist())
    ece = expected_calibration_error(labels, probs[:, 1])
    conf = evaluate_conformal_coverage(probs, labels, q_hat)
    asr = 0.0 if is_clean else compute_attack_success_rate(y_list, clean_preds, preds)

    real_n = sum(1 for y in y_list if y == 0)
    fake_n = sum(1 for y in y_list if y == 1)
    fp = sum(1 for y, p in zip(y_list, preds, strict=True) if y == 0 and p == 1)
    tp = sum(1 for y, p in zip(y_list, preds, strict=True) if y == 1 and p == 1)

    metrics: dict[str, float] = {
        "accuracy": round(cls_m["accuracy"], 4),
        "macro_f1": round(cls_m["macro_f1"], 4),
        "auroc": round(cls_m["auroc"], 4),
        "asr": round(asr, 4),
        "ece": round(ece, 4),
        "clean_real_fpr": round((fp / real_n) if real_n else 0.0, 4),
        "fake_recall": round((tp / fake_n) if fake_n else 0.0, 4),
        **{k: round(v, 4) for k, v in conf.items()},
    }
    return metrics, preds


def _fit_b0(
    train_rows: Sequence[dict[str, Any]], seed: int
) -> tuple[TfidfVectorizer, LogisticRegression]:
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)
    x_tr = vec.fit_transform([str(r["text"]) for r in train_rows])
    y_tr = [int(r["label"]) for r in train_rows]
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(x_tr, y_tr)
    return vec, clf


def _eval_one_dataset(
    *,
    dataset: str,
    session: ort.InferenceSession,
    head_weights: Any,
    meta: dict[str, Any],
    processed_dir: Path,
    tokenize_fn: Callable[[str], Sequence[int]],
    bootstrap_resamples: int,
    seed: int,
    raw_dir: Path | None,
) -> dict[str, Any]:
    ds_dir = processed_dir / dataset
    train_rows = read_jsonl(ds_dir / "train.jsonl")
    clean_rows = read_jsonl(ds_dir / "test.jsonl")

    views: dict[str, list[dict[str, Any]]] = {"clean": clean_rows}
    for adv in ADV_SETS:
        adv_rows = read_jsonl(ds_dir / f"test_adv_{adv}.jsonl")
        _assert_aligned(clean_rows, adv_rows, f"adv_{adv}")
        views[f"adv_{adv}"] = adv_rows

    views["a5_dilution"] = [
        {**r, "text": apply_dilution_attack(str(r["text"]), min_filler_words=520)}
        for r in clean_rows
    ]
    views["a6_noise"] = [
        {**r, "text": apply_surface_noise(str(r["text"]), seed=seed + i)}
        for i, r in enumerate(clean_rows)
    ]

    pooling = str(meta["pooling"])
    temperature = float(meta["temperature"])
    q_hat = float(meta["conformal_q_hat"])
    chunk_size = int(meta["chunk_size"])
    stride = int(meta["stride"])
    max_chunks = int(meta["max_chunks"])
    pad_id = int(meta["pad_id"])

    vec, clf = _fit_b0(train_rows, seed=seed)

    onnx_views: dict[str, dict[str, float]] = {}
    b0_views: dict[str, dict[str, float]] = {}
    ci_vs_b0: dict[str, dict[str, float]] = {}
    onnx_preds_map: dict[str, list[int]] = {}
    y_true = [int(r["label"]) for r in clean_rows]

    clean_onnx_preds: list[int] = []
    clean_b0_preds: list[int] = []

    for vname, rows in views.items():
        is_clean = vname == "clean"
        logits, labels = _score_rows_ort(
            session,
            rows,
            tokenize_fn,
            head_weights=head_weights,
            pooling=pooling,
            chunk_size=chunk_size,
            stride=stride,
            max_chunks=max_chunks,
            pad_id=pad_id,
        )
        m_onnx, p_onnx = _score_view_metrics(
            logits,
            labels,
            clean_onnx_preds,
            temperature=temperature,
            q_hat=q_hat,
            is_clean=is_clean,
        )
        if is_clean:
            clean_onnx_preds = p_onnx
        onnx_views[vname] = m_onnx
        onnx_preds_map[vname] = p_onnx

        x_v = vec.transform([str(r["text"]) for r in rows])
        b0_probs = clf.predict_proba(x_v)[:, 1].tolist()
        b0_preds = [int(p >= 0.5) for p in b0_probs]
        if is_clean:
            clean_b0_preds = b0_preds
        b0_cls = compute_classification_metrics(y_true, b0_preds, b0_probs)
        b0_asr = 0.0 if is_clean else compute_attack_success_rate(y_true, clean_b0_preds, b0_preds)
        b0_views[vname] = {
            "accuracy": round(b0_cls["accuracy"], 4),
            "macro_f1": round(b0_cls["macro_f1"], 4),
            "auroc": round(b0_cls["auroc"], 4),
            "asr": round(b0_asr, 4),
        }

        ci = paired_bootstrap_f1_ci(
            y_true,
            b0_preds,
            p_onnx,
            n_resamples=bootstrap_resamples,
            seed=seed,
        )
        ci_vs_b0[vname] = {k: round(v, 4) for k, v in ci.items()}

    a1_keys = [f"adv_{a}" for a in ADV_SETS]
    a1_preds = {k: onnx_preds_map[k] for k in a1_keys}
    all_adv_preds = {k: onnx_preds_map[k] for k in views if k != "clean"}
    clean_f1 = onnx_views["clean"]["macro_f1"]
    a1_min_f1 = min(onnx_views[k]["macro_f1"] for k in a1_keys)

    result: dict[str, Any] = {
        "n_train": len(train_rows),
        "n_test_deduped": len(clean_rows),
        "onnx_views": onnx_views,
        "b0_views": b0_views,
        "paired_bootstrap_vs_b0": ci_vs_b0,
        "a1_max_drop": round(clean_f1 - a1_min_f1, 4),
        "a1_uasr": round(compute_union_asr(y_true, clean_onnx_preds, a1_preds), 4),
        "all_attacks_uasr": round(compute_union_asr(y_true, clean_onnx_preds, all_adv_preds), 4),
    }

    if raw_dir is not None:
        raw_bundle = load_sheepdog_articles(raw_dir, dataset, adv_set="A")
        raw_rows = [
            {"text": clean_article(t), "label": y}
            for t, y in zip(raw_bundle.x_test, raw_bundle.y_test, strict=True)
        ]
        raw_logits, raw_labels = _score_rows_ort(
            session,
            raw_rows,
            tokenize_fn,
            head_weights=head_weights,
            pooling=pooling,
            chunk_size=chunk_size,
            stride=stride,
            max_chunks=max_chunks,
            pad_id=pad_id,
        )
        raw_m, _ = _score_view_metrics(
            raw_logits, raw_labels, [], temperature=temperature, q_hat=q_hat, is_clean=True
        )
        result["raw_upstream_clean_eval"] = {"n_test_raw": len(raw_rows), **raw_m}

    return result


def render_summary_markdown(report: dict[str, Any]) -> str:
    """Format eval_report.json into a clean copy-ready Markdown benchmark table."""
    lines = [
        "# Evaluation Summary (INT8 ONNX vs. B0 TF-IDF)",
        "",
        f"- **Model:** `{report['int8_onnx']}` · `T={report['temperature']}` · "
        f"`alpha={report['conformal_alpha']}` · `q_hat={report['conformal_q_hat']}`",
        "",
    ]
    for ds, payload in report["datasets"].items():
        lines.extend(
            [
                f"## {ds} (`n_test={payload['n_test_deduped']}`)",
                "",
                "| View | ONNX F1 | B0 F1 | Δ F1 (95% CI) | ASR | ECE | Cov | Abstain | Sel. Err |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for vname, ov in payload["onnx_views"].items():
            bv = payload["b0_views"][vname]
            ci = payload["paired_bootstrap_vs_b0"][vname]
            label = "A5 Dilution" if vname == "a5_dilution" else vname
            lines.append(
                f"| {label} | {ov['macro_f1']:.4f} | {bv['macro_f1']:.4f} | "
                f"{ci['delta']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] | "
                f"{ov['asr']:.4f} | {ov['ece']:.4f} | {ov['coverage']:.4f} | "
                f"{ov['abstention_rate']:.4f} | {ov['selective_error_rate']:.4f} |"
            )
        cl = payload["onnx_views"]["clean"]
        a5 = payload["onnx_views"]["a5_dilution"]
        lines.extend(
            [
                "",
                f"- **A1 Max Drop:** `{payload['a1_max_drop']:.4f}` · "
                f"**A1 UASR:** `{payload['a1_uasr']:.4f}` · "
                f"**All-Attack UASR:** `{payload['all_attacks_uasr']:.4f}`",
                f"- **Clean Real FPR:** `{cl['clean_real_fpr']:.4f}` · "
                f"**A5 Dilution Fake Recall:** `{a5['fake_recall']:.4f}`",
                "",
            ]
        )
    return "\n".join(lines)


def evaluate_datasets(
    *,
    export_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    datasets: Sequence[str],
    tokenize_fn: Callable[[str], Sequence[int]],
    intra_op_threads: int = 2,
    bootstrap_resamples: int = 1000,
    seed: int = 42,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate exported INT8 ONNX incrementally per dataset, persisting JSON + Markdown."""
    meta = json.loads((export_dir / "serving_meta.json").read_text(encoding="utf-8"))
    if meta.get("temperature") is None or meta.get("conformal_q_hat") is None:
        raise ValueError("serving_meta.json must be calibrated before running eval_detector.py")
    model_path = export_dir / str(meta["int8_onnx"])
    if not model_path.is_file():
        raise FileNotFoundError(f"INT8 ONNX model not found: {model_path}")

    head_path = export_dir / str(meta["head_weights"])
    if not head_path.is_file():
        raise FileNotFoundError(f"Head weights archive not found: {head_path}")
    head_weights = load_head_weights(head_path)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "eval_report.json"
    summary_path = output_dir / "eval_summary.md"

    report: dict[str, Any]
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {
            "int8_onnx": meta["int8_onnx"],
            "temperature": meta["temperature"],
            "conformal_alpha": meta["conformal_alpha"],
            "conformal_q_hat": meta["conformal_q_hat"],
            "batch_size": 1,
            "intra_op_threads": intra_op_threads,
            "datasets": {},
        }

    for ds in datasets:
        report["datasets"][ds] = _eval_one_dataset(
            dataset=ds,
            session=session,
            head_weights=head_weights,
            meta=meta,
            processed_dir=processed_dir,
            tokenize_fn=tokenize_fn,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
            raw_dir=raw_dir,
        )
        # Persist incrementally after each dataset finishes.
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary_path.write_text(render_summary_markdown(report), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate INT8 ONNX model across A1/A5/A6 vs. B0.")
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--datasets", default="politifact,lun,gossipcop")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--intra-op-threads", type=int, default=2)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta_raw = json.loads((args.export_dir / "serving_meta.json").read_text(encoding="utf-8"))
    if args.tokenizer_json is not None:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(args.tokenizer_json))

        def _tok_fn(text: str) -> list[int]:
            return list(tok.encode(text).ids)
    else:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(meta_raw["backbone"]))

        def _tok_fn(text: str) -> list[int]:
            return list(hf_tok.encode(text, add_special_tokens=True, truncation=False))

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    report = evaluate_datasets(
        export_dir=args.export_dir,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        datasets=ds_list,
        tokenize_fn=_tok_fn,
        intra_op_threads=args.intra_op_threads,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        raw_dir=args.raw_dir,
    )
    print(render_summary_markdown(report))


if __name__ == "__main__":
    main()
