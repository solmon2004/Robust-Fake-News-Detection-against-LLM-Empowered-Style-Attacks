"""Evaluate A6 Unicode confusable defense on PolitiFact and zero-shot OOD on Apache-2.0 LIAR2.

Strictly torch-free and transformers-free using the deployed INT8 ONNX + NumPy head artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from fakenews.attacks.noise import apply_surface_noise, normalize_confusables
from fakenews.data.datasets import read_jsonl
from fakenews.eval.calibration import expected_calibration_error, softmax_2class
from fakenews.eval.conformal import evaluate_conformal_coverage
from fakenews.eval.metrics import compute_classification_metrics
from fakenews.models.numpy_head import load_head_weights

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from calibrate_onnx import _score_rows_ort  # noqa: E402

# LIAR2 upstream labels: 0=pants-fire, 1=false, 2=barely-true, 3=half-true, 4=mostly-true, 5=true.
LIAR2_FAKE_LABELS = frozenset({0, 1})
LIAR2_REAL_LABELS = frozenset({4, 5})


def sample_liar2_binary(
    csv_path: Path, *, per_class: int = 100, seed: int = 42
) -> list[dict[str, Any]]:
    """Sample a balanced crisp binary subset (fake={0,1}, real={4,5}) from LIAR2 CSV."""
    fakes: list[dict[str, Any]] = []
    reals: list[dict[str, Any]] = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_lbl = int(row["label"])
            stmt = str(row["statement"]).strip()
            if not stmt:
                continue
            if raw_lbl in LIAR2_FAKE_LABELS:
                fakes.append({"id": row["id"], "text": stmt, "label": 1, "liar2_label": raw_lbl})
            elif raw_lbl in LIAR2_REAL_LABELS:
                reals.append({"id": row["id"], "text": stmt, "label": 0, "liar2_label": raw_lbl})

    rng = np.random.default_rng(seed)
    f_idx = rng.choice(len(fakes), size=min(per_class, len(fakes)), replace=False)
    r_idx = rng.choice(len(reals), size=min(per_class, len(reals)), replace=False)
    return [fakes[int(i)] for i in f_idx] + [reals[int(i)] for i in r_idx]


def _metrics_dict(
    logits: Any, labels: Any, *, temperature: float, q_hat: float
) -> dict[str, float]:
    probs = softmax_2class(logits / temperature)
    preds = [int(p) for p in probs.argmax(axis=1).tolist()]
    y_list = [int(y) for y in labels.tolist()]
    cls_m = compute_classification_metrics(y_list, preds, probs[:, 1].tolist())
    ece = expected_calibration_error(labels, probs[:, 1])
    conf = evaluate_conformal_coverage(probs, labels, q_hat)
    return {
        "accuracy": round(cls_m["accuracy"], 4),
        "macro_f1": round(cls_m["macro_f1"], 4),
        "auroc": round(cls_m["auroc"], 4),
        "ece": round(ece, 4),
        **{k: round(v, 4) for k, v in conf.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run A6 defense recovery and LIAR2 OOD eval.")
    parser.add_argument("--export-dir", type=Path, default=Path("models/unified_lun_pf"))
    parser.add_argument(
        "--politifact-test", type=Path, default=Path("data/processed/politifact/test.jsonl")
    )
    parser.add_argument("--liar2-csv", type=Path, default=Path("data/raw/liar2/test.csv"))
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--intra-op-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", type=Path, default=Path("models/unified_lun_pf/eval_out/batch_a_report.json")
    )
    args = parser.parse_args()

    meta = json.loads((args.export_dir / "serving_meta.json").read_text(encoding="utf-8"))
    head_weights = load_head_weights(args.export_dir / str(meta["head_weights"]))
    tok = Tokenizer.from_file(str(args.export_dir / "tokenizer.json"))

    def tok_fn(txt: str) -> list[int]:
        return list(tok.encode(txt).ids)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.intra_op_threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(args.export_dir / str(meta["int8_onnx"])),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    pooling = str(meta["pooling"])
    chunk_size = int(meta["chunk_size"])
    stride = int(meta["stride"])
    max_chunks = int(meta["max_chunks"])
    pad_id = int(meta["pad_id"])
    temperature = float(meta["temperature"])
    q_hat = float(meta["conformal_q_hat"])

    pf_clean = read_jsonl(args.politifact_test)
    pf_clean_norm = [{**r, "text": normalize_confusables(str(r["text"]))} for r in pf_clean]
    pf_a6_raw = [
        {**r, "text": apply_surface_noise(str(r["text"]), seed=args.seed + i)}
        for i, r in enumerate(pf_clean)
    ]
    pf_a6_defended = [{**r, "text": normalize_confusables(str(r["text"]))} for r in pf_a6_raw]

    a6_results: dict[str, dict[str, float]] = {}
    for name, rows in (
        ("clean_raw", pf_clean),
        ("clean_normalized", pf_clean_norm),
        ("a6_raw", pf_a6_raw),
        ("a6_normalized", pf_a6_defended),
    ):
        logits, labels = _score_rows_ort(
            session,
            rows,
            tok_fn,
            head_weights=head_weights,
            pooling=pooling,
            chunk_size=chunk_size,
            stride=stride,
            max_chunks=max_chunks,
            pad_id=pad_id,
        )
        a6_results[name] = _metrics_dict(logits, labels, temperature=temperature, q_hat=q_hat)

    liar_rows = sample_liar2_binary(args.liar2_csv, per_class=args.per_class, seed=args.seed)
    liar_logits, liar_labels = _score_rows_ort(
        session,
        liar_rows,
        tok_fn,
        head_weights=head_weights,
        pooling=pooling,
        chunk_size=chunk_size,
        stride=stride,
        max_chunks=max_chunks,
        pad_id=pad_id,
    )
    liar_metrics = _metrics_dict(liar_logits, liar_labels, temperature=temperature, q_hat=q_hat)

    report = {
        "politifact_a6_defense": {
            "n_test": len(pf_clean),
            "views": a6_results,
            "f1_recovery_pts": round(
                (a6_results["a6_normalized"]["macro_f1"] - a6_results["a6_raw"]["macro_f1"])
                * 100.0,
                2,
            ),
        },
        "liar2_zero_shot_ood": {
            "dataset": "chengxuphd/liar2",
            "license": "apache-2.0",
            "mapping": "fake={0:pants-fire,1:false}, real={4:mostly-true,5:true}, dropped={2,3}",
            "n_test_balanced": len(liar_rows),
            "metrics": liar_metrics,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
