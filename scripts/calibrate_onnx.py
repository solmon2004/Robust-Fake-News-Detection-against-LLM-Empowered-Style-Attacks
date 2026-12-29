"""Calibrate exported INT8 ONNX logits with temperature scaling and split conformal prediction.

Runs strictly on onnxruntime + numpy (zero torch import) so calibration matches serving logits.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from fakenews.data.datasets import read_jsonl
from fakenews.eval.calibration import (
    expected_calibration_error,
    fit_temperature,
    softmax_2class,
)
from fakenews.eval.conformal import (
    ALLOWED_CALIBRATION_SPLITS,
    evaluate_conformal_coverage,
    fit_split_conformal,
    sweep_conformal_alphas,
)
from fakenews.models.numpy_head import load_head_weights, score_article_ort


def chunk_ids_numpy(
    token_ids: Sequence[int],
    *,
    chunk_size: int = 384,
    stride: int = 256,
    max_chunks: int = 3,
    pad_id: int = 1,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.bool_]]:
    """Pure-NumPy mirror of split_into_overlapping_chunks (zero torch dependency)."""
    if chunk_size <= 0 or stride <= 0 or max_chunks <= 0:
        raise ValueError("chunk_size, stride, and max_chunks must be positive")
    chunks = np.full((max_chunks, chunk_size), pad_id, dtype=np.int64)
    tok_mask = np.zeros((max_chunks, chunk_size), dtype=np.int64)
    valid = np.zeros((max_chunks,), dtype=bool)
    n = len(token_ids)
    for idx in range(max_chunks):
        start = idx * stride
        if start >= n:
            break
        piece = token_ids[start : start + chunk_size]
        length = len(piece)
        chunks[idx, :length] = np.asarray(piece, dtype=np.int64)
        tok_mask[idx, :length] = 1
        valid[idx] = True
        if start + chunk_size >= n:
            break
    return chunks, tok_mask, valid


def split_val_temp_cal(
    val_rows: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split val 50/50 into disjoint val_temp and val_cal by (source, label)."""
    strata: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in val_rows:
        key = (str(row.get("source") or "default"), int(row["label"]))
        strata.setdefault(key, []).append(row)

    rng = np.random.default_rng(seed)
    val_temp: list[dict[str, Any]] = []
    val_cal: list[dict[str, Any]] = []
    for key in sorted(strata):
        items = list(strata[key])
        perm = rng.permutation(len(items))
        half = len(items) // 2
        for i in perm[:half]:
            val_temp.append(items[int(i)])
        for i in perm[half:]:
            val_cal.append(items[int(i)])
    return val_temp, val_cal


def _score_rows_ort(
    session: ort.InferenceSession,
    rows: Sequence[dict[str, Any]],
    tokenize_fn: Callable[[str], Sequence[int]],
    *,
    head_weights: dict[str, NDArray[np.float32]],
    pooling: str,
    chunk_size: int,
    stride: int,
    max_chunks: int,
    pad_id: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    logits_out: list[NDArray[np.float64]] = []
    labels_out: list[int] = []
    for row in rows:
        ids = list(tokenize_fn(str(row["text"])))
        if not ids:
            ids = [pad_id]
        ch, tm, vm = chunk_ids_numpy(
            ids, chunk_size=chunk_size, stride=stride, max_chunks=max_chunks, pad_id=pad_id
        )
        logits, _ = score_article_ort(session, head_weights, pooling, ch, tm, vm)
        logits_out.append(logits)
        labels_out.append(int(row["label"]))
    return np.stack(logits_out, axis=0), np.asarray(labels_out, dtype=np.int64)


def calibrate_exported_onnx(
    *,
    export_dir: Path,
    val_rows: Sequence[dict[str, Any]],
    tokenize_fn: Callable[[str], Sequence[int]],
    alpha: float = 0.10,
    seed: int = 42,
    val_a2_rows: Sequence[dict[str, Any]] = (),
    allow_pooled_val: bool = False,
    intra_threads: int = 1,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
) -> dict[str, Any]:
    """Fit T on val_temp and conformal q_hat on val_cal INT8 logits; update serving_meta.json."""
    meta_path = export_dir / "serving_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"serving_meta.json not found in {export_dir}")
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    model_path = export_dir / str(meta["int8_onnx"])
    if not model_path.is_file():
        raise FileNotFoundError(f"INT8 ONNX model not found: {model_path}")

    small_val_warning = len(val_rows) < 100
    if allow_pooled_val:
        val_temp = list(val_rows)
        val_cal_clean = list(val_rows)
        val_disjoint = False
    else:
        val_temp, val_cal_clean = split_val_temp_cal(val_rows, seed=seed)
        val_disjoint = True

    if not val_temp or not val_cal_clean:
        raise ValueError("Validation split is too small for disjoint val_temp / val_cal")

    # Validate extra calibration splits strictly BEFORE running ONNX inference.
    cal_split_names = ["val_clean"] * len(val_cal_clean)
    temp_ids = {str(r["article_id"]) for r in val_temp if "article_id" in r}
    for row in val_a2_rows:
        sname = str(row.get("split_name") or "val_a2")
        if sname not in ALLOWED_CALIBRATION_SPLITS:
            raise ValueError(
                "Conformal calibration allows only {'val_clean', 'val_a2'} splits "
                f"(never A1 test or A3 unseen generator); got ['{sname}']"
            )
        if val_disjoint and "article_id" in row and str(row["article_id"]) in temp_ids:
            raise ValueError(
                f"val_a2 row '{row['article_id']}' overlaps val_temp; splits must be disjoint"
            )
        cal_split_names.append(sname)

    head_path = export_dir / str(meta["head_weights"])
    if not head_path.is_file():
        raise FileNotFoundError(f"Head weights archive not found: {head_path}")
    head_weights = load_head_weights(head_path)
    pooling = str(meta["pooling"])

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    chunk_size = int(meta["chunk_size"])
    stride = int(meta["stride"])
    max_chunks = int(meta["max_chunks"])
    pad_id = int(meta["pad_id"])

    temp_logits, temp_labels = _score_rows_ort(
        session,
        val_temp,
        tokenize_fn,
        head_weights=head_weights,
        pooling=pooling,
        chunk_size=chunk_size,
        stride=stride,
        max_chunks=max_chunks,
        pad_id=pad_id,
    )
    temperature = fit_temperature(temp_logits, temp_labels)

    cal_rows = [*val_cal_clean, *val_a2_rows]
    cal_logits, cal_labels = _score_rows_ort(
        session,
        cal_rows,
        tokenize_fn,
        head_weights=head_weights,
        pooling=pooling,
        chunk_size=chunk_size,
        stride=stride,
        max_chunks=max_chunks,
        pad_id=pad_id,
    )
    probs_before = softmax_2class(cal_logits)
    probs_after = softmax_2class(cal_logits / temperature)
    ece_before = expected_calibration_error(cal_labels, probs_before[:, 1])
    ece_after = expected_calibration_error(cal_labels, probs_after[:, 1])

    q_hat = fit_split_conformal(probs_after, cal_labels, alpha=alpha, split_names=cal_split_names)
    cal_metrics = evaluate_conformal_coverage(probs_after, cal_labels, q_hat)
    sweep = sweep_conformal_alphas(probs_after, cal_labels, cal_split_names, alphas=alphas)

    meta.update(
        {
            "temperature": round(temperature, 6),
            "ece_before": round(ece_before, 6),
            "ece_after": round(ece_after, 6),
            "conformal_alpha": float(alpha),
            "conformal_q_hat": round(q_hat, 6),
            "val_temp_n": len(val_temp),
            "val_cal_n": len(cal_rows),
            "val_cal_a2_n": len(val_a2_rows),
            "val_disjoint": val_disjoint,
            "small_val_warning": small_val_warning,
            "conformal_cal_metrics": {k: round(v, 6) for k, v in cal_metrics.items()},
            "conformal_sweep": [{k: round(v, 6) for k, v in row.items()} for row in sweep],
        }
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate INT8 ONNX model and update manifest.")
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--datasets", default="lun,politifact")
    parser.add_argument("--val-a2-jsonl", type=Path, default=None)
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-pooled-val", action="store_true")
    parser.add_argument("--intra-threads", type=int, default=1)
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

    val_rows: list[dict[str, Any]] = []
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        val_rows.extend(read_jsonl(args.processed_dir / ds / "val.jsonl"))
    val_a2_rows = read_jsonl(args.val_a2_jsonl) if args.val_a2_jsonl else []

    updated = calibrate_exported_onnx(
        export_dir=args.export_dir,
        val_rows=val_rows,
        tokenize_fn=_tok_fn,
        alpha=args.alpha,
        seed=args.seed,
        val_a2_rows=val_a2_rows,
        allow_pooled_val=args.allow_pooled_val,
        intra_threads=args.intra_threads,
    )
    if updated.get("small_val_warning"):
        print("WARNING: len(val_rows) < 100; quantile steps may be coarse.")
    print(json.dumps(updated, indent=2))


if __name__ == "__main__":
    main()
