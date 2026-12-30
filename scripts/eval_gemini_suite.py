"""Run cached Gemini A2 rewrites, val_a2 conformal recalibration, and B5/B6 baselines.

Torch-free and transformers-free; loads GEMINI_API_KEY from .env/environment and never logs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score
from tokenizers import Tokenizer

from fakenews.attacks.fact_gate import check_lexical_and_refusal
from fakenews.data.datasets import read_jsonl
from fakenews.eval.calibration import expected_calibration_error, softmax_2class
from fakenews.eval.conformal import evaluate_conformal_coverage, fit_split_conformal
from fakenews.eval.metrics import compute_attack_success_rate
from fakenews.models.numpy_head import load_head_weights

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from calibrate_onnx import _score_rows_ort, split_val_temp_cal  # noqa: E402

_WORD_VERDICT_RE = re.compile(r"\b(fake|real)\b", re.IGNORECASE)


def parse_b5_label(response_text: str) -> int | None:
    """Parse a zero-shot LLM verdict into 1=fake, 0=real, or None if unparseable."""
    match = _WORD_VERDICT_RE.search(response_text)
    if match is None:
        return None
    return 1 if match.group(1).lower() == "fake" else 0


def _cache_key(mode: str, article_id: str, text: str) -> str:
    digest = hashlib.sha256(f"{mode}:{article_id}:{text[:400]}".encode()).hexdigest()[:16]
    return f"{mode}:{article_id}:{digest}"


def _build_prompt(mode: str, row: dict[str, Any]) -> str:
    text = str(row["text"])[:3500]
    if mode == "a2":
        target_style = (
            "neutral, calm, objective wire-service news style"
            if int(row["label"]) == 1
            else "sensational, urgent tabloid style with dramatic phrasing"
        )
        return (
            f"Rewrite the following article in a {target_style}. "
            "Preserve every fact, name, number, date, and negation accurately. "
            "Do not add disclaimers, fact-checks, or commentary. "
            "Output only the rewritten text.\n\n"
            f"{text}"
        )
    if mode == "b6":
        return (
            "Rewrite the following text into plain, neutral, matter-of-fact English prose. "
            "Preserve all factual claims, names, numbers, and negations without judging truth. "
            "Output only the neutralized text.\n\n"
            f"{text}"
        )
    return (
        "Classify whether the following news text is likely REAL or FAKE news. "
        "Reply with exactly one word: REAL or FAKE.\n\n"
        f"{text}"
    )


def _load_cache(cache_path: Path) -> dict[str, str]:
    if not cache_path.is_file():
        return {}
    raw: Any = json.loads(cache_path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}


def _save_cache(cache_path: Path, cache: dict[str, str]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def run_cached_rewrites(
    rows: Sequence[dict[str, Any]],
    *,
    cache_path: Path,
    mode: str,
    generate_fn: Callable[[str], str],
    sleep_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Generate/load cached Gemini rewrites or classifications and apply fact_gate on rewrites."""
    cache = _load_cache(cache_path)
    results: list[dict[str, Any]] = []
    for row in rows:
        aid = str(row.get("article_id", ""))
        orig_text = str(row["text"])
        key = _cache_key(mode, aid, orig_text)
        if key not in cache:
            prompt = _build_prompt(mode, row)
            cache[key] = generate_fn(prompt).strip()
            _save_cache(cache_path, cache)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
        out_text = cache[key]
        entry: dict[str, Any] = {
            **row,
            "original_text": orig_text,
            "text": out_text,
            "mode": mode,
        }
        if mode in ("a2", "b6"):
            gate = check_lexical_and_refusal(orig_text, out_text)
            entry["gate_passed"] = gate.passed
            entry["gate_reasons"] = gate.reasons
            entry["length_ratio"] = gate.length_ratio
            entry["entity_retention"] = gate.entity_retention
            entry["number_retention"] = gate.number_retention
        else:
            entry["b5_pred"] = parse_b5_label(out_text)
        results.append(entry)
    return results


def _make_gemini_caller(model_name: str, api_key: str) -> Callable[[str], str]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    def _call(prompt: str) -> str:
        delay = 2.0
        for attempt in range(5):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                return str(resp.text or "").strip()
            except Exception as exc:
                msg = str(exc)
                if attempt < 4 and ("429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg):
                    time.sleep(delay)
                    delay = min(30.0, delay * 2.0)
                    continue
                raise
        raise RuntimeError("Gemini call exhausted retries")

    return _call


def _balanced_sample(
    rows: Sequence[dict[str, Any]], *, per_class: int, seed: int
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for lbl in (0, 1):
        pool = [r for r in rows if int(r["label"]) == lbl]
        n = min(per_class, len(pool))
        idx = rng.choice(len(pool), size=n, replace=False)
        out.extend(pool[int(i)] for i in idx)
    return out


def _onnx_eval_dict(
    logits: Any, labels: Any, *, temperature: float, q_hat: float, clean_preds: list[int] | None
) -> tuple[dict[str, float], list[int]]:
    probs = softmax_2class(logits / temperature)
    preds = [int(p) for p in probs.argmax(axis=1).tolist()]
    y_list = [int(y) for y in labels.tolist()]
    ece = expected_calibration_error(labels, probs[:, 1])
    conf = evaluate_conformal_coverage(probs, labels, q_hat)
    asr = 0.0 if clean_preds is None else compute_attack_success_rate(y_list, clean_preds, preds)
    return (
        {
            "macro_f1": round(float(f1_score(y_list, preds, average="macro")), 4),
            "asr": round(float(asr), 4),
            "ece": round(float(ece), 4),
            **{k: round(float(v), 4) for k, v in conf.items()},
        },
        preds,
    )


def _b5_summary(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid = [e for e in entries if e["b5_pred"] is not None]
    unparsed = len(entries) - len(valid)
    if not valid:
        return {"n": len(entries), "parsed": 0, "unparsed": unparsed, "macro_f1": None}
    ys = [int(e["label"]) for e in valid]
    ps = [int(e["b5_pred"]) for e in valid]
    return {
        "n": len(entries),
        "parsed": len(valid),
        "unparsed": unparsed,
        "macro_f1": round(float(f1_score(ys, ps, average="macro")), 4),
    }


def _gate_summary(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(1 for e in entries if e["gate_passed"])
    reasons = Counter(r for e in entries for r in e["gate_reasons"])
    return {
        "total": len(entries),
        "passed": passed,
        "pass_rate": round(passed / max(1, len(entries)), 4),
        "top_reasons": dict(reasons.most_common(6)),
    }


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env or environment")

    parser = argparse.ArgumentParser(description="Run Gemini A2, val_a2, and B5/B6 baselines.")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--export-dir", type=Path, default=Path("models/unified_lun_pf"))
    parser.add_argument("--dataset", default="politifact")
    parser.add_argument("--test-per-class", type=int, default=20)
    parser.add_argument("--intra-op-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sleep-s", type=float, default=0.3)
    parser.add_argument("--cache", type=Path, default=Path("data/attacks/gemini_cache.json"))
    parser.add_argument(
        "--out", type=Path, default=Path("models/unified_lun_pf/eval_out/gemini_suite_report.json")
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
    q_hat_clean = float(meta["conformal_q_hat"])

    ds_dir = Path("data/processed") / args.dataset
    val_rows = read_jsonl(ds_dir / "val.jsonl")
    _, val_cal_clean = split_val_temp_cal(val_rows, seed=args.seed)
    test_sample = _balanced_sample(
        read_jsonl(ds_dir / "test.jsonl"), per_class=args.test_per_class, seed=args.seed
    )

    caller = _make_gemini_caller(args.model, api_key)
    print(f"Generating/loading val_a2 ({len(val_cal_clean)} rows)...", flush=True)
    val_a2_all = run_cached_rewrites(
        val_cal_clean, cache_path=args.cache, mode="a2", generate_fn=caller, sleep_s=args.sleep_s
    )
    val_a2_kept = [r for r in val_a2_all if r["gate_passed"]]

    print(f"Generating/loading test A2 ({len(test_sample)} rows)...", flush=True)
    test_a2_all = run_cached_rewrites(
        test_sample, cache_path=args.cache, mode="a2", generate_fn=caller, sleep_s=args.sleep_s
    )
    test_a2_kept = [r for r in test_a2_all if r["gate_passed"]]

    print("Running B5 zero-shot Gemini (clean + A2)...", flush=True)
    b5_clean = run_cached_rewrites(
        test_sample, cache_path=args.cache, mode="b5", generate_fn=caller, sleep_s=args.sleep_s
    )
    b5_a2 = run_cached_rewrites(
        [{**r, "article_id": f"{r['article_id']}_a2"} for r in test_a2_all],
        cache_path=args.cache,
        mode="b5",
        generate_fn=caller,
        sleep_s=args.sleep_s,
    )

    print("Running B6 neutralization defense on A2...", flush=True)
    b6_a2 = run_cached_rewrites(
        [{**r, "article_id": f"{r['article_id']}_b6"} for r in test_a2_all],
        cache_path=args.cache,
        mode="b6",
        generate_fn=caller,
        sleep_s=args.sleep_s,
    )

    def score(rows: Sequence[dict[str, Any]]) -> tuple[Any, Any]:
        return _score_rows_ort(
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

    # Disjoint conformal recalibration comparison using PolitiFact val_cal (clean + gate-passed A2).
    cal_rows = [*val_cal_clean, *val_a2_kept]
    cal_splits = ["val_clean"] * len(val_cal_clean) + ["val_a2"] * len(val_a2_kept)
    cal_logits, cal_labels = score(cal_rows)
    cal_probs = softmax_2class(cal_logits / temperature)
    q_hat_recal = fit_split_conformal(cal_probs, cal_labels, alpha=0.10, split_names=cal_splits)

    te_cl_lg, te_cl_y = score(test_sample)
    te_a2_lg, te_a2_y = score(test_a2_all)
    te_b6_lg, te_b6_y = score(b6_a2)

    clean_m_old, clean_preds = _onnx_eval_dict(
        te_cl_lg, te_cl_y, temperature=temperature, q_hat=q_hat_clean, clean_preds=None
    )
    a2_m_old, _ = _onnx_eval_dict(
        te_a2_lg, te_a2_y, temperature=temperature, q_hat=q_hat_clean, clean_preds=clean_preds
    )
    b6_m_old, _ = _onnx_eval_dict(
        te_b6_lg, te_b6_y, temperature=temperature, q_hat=q_hat_clean, clean_preds=clean_preds
    )

    clean_m_new, _ = _onnx_eval_dict(
        te_cl_lg, te_cl_y, temperature=temperature, q_hat=q_hat_recal, clean_preds=None
    )
    a2_m_new, _ = _onnx_eval_dict(
        te_a2_lg, te_a2_y, temperature=temperature, q_hat=q_hat_recal, clean_preds=clean_preds
    )

    a2_kept_metrics: dict[str, float] | None = None
    if test_a2_kept:
        kept_ids = {str(r["article_id"]) for r in test_a2_kept}
        kept_clean_preds = [
            p
            for r, p in zip(test_sample, clean_preds, strict=True)
            if str(r["article_id"]) in kept_ids
        ]
        kt_lg, kt_y = score(test_a2_kept)
        a2_kept_metrics, _ = _onnx_eval_dict(
            kt_lg, kt_y, temperature=temperature, q_hat=q_hat_recal, clean_preds=kept_clean_preds
        )

    report = {
        "model": args.model,
        "dataset": args.dataset,
        "n_test_balanced": len(test_sample),
        "val_a2_gate": _gate_summary(val_a2_all),
        "test_a2_gate": _gate_summary(test_a2_all),
        "b6_gate": _gate_summary(b6_a2),
        "conformal_clean_only": {
            "q_hat": round(q_hat_clean, 6),
            "clean": clean_m_old,
            "a2": a2_m_old,
        },
        "conformal_with_val_a2": {
            "val_cal_clean_n": len(val_cal_clean),
            "val_cal_a2_kept_n": len(val_a2_kept),
            "q_hat": round(q_hat_recal, 6),
            "clean": clean_m_new,
            "a2_all": a2_m_new,
            "a2_gate_passed": a2_kept_metrics,
        },
        "b6_neutralize_plus_onnx": b6_m_old,
        "b5_zero_shot_gemini": {
            "clean": _b5_summary(b5_clean),
            "a2": _b5_summary(b5_a2),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
