"""Export inference-only ONNX FP32 + INT8 models with parity, drift, latency, and RSS checks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import Tensor, nn

from fakenews.eval.calibration import softmax_2class

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_detector import HFEncoder, RobustChunkDetector  # noqa: E402


class InferenceChunkDetector(nn.Module):
    """Serving-only wrapper: encoder + chunk aggregator + veracity logits (no GRL/attr/style)."""

    def __init__(self, detector: RobustChunkDetector) -> None:
        super().__init__()
        self.encoder = detector.encoder
        self.aggregator = detector.aggregator
        self.veracity_head = detector.veracity_head

    def forward(
        self, chunks: Tensor, token_mask: Tensor, valid_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        bsz, n_chunks, seq_len = chunks.shape
        flat_ids = chunks.reshape(bsz * n_chunks, seq_len)
        flat_mask = token_mask.reshape(bsz * n_chunks, seq_len)
        flat_emb = self.encoder(flat_ids, flat_mask)
        chunk_emb = flat_emb.reshape(bsz, n_chunks, -1)
        pooled, weights = self.aggregator(chunk_emb, valid_mask)
        logits: Tensor = self.veracity_head(pooled)
        return logits, weights


def _rss_mb() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def _ort_session(onnx_path: Path, intra_threads: int = 2) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _run_ort(
    session: ort.InferenceSession,
    chunks: np.ndarray[Any, Any],
    token_mask: np.ndarray[Any, Any],
    valid_mask: np.ndarray[Any, Any],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    outs = session.run(
        None,
        {
            "chunks": chunks.astype(np.int64),
            "token_mask": token_mask.astype(np.int64),
            "valid_mask": valid_mask.astype(bool),
        },
    )
    return np.asarray(outs[0], dtype=np.float64), np.asarray(outs[1], dtype=np.float64)


def export_and_quantize(
    detector: RobustChunkDetector,
    *,
    output_dir: Path,
    source_checkpoint: str,
    backbone: str,
    pooling: str,
    chunk_size: int = 384,
    stride: int = 256,
    max_chunks: int = 3,
    pad_id: int = 1,
    vocab_size: int = 50265,
    max_parity_diff: float = 1e-4,
    max_rss_mb: float | None = None,
    intra_threads: int = 2,
    bench_runs: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Export inference-only FP32 + dynamic INT8 ONNX, verify parity/drift/RSS, write manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "model_fp32.onnx"
    int8_path = output_dir / "model_int8.onnx"
    meta_path = output_dir / "serving_meta.json"

    detector.eval()
    infer_model = InferenceChunkDetector(detector).eval().cpu()

    torch.manual_seed(seed)
    seq_len = min(chunk_size, 32) if vocab_size <= 512 else chunk_size
    dummy_chunks = torch.randint(2, max(3, vocab_size - 1), (2, max_chunks, seq_len))
    dummy_tok_mask = torch.ones((2, max_chunks, seq_len), dtype=torch.long)
    dummy_tok_mask[1, max_chunks - 1 :, :] = 0
    dummy_valid = torch.ones((2, max_chunks), dtype=torch.bool)
    if max_chunks > 1:
        dummy_valid[1, max_chunks - 1 :] = False

    export_kwargs: dict[str, Any] = {
        "input_names": ["chunks", "token_mask", "valid_mask"],
        "output_names": ["logits", "chunk_weights"],
        "dynamic_axes": {
            "chunks": {0: "batch", 1: "num_chunks", 2: "seq_len"},
            "token_mask": {0: "batch", 1: "num_chunks", 2: "seq_len"},
            "valid_mask": {0: "batch", 1: "num_chunks"},
            "logits": {0: "batch"},
            "chunk_weights": {0: "batch", 1: "num_chunks"},
        },
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(
            infer_model,
            (dummy_chunks, dummy_tok_mask, dummy_valid),
            str(fp32_path),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            infer_model,
            (dummy_chunks, dummy_tok_mask, dummy_valid),
            str(fp32_path),
            **export_kwargs,
        )

    onnx.checker.check_model(str(fp32_path))

    # Build deterministic probe inputs covering dynamic batch and chunk counts.
    probes: list[tuple[Tensor, Tensor, Tensor]] = [
        (dummy_chunks, dummy_tok_mask, dummy_valid),
        (
            torch.randint(2, max(3, vocab_size - 1), (1, max(1, max_chunks - 1), seq_len)),
            torch.ones((1, max(1, max_chunks - 1), seq_len), dtype=torch.long),
            torch.ones((1, max(1, max_chunks - 1)), dtype=torch.bool),
        ),
    ]

    fp32_sess = _ort_session(fp32_path, intra_threads=intra_threads)
    max_diff = 0.0
    fp32_probs_list: list[np.ndarray[Any, Any]] = []
    with torch.no_grad():
        for ch, tm, vm in probes:
            pt_logits, pt_w = infer_model(ch, tm, vm)
            ort_logits, ort_w = _run_ort(fp32_sess, ch.numpy(), tm.numpy(), vm.numpy())
            logit_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
            w_diff = float(np.max(np.abs(pt_w.numpy() - ort_w)))
            max_diff = max(max_diff, logit_diff, w_diff)
            fp32_probs_list.append(softmax_2class(ort_logits))

    if max_diff >= max_parity_diff:
        raise AssertionError(
            f"FP32 PyTorch vs ONNX parity failed: max_abs_diff={max_diff:.3e} >= {max_parity_diff}"
        )

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    rss_before = _rss_mb()
    int8_sess = _ort_session(int8_path, intra_threads=intra_threads)
    rss_after_load = _rss_mb()

    agree = 0
    total = 0
    max_prob_drift = 0.0
    for (ch, tm, vm), fp_probs in zip(probes, fp32_probs_list, strict=True):
        q_logits, _ = _run_ort(int8_sess, ch.numpy(), tm.numpy(), vm.numpy())
        q_probs = softmax_2class(q_logits)
        agree += int(np.sum(fp_probs.argmax(axis=1) == q_probs.argmax(axis=1)))
        total += int(fp_probs.shape[0])
        max_prob_drift = max(max_prob_drift, float(np.max(np.abs(fp_probs - q_probs))))

    latencies_ms: list[float] = []
    p_ch, p_tm, p_vm = dummy_chunks.numpy(), dummy_tok_mask.numpy(), dummy_valid.numpy()
    for _ in range(max(1, bench_runs)):
        t0 = time.perf_counter()
        _run_ort(int8_sess, p_ch, p_tm, p_vm)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    rss_peak = max(rss_before, rss_after_load, _rss_mb())

    if max_rss_mb is not None and rss_peak > max_rss_mb:
        raise RuntimeError(f"INT8 serving RSS {rss_peak:.1f} MB exceeded cap {max_rss_mb:.1f} MB")

    manifest: dict[str, Any] = {
        "source_checkpoint": source_checkpoint,
        "backbone": backbone,
        "pooling": pooling,
        "chunk_size": chunk_size,
        "stride": stride,
        "max_chunks": max_chunks,
        "pad_id": pad_id,
        "fp32_onnx": fp32_path.name,
        "int8_onnx": int8_path.name,
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3),
        "int8_size_mb": round(int8_path.stat().st_size / (1024.0 * 1024.0), 3),
        "parity_max_abs_diff": round(max_diff, 8),
        "int8_class_agreement": round(agree / max(1, total), 4),
        "int8_max_prob_drift": round(max_prob_drift, 6),
        "cpu_latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "cpu_latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "rss_mb_after_load": round(rss_after_load, 1),
        "rss_mb_peak": round(rss_peak, 1),
        "temperature": None,
        "conformal_q_hat": None,
        "conformal_alpha": None,
    }
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RobustChunkDetector to ONNX FP32 + INT8.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/exported"))
    parser.add_argument("--max-rss-mb", type=float, default=400.0)
    parser.add_argument("--bench-runs", type=int, default=10)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    meta: dict[str, Any] = ckpt.get("meta", {})
    backbone = str(meta.get("backbone", "roberta-base"))
    pooling = str(meta.get("pooling", "gated"))
    encoder = HFEncoder(backbone)
    detector = RobustChunkDetector(encoder, hidden_size=encoder.hidden_size, pooling=pooling)
    detector.load_state_dict(ckpt["model_state"])

    manifest = export_and_quantize(
        detector,
        output_dir=args.output_dir,
        source_checkpoint=str(args.checkpoint),
        backbone=backbone,
        pooling=pooling,
        chunk_size=int(meta.get("chunk_size", 384)),
        stride=int(meta.get("stride", 256)),
        max_chunks=int(meta.get("max_chunks", 3)),
        pad_id=int(meta.get("pad_id", 1)),
        max_rss_mb=args.max_rss_mb,
        bench_runs=args.bench_runs,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
