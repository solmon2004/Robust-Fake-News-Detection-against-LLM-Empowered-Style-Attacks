"""Export inference-only ONNX FP32 + INT8 models with parity, pre-processing, and clean RSS."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import Tensor, nn

from fakenews.eval.calibration import softmax_2class
from fakenews.models.numpy_head import (
    extract_head_weights,
    load_head_weights,
    save_head_weights,
    score_article_ort,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_detector import HFEncoder, RobustChunkDetector  # noqa: E402

_SUBPROCESS_BENCH = r"""
import importlib.util, json, sys, time
import numpy as np
import onnxruntime as ort
import psutil

# Optional import matches real serving container dependencies without torch/transformers/onnx.
has_tokenizers = importlib.util.find_spec("tokenizers") is not None
if has_tokenizers:
    import tokenizers  # noqa: F401

model_path, n_chunks, seq_len, vocab_size, runs, intra = sys.argv[1:]
n_chunks, seq_len, vocab_size, runs, intra = map(int, (n_chunks, seq_len, vocab_size, runs, intra))

opts = ort.SessionOptions()
opts.intra_op_num_threads = intra
opts.inter_op_num_threads = 1
opts.enable_cpu_mem_arena = False
opts.enable_mem_pattern = False
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
proc = psutil.Process()
rss_after_load = proc.memory_info().rss / (1024.0 * 1024.0)

rng = np.random.default_rng(42)
input_ids = rng.integers(2, max(3, vocab_size - 1), size=(1, seq_len), dtype=np.int64)
attention_mask = np.ones((1, seq_len), dtype=np.int64)
feed = {"input_ids": input_ids, "attention_mask": attention_mask}

latencies = []
rss_peak = rss_after_load
for _ in range(max(1, runs)):
    t0 = time.perf_counter()
    for _chunk_i in range(max(1, n_chunks)):
        sess.run(None, feed)
    latencies.append((time.perf_counter() - t0) * 1000.0)
    rss_peak = max(rss_peak, proc.memory_info().rss / (1024.0 * 1024.0))

print(json.dumps({
    "has_tokenizers": has_tokenizers,
    "torch_loaded": "torch" in sys.modules,
    "shape": [1, n_chunks, seq_len],
    "chunk_shape": [1, seq_len],
    "subprocess_rss_after_load_mb": round(rss_after_load, 1),
    "subprocess_rss_peak_mb": round(rss_peak, 1),
    "cpu_latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
    "cpu_latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
}))
"""


class EncoderOnlyWrapper(nn.Module):
    """Serving-only encoder returning [CLS] embeddings (head + aggregator run in NumPy)."""

    def __init__(self, encoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        out: Tensor = self.encoder(input_ids, attention_mask)
        return out


def _ort_session(onnx_path: Path, intra_threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def measure_serving_rss_subprocess(
    model_path: Path,
    *,
    num_chunks: int = 6,
    seq_len: int = 256,
    vocab_size: int = 50265,
    runs: int = 10,
    intra_threads: int = 1,
) -> dict[str, Any]:
    """Benchmark ONNX serving RSS and latency in a clean process with zero torch imports."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _SUBPROCESS_BENCH,
            str(model_path),
            str(num_chunks),
            str(seq_len),
            str(vocab_size),
            str(runs),
            str(intra_threads),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    parsed: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    if parsed.get("torch_loaded"):
        raise RuntimeError("Clean RSS subprocess unexpectedly imported torch")
    return parsed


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
    intra_threads: int = 1,
    bench_runs: int = 10,
    bench_chunks: int = 6,
    bench_seq_len: int = 256,
    pre_process: bool = True,
    reduce_range: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Export inference-only FP32 + INT8 ONNX, verify parity/drift/clean RSS, write manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / "encoder_fp32.onnx"
    prep_path = output_dir / "encoder_fp32_prep.onnx"
    int8_path = output_dir / "encoder_int8.onnx"
    head_path = output_dir / "head_weights.npz"
    meta_path = output_dir / "serving_meta.json"

    detector.eval().cpu()
    enc_model = EncoderOnlyWrapper(detector.encoder).eval().cpu()
    head_weights = extract_head_weights(detector.aggregator, detector.veracity_head)
    save_head_weights(head_path, head_weights)
    head_loaded = load_head_weights(head_path)

    torch.manual_seed(seed)
    seq_len = min(chunk_size, 32) if vocab_size <= 512 else chunk_size
    dummy_ids = torch.randint(2, max(3, vocab_size - 1), (2, seq_len))
    dummy_mask = torch.ones((2, seq_len), dtype=torch.long)
    dummy_mask[1, max(1, seq_len // 2) :] = 0

    # Pin dynamo=False explicitly so PyTorch 2.9+ stays compatible with dynamic_axes.
    torch.onnx.export(
        enc_model,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["cls_embedding"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "cls_embedding": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))

    p1_chunks = torch.randint(2, max(3, vocab_size - 1), (2, max_chunks, seq_len))
    p1_tok_mask = torch.ones((2, max_chunks, seq_len), dtype=torch.long)
    p1_tok_mask[1, max_chunks - 1 :, :] = 0
    p1_valid = torch.ones((2, max_chunks), dtype=torch.bool)
    if max_chunks > 1:
        p1_valid[1, max_chunks - 1 :] = False

    p2_chunks = torch.randint(2, max(3, vocab_size - 1), (1, max(1, max_chunks - 1), seq_len))
    p2_tok_mask = torch.ones((1, max(1, max_chunks - 1), seq_len), dtype=torch.long)
    p2_valid = torch.ones((1, max(1, max_chunks - 1)), dtype=torch.bool)
    probes: list[tuple[Tensor, Tensor, Tensor]] = [
        (p1_chunks, p1_tok_mask, p1_valid),
        (p2_chunks, p2_tok_mask, p2_valid),
    ]

    fp32_sess = _ort_session(fp32_path, intra_threads=intra_threads)
    max_diff = 0.0
    fp32_probs_list: list[np.ndarray[Any, Any]] = []
    with torch.no_grad():
        for ch, tm, vm in probes:
            pt_logits, _, _, pt_w = detector(ch, tm, vm)
            ort_logits_list = []
            ort_w_list = []
            for bi in range(ch.shape[0]):
                lg, wt = score_article_ort(
                    fp32_sess,
                    head_loaded,
                    pooling,
                    ch[bi].numpy(),
                    tm[bi].numpy(),
                    vm[bi].numpy(),
                )
                ort_logits_list.append(lg)
                ort_w_list.append(wt)
            ort_logits = np.stack(ort_logits_list, axis=0)
            ort_w = np.stack(ort_w_list, axis=0)
            logit_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
            w_diff = float(np.max(np.abs(pt_w.numpy() - ort_w)))
            max_diff = max(max_diff, logit_diff, w_diff)
            fp32_probs_list.append(softmax_2class(ort_logits))

    if max_diff >= max_parity_diff:
        raise AssertionError(
            f"FP32 PyTorch vs ONNX parity failed: max_abs_diff={max_diff:.3e} >= {max_parity_diff}"
        )

    quant_input = fp32_path
    preprocessed_ok = False
    if pre_process:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        try:
            quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
            quant_input = prep_path
            preprocessed_ok = True
        except Exception:
            quant_input = fp32_path

    quantize_dynamic(
        model_input=str(quant_input),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        reduce_range=reduce_range,
    )
    if prep_path.is_file():
        prep_path.unlink()

    int8_sess = _ort_session(int8_path, intra_threads=intra_threads)
    agree = 0
    total = 0
    max_prob_drift = 0.0
    for (ch, tm, vm), fp_probs in zip(probes, fp32_probs_list, strict=True):
        q_logits_list = []
        for bi in range(ch.shape[0]):
            ql, _ = score_article_ort(
                int8_sess,
                head_loaded,
                pooling,
                ch[bi].numpy(),
                tm[bi].numpy(),
                vm[bi].numpy(),
            )
            q_logits_list.append(ql)
        q_probs = softmax_2class(np.stack(q_logits_list, axis=0))
        agree += int(np.sum(fp_probs.argmax(axis=1) == q_probs.argmax(axis=1)))
        total += int(fp_probs.shape[0])
        max_prob_drift = max(max_prob_drift, float(np.max(np.abs(fp_probs - q_probs))))

    eff_bench_seq = seq_len if vocab_size <= 512 else max(seq_len, bench_seq_len)
    bench = measure_serving_rss_subprocess(
        int8_path,
        num_chunks=bench_chunks,
        seq_len=eff_bench_seq,
        vocab_size=vocab_size,
        runs=bench_runs,
        intra_threads=intra_threads,
    )
    rss_peak = float(bench["subprocess_rss_peak_mb"])
    if max_rss_mb is not None and rss_peak > max_rss_mb:
        raise RuntimeError(f"Clean INT8 RSS {rss_peak:.1f} MB exceeded cap {max_rss_mb:.1f} MB")

    manifest: dict[str, Any] = {
        "source_checkpoint": source_checkpoint,
        "serving_mode": "chunked_encoder_numpy_head",
        "backbone": backbone,
        "pooling": pooling,
        "chunk_size": chunk_size,
        "stride": stride,
        "max_chunks": max_chunks,
        "pad_id": pad_id,
        "fp32_onnx": fp32_path.name,
        "int8_onnx": int8_path.name,
        "head_weights": head_path.name,
        "ort_arena": False,
        "ort_mem_pattern": False,
        "ort_opt_level": "ORT_ENABLE_ALL",
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024.0 * 1024.0), 3),
        "int8_size_mb": round(int8_path.stat().st_size / (1024.0 * 1024.0), 3),
        "head_size_kb": round(head_path.stat().st_size / 1024.0, 2),
        "quant_pre_processed": preprocessed_ok,
        "reduce_range": reduce_range,
        "parity_max_abs_diff": round(max_diff, 8),
        "int8_class_agreement": round(agree / max(1, total), 4),
        "int8_max_prob_drift": round(max_prob_drift, 6),
        "bench_shape": bench["shape"],
        "bench_chunk_shape": bench["chunk_shape"],
        "cpu_latency_p50_ms": bench["cpu_latency_p50_ms"],
        "cpu_latency_p95_ms": bench["cpu_latency_p95_ms"],
        "subprocess_rss_after_load_mb": bench["subprocess_rss_after_load_mb"],
        "subprocess_rss_peak_mb": rss_peak,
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
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--bench-runs", type=int, default=10)
    parser.add_argument("--bench-chunks", type=int, default=3)
    parser.add_argument("--bench-seq-len", type=int, default=384)
    parser.add_argument("--no-pre-process", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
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
        intra_threads=args.intra_threads,
        bench_runs=args.bench_runs,
        bench_chunks=args.bench_chunks,
        bench_seq_len=args.bench_seq_len,
        pre_process=not args.no_pre_process,
        reduce_range=args.reduce_range,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
