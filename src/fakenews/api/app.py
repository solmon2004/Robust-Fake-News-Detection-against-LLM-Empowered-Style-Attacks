"""Torch-free, transformers-free FastAPI serving layer for Robust Fake News Detection."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from numpy.typing import NDArray
from pydantic import BaseModel, Field, field_validator

from fakenews.api.benchmarks import load_benchmarks_payload
from fakenews.api.gallery import GALLERY_BY_ID, GALLERY_SAMPLES
from fakenews.attacks.dilution import apply_dilution_attack
from fakenews.attacks.noise import apply_surface_noise, normalize_confusables
from fakenews.eval.calibration import softmax_2class
from fakenews.eval.conformal import predict_conformal_set
from fakenews.models.numpy_head import load_head_weights, pool_and_classify_numpy

ALLOWED_ALPHAS = (0.05, 0.10, 0.15, 0.20)
DEFAULT_MODEL_DIR = Path("models/unified_lun_pf")


def _rss_mb() -> float:
    try:
        import psutil

        return round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 1)
    except Exception:
        status_path = Path("/proc/self/status")
        if status_path.is_file():
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) / 1024.0, 1)
        return 0.0


def _chunk_ids_numpy(
    token_ids: list[int],
    *,
    chunk_size: int,
    stride: int,
    max_chunks: int,
    pad_id: int,
) -> tuple[list[NDArray[np.int64]], list[NDArray[np.int64]], list[list[int]]]:
    chunks: list[NDArray[np.int64]] = []
    masks: list[NDArray[np.int64]] = []
    pieces: list[list[int]] = []
    n = len(token_ids)
    for idx in range(max_chunks):
        start = idx * stride
        if start >= n:
            break
        piece = token_ids[start : start + chunk_size]
        ch = np.full((1, chunk_size), pad_id, dtype=np.int64)
        mk = np.zeros((1, chunk_size), dtype=np.int64)
        ch[0, : len(piece)] = np.asarray(piece, dtype=np.int64)
        mk[0, : len(piece)] = 1
        chunks.append(ch)
        masks.append(mk)
        pieces.append(piece)
        if start + chunk_size >= n:
            break
    return chunks, masks, pieces


def _verdict_from_set(pred_set: list[int]) -> tuple[str, list[str]]:
    label_names = ["REAL" if c == 0 else "FAKE" for c in pred_set]
    if pred_set == [0]:
        return "REAL", label_names
    if pred_set == [1]:
        return "FAKE", label_names
    if pred_set == [0, 1]:
        return "AMBIGUOUS", label_names
    return "ABSTAIN", label_names


class ArticlePredictor(Protocol):
    meta: dict[str, Any]

    def predict(self, text: str, *, alpha: float = 0.10) -> dict[str, Any]: ...


class TorchFreeONNXPredictor:
    """Chunk-by-chunk INT8 ONNX encoder + NumPy head + zero-extra-pass chunk occlusion."""

    def __init__(self, model_dir: Path, *, intra_threads: int = 1) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        meta_path = model_dir / "serving_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"serving_meta.json not found in {model_dir}")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

        model_path = model_dir / str(self.meta["int8_onnx"])
        head_path = model_dir / str(self.meta["head_weights"])
        tok_path = model_dir / "tokenizer.json"
        for required in (model_path, head_path, tok_path):
            if not required.is_file():
                raise FileNotFoundError(f"Required serving artifact missing: {required}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._head_weights = load_head_weights(head_path)
        self._tokenizer = Tokenizer.from_file(str(tok_path))
        self._lock = threading.Lock()

        self._pooling = str(self.meta["pooling"])
        self._chunk_size = int(self.meta["chunk_size"])
        self._stride = int(self.meta["stride"])
        self._max_chunks = int(self.meta["max_chunks"])
        self._pad_id = int(self.meta["pad_id"])
        self._temperature = float(self.meta["temperature"])

    def _q_hat_for_alpha(self, alpha: float) -> float:
        for row in self.meta.get("conformal_sweep", []):
            if abs(float(row["alpha"]) - alpha) < 1e-6:
                return float(row["q_hat"])
        return float(self.meta["conformal_q_hat"])

    def predict(self, text: str, *, alpha: float = 0.10) -> dict[str, Any]:
        t0 = time.perf_counter()
        ids = list(self._tokenizer.encode(text).ids)
        if not ids:
            ids = [self._pad_id]
        chunk_arrs, mask_arrs, pieces = _chunk_ids_numpy(
            ids,
            chunk_size=self._chunk_size,
            stride=self._stride,
            max_chunks=self._max_chunks,
            pad_id=self._pad_id,
        )

        embs: list[NDArray[np.float64]] = []
        with self._lock:
            for ch, mk in zip(chunk_arrs, mask_arrs, strict=True):
                outs = self._session.run(None, {"input_ids": ch, "attention_mask": mk})
                embs.append(np.asarray(outs[0][0], dtype=np.float64))

        emb_mat = np.stack(embs, axis=0)
        logits, chunk_w = pool_and_classify_numpy(
            emb_mat, self._head_weights, pooling=self._pooling
        )
        probs = softmax_2class(logits[None, :] / self._temperature)[0]
        q_hat = self._q_hat_for_alpha(alpha)
        pred_set = predict_conformal_set(probs, q_hat)
        verdict, pred_set_names = _verdict_from_set(pred_set)
        pred_label = "FAKE" if float(probs[1]) >= float(probs[0]) else "REAL"

        chunks_out: list[dict[str, Any]] = []
        n_valid = len(pieces)
        for idx, piece in enumerate(pieces):
            delta_fake = 0.0
            if n_valid > 1:
                reduced = np.delete(emb_mat, idx, axis=0)
                sub_logits, _ = pool_and_classify_numpy(
                    reduced, self._head_weights, pooling=self._pooling
                )
                sub_probs = softmax_2class(sub_logits[None, :] / self._temperature)[0]
                delta_fake = float(probs[1] - sub_probs[1])
            snippet = self._tokenizer.decode(piece[:64], skip_special_tokens=True).strip()
            chunks_out.append(
                {
                    "index": idx,
                    "tokenCount": len(piece),
                    "attentionWeight": round(float(chunk_w[idx]), 4),
                    "deltaFakeProb": round(delta_fake, 4),
                    "snippet": snippet,
                }
            )

        val_cal_a2_n = int(self.meta.get("val_cal_a2_n") or 0)
        cal_note = (
            f"Calibrated on clean validation only (val_cal_a2_n={val_cal_a2_n}); "
            "tight q_hat can produce empty abstention sets near high-confidence edges."
            if val_cal_a2_n == 0
            else f"Calibrated on clean + A2 validation (val_cal_a2_n={val_cal_a2_n})."
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "verdict": verdict,
            "predictedLabel": pred_label,
            "predictionSet": pred_set_names,
            "probabilities": {
                "real": round(float(probs[0]), 6),
                "fake": round(float(probs[1]), 6),
            },
            "rawLogits": [round(float(logits[0]), 4), round(float(logits[1]), 4)],
            "temperature": round(self._temperature, 6),
            "conformalAlpha": float(alpha),
            "conformalQHat": round(q_hat, 6),
            "calibrationNote": cal_note,
            "latencyMs": round(latency_ms, 1),
            "numValidChunks": n_valid,
            "maxChunks": self._max_chunks,
            "rssMb": _rss_mb(),
            "chunks": chunks_out,
        }


class VerifyRequest(BaseModel):
    text: str = Field(min_length=10, max_length=20000)
    alpha: float = 0.10
    normalizeHomoglyphs: bool = False

    @field_validator("text")
    @classmethod
    def _strip_and_check_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("Article text must contain at least 10 non-whitespace characters.")
        return cleaned

    @field_validator("alpha")
    @classmethod
    def _check_alpha(cls, value: float) -> float:
        if not any(abs(value - a) < 1e-6 for a in ALLOWED_ALPHAS):
            raise ValueError(f"alpha must be one of {ALLOWED_ALPHAS}")
        return float(value)


class AttackSampleRequest(BaseModel):
    sampleId: str = Field(min_length=1, max_length=64)
    attack: Literal["a5_dilution", "a6_noise"] = "a5_dilution"


def _error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def create_app(
    model_dir: Path | None = None,
    *,
    predictor: ArticlePredictor | None = None,
    load_real_model: bool = True,
    web_dist: Path | None = None,
) -> FastAPI:
    resolved_dir = model_dir or Path(os.environ.get("MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    resolved_dist = web_dist or Path("web/dist")
    active_predictor: ArticlePredictor | None = predictor
    if active_predictor is None and load_real_model:
        intra = max(1, int(os.environ.get("ORT_INTRA_THREADS", "1")))
        active_predictor = TorchFreeONNXPredictor(resolved_dir, intra_threads=intra)

    app = FastAPI(title="Robust Fake News Detection API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        msg = exc.errors()[0]["msg"] if exc.errors() else "Invalid request payload."
        return _error_response(422, "VALIDATION_ERROR", str(msg))

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, __: Exception) -> JSONResponse:
        return _error_response(500, "INTERNAL_ERROR", "An internal inference error occurred.")

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        meta = active_predictor.meta if active_predictor is not None else {}
        return {
            "status": "ok",
            "modelLoaded": active_predictor is not None,
            "servingMode": meta.get("serving_mode"),
            "backbone": meta.get("backbone"),
            "pooling": meta.get("pooling"),
            "temperature": meta.get("temperature"),
            "conformalAlpha": meta.get("conformal_alpha"),
            "conformalQHat": meta.get("conformal_q_hat"),
            "rssMb": _rss_mb(),
            "peakRssMbTarget": 512,
            "hasBenchmarks": (resolved_dir / "eval_out" / "eval_report.json").is_file(),
        }

    @app.post("/v1/verify")
    def verify(payload: VerifyRequest) -> Any:
        if active_predictor is None:
            return _error_response(503, "MODEL_UNAVAILABLE", "Model artifacts are not loaded.")
        text = normalize_confusables(payload.text) if payload.normalizeHomoglyphs else payload.text
        return active_predictor.predict(text, alpha=payload.alpha)

    @app.get("/v1/gallery")
    def gallery() -> dict[str, Any]:
        return {"samples": list(GALLERY_SAMPLES)}

    @app.post("/v1/attack-sample")
    def attack_sample(payload: AttackSampleRequest) -> Any:
        if active_predictor is None:
            return _error_response(503, "MODEL_UNAVAILABLE", "Model artifacts are not loaded.")
        sample = GALLERY_BY_ID.get(payload.sampleId)
        if sample is None:
            return _error_response(
                404, "SAMPLE_NOT_FOUND", f"Unknown curated sampleId '{payload.sampleId}'."
            )
        original_text = sample["text"]
        if payload.attack == "a5_dilution":
            attacked_text = apply_dilution_attack(original_text, min_filler_words=520)
        else:
            attacked_text = apply_surface_noise(original_text, seed=42)

        orig_res = active_predictor.predict(original_text, alpha=0.10)
        atk_res = active_predictor.predict(attacked_text, alpha=0.10)
        delta_fake = float(atk_res["probabilities"]["fake"] - orig_res["probabilities"]["fake"])
        return {
            "sampleId": sample["id"],
            "title": sample["title"],
            "expectedLabel": sample["expectedLabel"],
            "attack": payload.attack,
            "originalText": original_text,
            "attackedText": attacked_text,
            "originalResult": orig_res,
            "attackedResult": atk_res,
            "deltaFakeProb": round(delta_fake, 4),
            "flippedVerdict": orig_res["predictedLabel"] != atk_res["predictedLabel"],
        }

    @app.get("/v1/benchmarks")
    def benchmarks() -> dict[str, Any]:
        meta = active_predictor.meta if active_predictor is not None else {}
        return load_benchmarks_payload(resolved_dir, meta)

    if resolved_dist.is_dir():
        assets_dir = resolved_dist / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
        dist_root = resolved_dist.resolve()

        @app.get("/{full_path:path}")
        def spa(full_path: str) -> Any:
            if full_path.startswith("v1/"):
                return _error_response(404, "NOT_FOUND", "Endpoint not found.")
            candidate = (dist_root / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_root):
                return FileResponse(str(candidate))
            return FileResponse(str(dist_root / "index.html"))

    return app
