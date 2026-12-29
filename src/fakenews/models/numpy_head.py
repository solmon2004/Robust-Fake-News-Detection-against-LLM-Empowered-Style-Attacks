"""Torch-free NumPy chunk aggregator and classifier head for low-RSS chunk-by-chunk serving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

VALID_POOLING = ("soft", "gated", "max")


def _sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _softmax_1d(x: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = x - float(np.max(x))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _to_f32(tensor_like: Any) -> NDArray[np.float32]:
    return np.asarray(tensor_like.detach().cpu().numpy(), dtype=np.float32)


def extract_head_weights(aggregator: Any, veracity_head: Any) -> dict[str, NDArray[np.float32]]:
    """Extract float32 weights from ChunkAggregator + Linear head without importing torch."""
    pooling = str(aggregator.pooling)
    if pooling not in VALID_POOLING:
        raise ValueError(f"pooling must be one of {VALID_POOLING}, got '{pooling}'")

    out: dict[str, NDArray[np.float32]] = {
        "veracity_w": _to_f32(veracity_head.weight),
        "veracity_b": _to_f32(veracity_head.bias),
    }
    if pooling == "soft":
        out["score_w"] = _to_f32(aggregator.score_proj.weight)
        out["score_b"] = _to_f32(aggregator.score_proj.bias)
    elif pooling == "gated":
        out["attn_v_w"] = _to_f32(aggregator.attn_v.weight)
        out["attn_v_b"] = _to_f32(aggregator.attn_v.bias)
        out["attn_u_w"] = _to_f32(aggregator.attn_u.weight)
        out["attn_u_b"] = _to_f32(aggregator.attn_u.bias)
        out["attn_w_w"] = _to_f32(aggregator.attn_w.weight)
        out["attn_w_b"] = _to_f32(aggregator.attn_w.bias)
    return out


def save_head_weights(path: Path, weights: dict[str, NDArray[np.float32]]) -> None:
    """Persist aggregator and veracity head arrays to a compact .npz archive."""
    savez: Any = np.savez
    savez(path, **weights)


def load_head_weights(path: Path) -> dict[str, NDArray[np.float32]]:
    """Load aggregator and veracity head arrays strictly without pickle."""
    with np.load(path, allow_pickle=False) as archive:
        return {k: np.asarray(archive[k], dtype=np.float32) for k in archive.files}


def pool_and_classify_numpy(
    valid_chunk_embs: NDArray[Any],
    weights: dict[str, NDArray[np.float32]],
    *,
    pooling: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Aggregate (K, H) valid chunk embeddings and return (logits [2], chunk_weights [K])."""
    if pooling not in VALID_POOLING:
        raise ValueError(f"pooling must be one of {VALID_POOLING}, got '{pooling}'")
    embs = np.asarray(valid_chunk_embs, dtype=np.float64)
    if embs.ndim != 2 or embs.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D chunk embeddings (K, H), got {embs.shape}")

    if pooling == "max":
        pooled = np.max(embs, axis=0)
        norms = np.linalg.norm(embs, axis=1)
        chunk_w = _softmax_1d(norms)
    elif pooling == "soft":
        scores = embs @ weights["score_w"].astype(np.float64).T + weights["score_b"].astype(
            np.float64
        )
        chunk_w = _softmax_1d(scores[:, 0])
        pooled = chunk_w @ embs
    else:
        v = np.tanh(
            embs @ weights["attn_v_w"].astype(np.float64).T + weights["attn_v_b"].astype(np.float64)
        )
        u = _sigmoid(
            embs @ weights["attn_u_w"].astype(np.float64).T + weights["attn_u_b"].astype(np.float64)
        )
        scores = (v * u) @ weights["attn_w_w"].astype(np.float64).T + weights["attn_w_b"].astype(
            np.float64
        )
        chunk_w = _softmax_1d(scores[:, 0])
        pooled = chunk_w @ embs

    logits = pooled @ weights["veracity_w"].astype(np.float64).T + weights["veracity_b"].astype(
        np.float64
    )
    return logits, chunk_w


def score_article_ort(
    session: Any,
    weights: dict[str, NDArray[np.float32]],
    pooling: str,
    chunks: NDArray[np.int64],
    token_mask: NDArray[np.int64],
    valid_mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run ONNX encoder one valid chunk at a time to cap peak RSS, then pool in NumPy."""
    valid_idxs = [int(i) for i in np.flatnonzero(valid_mask)]
    if not valid_idxs:
        raise ValueError("Article must contain at least one valid chunk")

    embs: list[NDArray[np.float64]] = []
    for idx in valid_idxs:
        outs = session.run(
            None,
            {
                "input_ids": np.asarray(chunks[idx : idx + 1], dtype=np.int64),
                "attention_mask": np.asarray(token_mask[idx : idx + 1], dtype=np.int64),
            },
        )
        embs.append(np.asarray(outs[0][0], dtype=np.float64))

    logits, valid_w = pool_and_classify_numpy(np.stack(embs, axis=0), weights, pooling=pooling)
    full_w = np.zeros((chunks.shape[0],), dtype=np.float64)
    for pos, idx in enumerate(valid_idxs):
        full_w[idx] = valid_w[pos]
    return logits, full_w
