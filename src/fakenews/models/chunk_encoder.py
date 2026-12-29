"""Overlapping chunk windowing and mask-safe chunk pooling for long-article robustness."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

VALID_POOLING = ("soft", "gated", "max")


def split_into_overlapping_chunks(
    token_ids: Sequence[int],
    *,
    chunk_size: int = 384,
    stride: int = 256,
    max_chunks: int = 3,
    pad_id: int = 1,
) -> tuple[Tensor, Tensor, Tensor]:
    """Slice token_ids into padded overlapping windows with token and chunk validity masks."""
    if chunk_size <= 0 or stride <= 0 or max_chunks <= 0:
        raise ValueError("chunk_size, stride, and max_chunks must be positive")

    chunks = torch.full((max_chunks, chunk_size), pad_id, dtype=torch.long)
    token_mask = torch.zeros((max_chunks, chunk_size), dtype=torch.long)
    valid_mask = torch.zeros((max_chunks,), dtype=torch.bool)

    n = len(token_ids)
    if n == 0:
        return chunks, token_mask, valid_mask

    for idx in range(max_chunks):
        start = idx * stride
        if start >= n:
            break
        piece = token_ids[start : start + chunk_size]
        length = len(piece)
        chunks[idx, :length] = torch.tensor(piece, dtype=torch.long)
        token_mask[idx, :length] = 1
        valid_mask[idx] = True
        if start + chunk_size >= n:
            break

    return chunks, token_mask, valid_mask


class ChunkAggregator(nn.Module):
    """Aggregate (B, C, H) chunk embeddings with strict masking of padded chunk slots."""

    def __init__(self, hidden_size: int, pooling: str = "gated") -> None:
        super().__init__()
        if pooling not in VALID_POOLING:
            raise ValueError(f"pooling must be one of {VALID_POOLING}, got '{pooling}'")
        self.pooling = pooling
        if pooling == "soft":
            self.score_proj: nn.Module = nn.Linear(hidden_size, 1)
        elif pooling == "gated":
            self.attn_v = nn.Linear(hidden_size, hidden_size // 2 or 1)
            self.attn_u = nn.Linear(hidden_size, hidden_size // 2 or 1)
            self.attn_w = nn.Linear(hidden_size // 2 or 1, 1)

    def _masked_softmax(self, scores: Tensor, valid_mask: Tensor) -> Tensor:
        masked = scores.masked_fill(~valid_mask, -torch.inf)
        weights = torch.softmax(masked, dim=1)
        return torch.where(valid_mask, weights, 0.0)

    def forward(self, chunk_embeds: Tensor, valid_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return pooled embedding (B, H) and normalized chunk weights (B, C) in float32."""
        if chunk_embeds.ndim != 3 or valid_mask.ndim != 2:
            raise ValueError("Expected chunk_embeds (B, C, H) and valid_mask (B, C)")
        if not bool(getattr(torch.jit, "is_tracing", lambda: False)()) and not bool(
            valid_mask.any(dim=1).all().item()
        ):
            raise ValueError("Each item in batch must have at least one valid chunk")

        embeds_f32 = chunk_embeds.float()
        safe_embeds = torch.where(valid_mask.unsqueeze(-1), embeds_f32, 0.0)

        if self.pooling == "max":
            masked_embeds = safe_embeds.masked_fill(~valid_mask.unsqueeze(-1), -torch.inf)
            pooled = masked_embeds.max(dim=1).values
            norms = torch.linalg.vector_norm(safe_embeds, dim=-1)
            weights = self._masked_softmax(norms, valid_mask)
            return pooled, weights

        if self.pooling == "soft":
            scores = self.score_proj(safe_embeds).squeeze(-1)
        else:
            gate = torch.tanh(self.attn_v(safe_embeds)) * torch.sigmoid(self.attn_u(safe_embeds))
            scores = self.attn_w(gate).squeeze(-1)

        weights = self._masked_softmax(scores, valid_mask)
        pooled = torch.bmm(weights.unsqueeze(1), safe_embeds).squeeze(1)
        return pooled, weights
