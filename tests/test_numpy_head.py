from __future__ import annotations

import numpy as np
import pytest
import torch

from fakenews.models.chunk_encoder import ChunkAggregator
from fakenews.models.numpy_head import extract_head_weights, pool_and_classify_numpy


@pytest.mark.parametrize("pooling", ["soft", "gated", "max"])
def test_numpy_head_matches_torch_aggregator_and_classifier(pooling: str) -> None:
    torch.manual_seed(7)
    hidden = 16
    agg = ChunkAggregator(hidden_size=hidden, pooling=pooling).eval()
    clf = torch.nn.Linear(hidden, 2).eval()

    chunk_emb = torch.randn(1, 3, hidden)
    valid_mask = torch.tensor([[True, True, False]])

    with torch.no_grad():
        ref_pooled, ref_w = agg(chunk_emb, valid_mask)
        ref_logits = clf(ref_pooled)

    weights_dict = extract_head_weights(agg, clf)
    # Run using only the valid chunks (2 chunks), mirroring chunk-by-chunk serving.
    np_logits, np_w = pool_and_classify_numpy(
        chunk_emb[0, :2].numpy(),
        weights_dict,
        pooling=pooling,
    )
    assert np.allclose(np_logits, ref_logits[0].numpy(), atol=1e-5)
    assert np.allclose(np_w, ref_w[0, :2].numpy(), atol=1e-5)
    assert np_w.sum() == pytest.approx(1.0, abs=1e-6)
