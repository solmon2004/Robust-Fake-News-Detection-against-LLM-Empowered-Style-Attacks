import pytest
import torch

from fakenews.models.chunk_encoder import (
    ChunkAggregator,
    split_into_overlapping_chunks,
)


def test_split_into_overlapping_chunks_pads_and_masks_correctly() -> None:
    short = [10, 11, 12, 13]
    chunks, tok_mask, valid = split_into_overlapping_chunks(
        short, chunk_size=6, stride=4, max_chunks=3, pad_id=1
    )
    assert chunks.shape == (3, 6)
    assert tok_mask.shape == (3, 6)
    assert valid.tolist() == [True, False, False]
    assert chunks[0, :4].tolist() == short
    assert tok_mask[0, :4].tolist() == [1, 1, 1, 1]
    assert tok_mask[0, 4:].tolist() == [0, 0]
    assert tok_mask[1:].sum().item() == 0

    long_ids = list(range(100, 114))
    l_chunks, _l_mask, l_valid = split_into_overlapping_chunks(
        long_ids, chunk_size=6, stride=4, max_chunks=3, pad_id=1
    )
    assert l_valid.tolist() == [True, True, True]
    assert l_chunks[0].tolist() == long_ids[0:6]
    assert l_chunks[1].tolist() == long_ids[4:10]
    assert l_chunks[2].tolist() == long_ids[8:14]


@pytest.mark.parametrize("mode", ["soft", "gated", "max"])
def test_chunk_aggregator_ignores_masked_pad_chunks_completely(mode: str) -> None:
    torch.manual_seed(42)
    agg = ChunkAggregator(hidden_size=8, pooling=mode)
    base = torch.randn(2, 3, 8)
    corrupted = base.clone()
    corrupted[:, 2, :] = 1e5  # extreme garbage in padded chunk slot 2
    valid_mask = torch.tensor([[True, True, False], [True, False, False]])

    out_a, weights_a = agg(base, valid_mask)
    out_b, weights_b = agg(corrupted, valid_mask)
    assert torch.allclose(out_a, out_b, atol=1e-6)
    assert torch.allclose(weights_a, weights_b, atol=1e-6)
    assert weights_a[0, 2].item() == 0.0
    assert weights_a[1, 1:].sum().item() == 0.0
    assert torch.allclose(weights_a.sum(dim=1), torch.ones(2), atol=1e-5)


def test_max_pooling_resists_a5_neutral_chunk_dilution() -> None:
    # Two neutral filler chunks (0.0 on dim 0) + one anomalous fake-claim chunk (10.0 on dim 0).
    h = torch.tensor([[[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [10.0, 1.0, 0.0, 0.0]]])
    mask = torch.tensor([[True, True, True]])
    mean_baseline = h.mean(dim=1)
    max_agg = ChunkAggregator(hidden_size=4, pooling="max")
    pooled, weights = max_agg(h, mask)

    assert pooled[0, 0].item() == pytest.approx(10.0)
    assert pooled[0, 0].item() > 2.5 * mean_baseline[0, 0].item()
    assert weights.argmax(dim=1).item() == 2


@pytest.mark.parametrize("mode", ["soft", "gated", "max"])
def test_chunk_aggregator_handles_nan_and_inf_in_padded_slots(mode: str) -> None:
    torch.manual_seed(0)
    agg = ChunkAggregator(hidden_size=6, pooling=mode)
    base = torch.randn(2, 3, 6, requires_grad=True)
    poisoned = base.detach().clone()
    poisoned[0, 2, 0] = float("nan")
    poisoned[0, 2, 1] = float("inf")
    poisoned[1, 1, :] = float("-inf")
    poisoned[1, 2, :] = float("nan")
    poisoned.requires_grad_(True)
    mask = torch.tensor([[True, True, False], [True, False, False]])

    out_clean, w_clean = agg(base, mask)
    out_pois, w_pois = agg(poisoned, mask)
    assert torch.isfinite(out_pois).all()
    assert torch.allclose(out_clean, out_pois, atol=1e-6)
    assert torch.allclose(w_clean, w_pois, atol=1e-6)

    out_pois.sum().backward()
    assert poisoned.grad is not None
    assert torch.isfinite(poisoned.grad).all()
    assert poisoned.grad[0, 2].abs().sum().item() == 0.0
    assert poisoned.grad[1, 1:].abs().sum().item() == 0.0


def test_chunk_aggregator_rejects_all_padded_document() -> None:
    agg = ChunkAggregator(hidden_size=4, pooling="gated")
    with pytest.raises(ValueError, match="valid chunk"):
        agg(torch.zeros(1, 3, 4), torch.zeros(1, 3, dtype=torch.bool))
