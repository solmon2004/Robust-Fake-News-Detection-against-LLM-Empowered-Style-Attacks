import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_detector import (  # noqa: E402
    ArticlePairDataset,
    HFEncoder,
    RobustChunkDetector,
    TinyEncoder,
    _amp_step_and_schedule,
    _simple_hash_tokenize,
    train_one_run,
)


def _synth_rows() -> list[dict[str, object]]:
    return [
        {
            "text": "Officials issued a routine budget report on Monday morning."
            if i % 2 == 0
            else "SHOCKING secret vote overturned the entire budget overnight!",
            "mainstream_rewrite": "Officials published a neutral summary of Monday's report.",
            "tabloid_rewrite": "SHOCKING twist stuns observers after Monday report!",
            "label": i % 2,
            "source": "lun" if i < 6 else "politifact",
            "orig_fg": [0, 0, 0, 0] if i % 2 == 0 else [1, 1, 0, 1],
        }
        for i in range(8)
    ]


def test_train_one_run_saves_and_resumes_full_state_and_tracks_per_dataset_val(
    tmp_path: Path,
) -> None:
    rows = _synth_rows()
    out_dir = tmp_path / "ckpt"
    r1 = train_one_run(
        train_rows=rows,
        val_rows=rows[:4] + rows[6:],
        encoder=TinyEncoder(vocab_size=256, hidden_size=16),
        hidden_size=16,
        tokenize_fn=_simple_hash_tokenize,
        output_dir=out_dir,
        pooling="gated",
        epochs=1,
        batch_size=4,
        chunk_size=16,
        stride=12,
        max_chunks=3,
        pad_id=0,
        worst_weight=1.0,
        jsd_weight=0.5,
        attr_weight=0.2,
        style_weight=0.1,
        a5_pad_ratio=0.5,
        seed=42,
        meta_extra={"backbone": "tiny_test"},
    )
    assert (out_dir / "best.pt").is_file()
    latest = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=True)
    for key in (
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "scaler_state",
        "best_val_f1",
        "best_val_fpr",
    ):
        assert key in latest

    meta = json.loads((out_dir / "best_meta.json").read_text(encoding="utf-8"))
    assert set(meta["per_dataset_val"]) == {"lun", "politifact"}
    expected_unweighted = 0.5 * (
        meta["per_dataset_val"]["lun"]["macro_f1"]
        + meta["per_dataset_val"]["politifact"]["macro_f1"]
    )
    assert abs(meta["best_val_f1"] - expected_unweighted) < 1e-6
    assert len(r1["history"]) == 1

    # Confirm clean val dataset never enables A5 padding.
    val_ds = ArticlePairDataset(
        rows, _simple_hash_tokenize, chunk_size=16, stride=12, max_chunks=3, a5_pad_ratio=0.0
    )
    assert val_ds.pad_indices == set()

    # Resume restores full state including best_val_fpr.
    r2 = train_one_run(
        train_rows=rows,
        val_rows=rows[:4] + rows[6:],
        encoder=TinyEncoder(vocab_size=256, hidden_size=16),
        hidden_size=16,
        tokenize_fn=_simple_hash_tokenize,
        output_dir=out_dir,
        pooling="gated",
        epochs=2,
        batch_size=4,
        chunk_size=16,
        stride=12,
        max_chunks=3,
        pad_id=0,
        resume=True,
        seed=42,
        meta_extra={"backbone": "tiny_test"},
    )
    assert len(r2["history"]) == 1
    assert r2["history"][0]["epoch"] == 1


def test_hf_encoder_with_tiny_roberta_config_zero_download() -> None:
    from transformers import RobertaConfig, RobertaModel

    cfg = RobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    backbone = RobertaModel(cfg)
    encoder = HFEncoder("tiny-local-roberta", backbone=backbone)
    model = RobustChunkDetector(encoder, hidden_size=encoder.hidden_size, pooling="gated")

    chunks = torch.randint(2, 255, (2, 3, 16))
    token_mask = torch.ones((2, 3, 16), dtype=torch.long)
    token_mask[1, 1:, :] = 0
    valid_mask = torch.tensor([[True, True, True], [True, False, False]])

    veracity, attr, style, weights = model(chunks, token_mask, valid_mask)
    assert veracity.shape == (2, 2)
    assert attr.shape == (2, 4)
    assert style.shape == (2, 3)
    assert weights.shape == (2, 3)
    assert weights[1, 1:].sum().item() == 0.0
    (veracity.sum() + attr.sum() + style.sum()).backward()
    assert backbone.embeddings.word_embeddings.weight.grad is not None


class _FakeLoss:
    def backward(self) -> None:
        pass


class _FakeScaler:
    def __init__(self, initial: float, after_update: float) -> None:
        self._scale = initial
        self._after = after_update

    def scale(self, loss: object) -> _FakeLoss:
        return _FakeLoss()

    def get_scale(self) -> float:
        return self._scale

    def step(self, optimizer: object) -> None:
        pass

    def update(self) -> None:
        self._scale = self._after


class _FakeScheduler:
    def __init__(self) -> None:
        self.steps = 0

    def step(self) -> None:
        self.steps += 1


class _CountingTinyEncoder(TinyEncoder):
    def __init__(self, vocab_size: int = 256, hidden_size: int = 16) -> None:
        super().__init__(vocab_size=vocab_size, hidden_size=hidden_size)
        self.calls = 0

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return super().forward(input_ids, attention_mask)


def test_amp_step_skips_scheduler_on_scale_drop() -> None:
    sched_drop = _FakeScheduler()
    did_step_drop = _amp_step_and_schedule(
        _FakeScaler(1024.0, 512.0), object(), sched_drop, _FakeLoss(), amp_enabled=True
    )
    assert not did_step_drop
    assert sched_drop.steps == 0

    sched_ok = _FakeScheduler()
    did_step_ok = _amp_step_and_schedule(
        _FakeScaler(1024.0, 2048.0), object(), sched_ok, _FakeLoss(), amp_enabled=True
    )
    assert did_step_ok
    assert sched_ok.steps == 1


def test_dataset_caches_tokenization_and_skips_views_when_disabled() -> None:
    rows = _synth_rows()[:2]
    calls_no_views = 0

    def tok_no_views(text: str) -> list[int]:
        nonlocal calls_no_views
        calls_no_views += 1
        return _simple_hash_tokenize(text)

    ds_no_views = ArticlePairDataset(
        rows, tok_no_views, chunk_size=16, stride=12, max_chunks=3, load_views=False
    )
    item0 = ds_no_views[0]
    _ = ds_no_views[0]
    assert "main_chunks" not in item0
    assert calls_no_views == 2

    calls_with_views = 0

    def tok_with_views(text: str) -> list[int]:
        nonlocal calls_with_views
        calls_with_views += 1
        return _simple_hash_tokenize(text)

    ds_with_views = ArticlePairDataset(
        rows, tok_with_views, chunk_size=16, stride=12, max_chunks=3, load_views=True
    )
    item1 = ds_with_views[0]
    _ = ds_with_views[0]
    assert "main_chunks" in item1 and "tab_chunks" in item1
    assert calls_with_views == 6


def test_train_one_run_skips_unused_views_and_logs_epoch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _synth_rows()
    enc = _CountingTinyEncoder(vocab_size=256, hidden_size=16)
    train_one_run(
        train_rows=rows,
        val_rows=rows[:4] + rows[6:],
        encoder=enc,
        hidden_size=16,
        tokenize_fn=_simple_hash_tokenize,
        output_dir=tmp_path / "vanilla",
        pooling="soft",
        epochs=1,
        batch_size=4,
        chunk_size=16,
        stride=12,
        max_chunks=3,
        pad_id=0,
        worst_weight=0.0,
        jsd_weight=0.0,
        attr_weight=0.0,
        style_weight=0.0,
        seed=42,
    )
    # 8 train rows / 4 = 2 train forwards + 6 val rows / 4 = 2 val forwards.
    assert enc.calls == 4
    out = capsys.readouterr().out
    assert "epoch=1/1" in out


def test_encode_pooled_skips_invalid_padded_chunks() -> None:
    seen_batch_sizes: list[int] = []

    class _ChunkCountingEncoder(TinyEncoder):
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            seen_batch_sizes.append(int(input_ids.shape[0]))
            return super().forward(input_ids, attention_mask)

    torch.manual_seed(0)
    enc = _ChunkCountingEncoder(vocab_size=256, hidden_size=16)
    model = RobustChunkDetector(enc, hidden_size=16, pooling="gated")

    chunks = torch.randint(2, 255, (2, 3, 12))
    token_mask = torch.ones((2, 3, 12), dtype=torch.long)
    token_mask[0, 1:, :] = 0
    token_mask[1, 2:, :] = 0
    valid_mask = torch.tensor([[True, False, False], [True, True, False]])

    pooled, weights = model.encode_pooled(chunks, token_mask, valid_mask)
    assert seen_batch_sizes == [3]

    # Must match encoding all 6 chunks followed by masked aggregation.
    full_emb = TinyEncoder.forward(enc, chunks.reshape(6, 12), token_mask.reshape(6, 12))
    ref_pooled, ref_weights = model.aggregator(full_emb.reshape(2, 3, 16), valid_mask)
    assert torch.allclose(pooled, ref_pooled, atol=1e-6)
    assert torch.allclose(weights, ref_weights, atol=1e-6)

    pooled.sum().backward()
    assert enc.embed.weight.grad is not None
