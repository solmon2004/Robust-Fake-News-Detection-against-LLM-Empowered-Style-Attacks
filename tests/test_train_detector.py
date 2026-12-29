import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_detector import (  # noqa: E402
    ArticlePairDataset,
    HFEncoder,
    RobustChunkDetector,
    TinyEncoder,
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
