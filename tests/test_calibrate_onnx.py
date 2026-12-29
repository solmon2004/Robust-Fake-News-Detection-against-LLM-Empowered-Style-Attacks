import json
import sys
from pathlib import Path

import numpy as np
import pytest
from transformers import RobertaConfig, RobertaModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_onnx import export_and_quantize  # noqa: E402
from train_detector import HFEncoder, RobustChunkDetector, _simple_hash_tokenize  # noqa: E402


def _make_val_rows(n_per_source_label: int = 10) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source in ("lun", "politifact"):
        for label in (0, 1):
            for i in range(n_per_source_label):
                text = (
                    f"{source} official routine report item {i}."
                    if label == 0
                    else f"{source} shocking secret rumor item {i}!"
                )
                rows.append(
                    {
                        "article_id": f"{source}_{label}_{i}",
                        "source": source,
                        "label": label,
                        "text": text,
                    }
                )
    return rows


def test_calibrate_onnx_disjoint_split_updates_manifest_without_torch(tmp_path: Path) -> None:
    from calibrate_onnx import calibrate_exported_onnx, split_val_temp_cal

    cfg = RobertaConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    det = RobustChunkDetector(
        HFEncoder("tiny-local-roberta", backbone=RobertaModel(cfg)),
        hidden_size=32,
        pooling="gated",
    )
    out_dir = tmp_path / "export"
    export_and_quantize(
        det,
        output_dir=out_dir,
        source_checkpoint="tiny.pt",
        backbone="tiny-local-roberta",
        pooling="gated",
        chunk_size=16,
        stride=12,
        max_chunks=3,
        pad_id=1,
        vocab_size=256,
        bench_runs=2,
    )

    val_rows = _make_val_rows(n_per_source_label=8)  # 32 rows (< 100 -> small_val_warning)
    val_temp, val_cal = split_val_temp_cal(val_rows, seed=42)
    assert {r["article_id"] for r in val_temp}.isdisjoint({r["article_id"] for r in val_cal})
    assert len(val_temp) == 16 and len(val_cal) == 16

    # Reject forbidden split name (e.g. A1/A3/test) passed as calibration extra split.
    with pytest.raises(ValueError, match="val_clean"):
        calibrate_exported_onnx(
            export_dir=out_dir,
            val_rows=val_rows,
            tokenize_fn=_simple_hash_tokenize,
            alpha=0.10,
            seed=42,
            val_a2_rows=[{**val_rows[0], "split_name": "a3_qwen"}],
        )

    # Valid run with val_a2 extra rows updates serving_meta.json in place.
    val_a2 = [
        {**r, "split_name": "val_a2", "text": f"Rewritten neutral {r['text']}"}
        for r in val_cal[:6]
    ]
    updated = calibrate_exported_onnx(
        export_dir=out_dir,
        val_rows=val_rows,
        tokenize_fn=_simple_hash_tokenize,
        alpha=0.10,
        seed=42,
        val_a2_rows=val_a2,
    )
    saved = json.loads((out_dir / "serving_meta.json").read_text(encoding="utf-8"))
    assert saved == updated
    assert saved["temperature"] is not None and saved["temperature"] > 0.0
    assert saved["conformal_alpha"] == pytest.approx(0.10)
    assert 0.0 <= saved["conformal_q_hat"] <= 1.0
    assert saved["val_temp_n"] == 16
    assert saved["val_cal_n"] == 22  # 16 clean + 6 val_a2
    assert saved["val_disjoint"] is True
    assert saved["small_val_warning"] is True
    for k in (
        "coverage",
        "empty_rate",
        "ambiguous_rate",
        "abstention_rate",
        "selective_error_rate",
    ):
        assert k in saved["conformal_cal_metrics"]
    assert [r["alpha"] for r in saved["conformal_sweep"]] == [0.05, 0.10, 0.15, 0.20]


def test_numpy_chunk_parity_matches_torch_splitter() -> None:
    from calibrate_onnx import chunk_ids_numpy

    from fakenews.models.chunk_encoder import split_into_overlapping_chunks

    ids = list(range(5, 45))
    np_c, np_m, np_v = chunk_ids_numpy(ids, chunk_size=16, stride=12, max_chunks=3, pad_id=1)
    tc, tm, tv = split_into_overlapping_chunks(
        ids, chunk_size=16, stride=12, max_chunks=3, pad_id=1
    )
    assert np.array_equal(np_c, tc.numpy())
    assert np.array_equal(np_m, tm.numpy())
    assert np.array_equal(np_v, tv.numpy())
