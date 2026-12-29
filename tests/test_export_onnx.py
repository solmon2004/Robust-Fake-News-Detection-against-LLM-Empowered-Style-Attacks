import json
import sys
from pathlib import Path

import onnx
from transformers import RobertaConfig, RobertaModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from export_onnx import export_and_quantize  # noqa: E402
from train_detector import HFEncoder, RobustChunkDetector  # noqa: E402


def test_export_onnx_strips_training_heads_and_passes_parity_and_int8(tmp_path: Path) -> None:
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
    detector = RobustChunkDetector(encoder, hidden_size=encoder.hidden_size, pooling="gated")

    out_dir = tmp_path / "onnx_out"
    manifest = export_and_quantize(
        detector,
        output_dir=out_dir,
        source_checkpoint="tiny_test.pt",
        backbone="tiny-local-roberta",
        pooling="gated",
        chunk_size=16,
        stride=12,
        max_chunks=3,
        pad_id=1,
        vocab_size=256,
        max_parity_diff=1e-4,
        bench_runs=3,
    )

    assert (out_dir / "encoder_fp32.onnx").is_file()
    assert (out_dir / "encoder_int8.onnx").is_file()
    assert (out_dir / "head_weights.npz").is_file()
    assert (out_dir / "serving_meta.json").is_file()

    # Verify training-only heads and aggregator were stripped from the encoder ONNX graph.
    model = onnx.load(str(out_dir / "encoder_fp32.onnx"))
    init_names = [init.name for init in model.graph.initializer]
    input_names = [inp.name for inp in model.graph.input]
    output_names = [out.name for out in model.graph.output]
    assert input_names == ["input_ids", "attention_mask"]
    assert output_names == ["cls_embedding"]
    assert not any(
        tok in n for n in init_names for tok in ("style_head", "attr_head", "grl", "veracity_head")
    )

    saved = json.loads((out_dir / "serving_meta.json").read_text(encoding="utf-8"))
    assert saved == manifest
    assert saved["serving_mode"] == "chunked_encoder_numpy_head"
    assert saved["int8_onnx"] == "encoder_int8.onnx"
    assert saved["head_weights"] == "head_weights.npz"
    assert saved["parity_max_abs_diff"] < 1e-4
    assert 0.0 <= saved["int8_class_agreement"] <= 1.0
    assert saved["int8_max_prob_drift"] < 0.25
    assert saved["subprocess_rss_peak_mb"] > 0.0
    assert saved["subprocess_rss_peak_mb"] < 300.0
    assert saved["temperature"] is None
    assert saved["conformal_q_hat"] is None
