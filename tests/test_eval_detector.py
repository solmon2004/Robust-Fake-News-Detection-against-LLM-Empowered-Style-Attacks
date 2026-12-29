import json
import sys
from pathlib import Path

from transformers import RobertaConfig, RobertaModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from calibrate_onnx import calibrate_exported_onnx  # noqa: E402
from export_onnx import export_and_quantize  # noqa: E402
from train_detector import HFEncoder, RobustChunkDetector, _simple_hash_tokenize  # noqa: E402


def _make_dataset_jsonl(ds_dir: Path, source: str, n_per_class: int = 8) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    for split, prefix in (("train", "tr"), ("val", "va"), ("test", "te")):
        rows = []
        for label in (0, 1):
            for i in range(n_per_class):
                text = (
                    f"{source} {prefix} official routine briefing item {i} on budgets."
                    if label == 0
                    else f"{source} {prefix} shocking secret plot exposed item {i}!"
                )
                rows.append(
                    {
                        "article_id": f"{source}_{prefix}_{label}_{i}",
                        "source": source,
                        "label": label,
                        "text": text,
                    }
                )
        (ds_dir / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        if split == "test":
            for adv in ("A", "B", "C", "D"):
                adv_rows = [
                    {**r, "adv_set": adv, "text": f"Restyled {adv} {r['text']}"} for r in rows
                ]
                (ds_dir / f"test_adv_{adv}.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in adv_rows) + "\n", encoding="utf-8"
                )


def test_eval_detector_scores_all_views_b0_ci_and_saves_incrementally(tmp_path: Path) -> None:
    from eval_detector import evaluate_datasets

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
    export_dir = tmp_path / "export"
    export_and_quantize(
        det,
        output_dir=export_dir,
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

    proc_dir = tmp_path / "processed"
    _make_dataset_jsonl(proc_dir / "politifact", "politifact", n_per_class=8)
    _make_dataset_jsonl(proc_dir / "lun", "lun", n_per_class=8)
    val_rows = [
        json.loads(line)
        for line in (proc_dir / "lun" / "val.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    calibrate_exported_onnx(
        export_dir=export_dir,
        val_rows=val_rows,
        tokenize_fn=_simple_hash_tokenize,
        alpha=0.10,
        seed=42,
    )

    out_dir = tmp_path / "eval_out"
    report1 = evaluate_datasets(
        export_dir=export_dir,
        processed_dir=proc_dir,
        output_dir=out_dir,
        datasets=["politifact"],
        tokenize_fn=_simple_hash_tokenize,
        intra_op_threads=1,
        bootstrap_resamples=200,
        seed=42,
    )
    assert "politifact" in report1["datasets"]
    pf = report1["datasets"]["politifact"]
    for view in ("clean", "adv_A", "adv_B", "adv_C", "adv_D", "a5_dilution", "a6_noise"):
        assert view in pf["onnx_views"]
        v = pf["onnx_views"][view]
        for k in (
            "macro_f1",
            "ece",
            "coverage",
            "empty_rate",
            "ambiguous_rate",
            "abstention_rate",
            "selective_error_rate",
            "asr",
        ):
            assert k in v
        assert view in pf["b0_views"]
        assert set(pf["paired_bootstrap_vs_b0"][view]) == {"delta", "ci_low", "ci_high", "p_value"}
    assert "clean_real_fpr" in pf["onnx_views"]["clean"]
    assert "fake_recall" in pf["onnx_views"]["a5_dilution"]
    assert "a1_uasr" in pf and "all_attacks_uasr" in pf and "a1_max_drop" in pf

    # Incremental second call merges 'lun' without losing 'politifact'.
    report2 = evaluate_datasets(
        export_dir=export_dir,
        processed_dir=proc_dir,
        output_dir=out_dir,
        datasets=["lun"],
        tokenize_fn=_simple_hash_tokenize,
        intra_op_threads=1,
        bootstrap_resamples=200,
        seed=42,
    )
    assert set(report2["datasets"]) == {"politifact", "lun"}
    md = (out_dir / "eval_summary.md").read_text(encoding="utf-8")
    assert "politifact" in md and "lun" in md and "A5 Dilution" in md
