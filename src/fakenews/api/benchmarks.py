"""Verified Phase 0-3 benchmark records merged with live serving_meta.json and eval_report.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Verified Phase 0 data hygiene audit and raw-split B0 TF-IDF baseline.
DATA_AUDIT: list[dict[str, Any]] = [
    {
        "dataset": "PolitiFact",
        "rawTrain": 360,
        "rawTest": 90,
        "train": 296,
        "val": 53,
        "test": 88,
        "testOverlapsDropped": 2,
        "postDedupOverlap": "0 / 0 / 0",
        "b0CleanF1": 0.8887,
        "b0WorstA1F1": 0.6961,
        "shortcutProbeRawF1": 0.7816,
        "shortcutProbeCleanedF1": 0.7059,
    },
    {
        "dataset": "GossipCop",
        "rawTrain": 6332,
        "rawTest": 1584,
        "train": 5149,
        "val": 908,
        "test": 1461,
        "testOverlapsDropped": 68,
        "postDedupOverlap": "0 / 0 / 0",
        "b0CleanF1": 0.7497,
        "b0WorstA1F1": 0.7107,
        "shortcutProbeRawF1": 0.5744,
        "shortcutProbeCleanedF1": 0.5787,
    },
    {
        "dataset": "LUN",
        "rawTrain": 6000,
        "rawTest": 1500,
        "train": 5082,
        "val": 896,
        "test": 1498,
        "testOverlapsDropped": 0,
        "postDedupOverlap": "0 / 0 / 0",
        "b0CleanF1": 0.8437,
        "b0WorstA1F1": 0.6116,
        "shortcutProbeRawF1": 0.8184,
        "shortcutProbeCleanedF1": 0.8191,
    },
]

# Verified Step 3 Colab T4 LUN ablation matrix (clean LUN val, n=896).
LUN_ABLATION: list[dict[str, Any]] = [
    {
        "run": "b1_vanilla",
        "pooling": "soft",
        "objective": "CE only",
        "bestValF1": 0.9989,
        "cleanFpr": 0.0,
        "finalTrainLoss": 0.1204,
        "epochSeconds": 262.6,
    },
    {
        "run": "b3_attr_on",
        "pooling": "soft",
        "objective": "Worst + JSD + attr(0.2)",
        "bestValF1": 0.9978,
        "cleanFpr": 0.0045,
        "finalTrainLoss": 0.3305,
        "epochSeconds": 527.2,
    },
    {
        "run": "b3_attr_off",
        "pooling": "soft",
        "objective": "Worst + JSD (attr=0)",
        "bestValF1": 0.9978,
        "cleanFpr": 0.0,
        "finalTrainLoss": 0.2707,
        "epochSeconds": 526.5,
    },
    {
        "run": "final_gated",
        "pooling": "gated",
        "objective": "Worst + JSD + GRL + A5(0.2)",
        "bestValF1": 0.9967,
        "cleanFpr": 0.0067,
        "finalTrainLoss": 0.3987,
        "epochSeconds": 542.6,
    },
    {
        "run": "final_max",
        "pooling": "max",
        "objective": "Worst + JSD + GRL + A5(0.2)",
        "bestValF1": 0.9978,
        "cleanFpr": 0.0022,
        "finalTrainLoss": 0.3969,
        "epochSeconds": 541.4,
    },
]

# Verified Step 4 unified deployment checkpoint (lun + politifact, gated pooling, seed 42).
UNIFIED_VAL: dict[str, Any] = {
    "checkpoint": "unified_lun_pf_seed42/best.pt",
    "datasets": ["lun", "politifact"],
    "pooling": "gated",
    "bestValF1": 0.9611,
    "pooledValF1": 0.9937,
    "cleanFpr": 0.0042,
    "perDataset": {
        "lun": {"macroF1": 0.9978, "cleanFpr": 0.0022},
        "politifact": {"macroF1": 0.9245, "cleanFpr": 0.0385},
    },
}


def load_benchmarks_payload(model_dir: Path, serving_meta: dict[str, Any]) -> dict[str, Any]:
    eval_path = model_dir / "eval_out" / "eval_report.json"
    eval_report: dict[str, Any] | None = None
    if eval_path.is_file():
        eval_report = json.loads(eval_path.read_text(encoding="utf-8"))

    return {
        "dataAudit": DATA_AUDIT,
        "lunAblation": LUN_ABLATION,
        "unifiedVal": UNIFIED_VAL,
        "servingMeta": serving_meta,
        "evalReport": eval_report,
        "evalPending": eval_report is None,
    }
