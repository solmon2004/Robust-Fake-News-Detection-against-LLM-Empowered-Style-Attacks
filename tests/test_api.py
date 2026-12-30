from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient


class _FakePredictor:
    def __init__(self) -> None:
        self.last_text = ""
        self.meta: dict[str, Any] = {
            "serving_mode": "chunked_encoder_numpy_head",
            "backbone": "roberta-base",
            "pooling": "gated",
            "chunk_size": 384,
            "stride": 256,
            "max_chunks": 3,
            "temperature": 0.59,
            "conformal_alpha": 0.10,
            "conformal_q_hat": 0.0024,
            "val_cal_a2_n": 0,
            "conformal_sweep": [
                {"alpha": 0.05, "q_hat": 0.0078},
                {"alpha": 0.10, "q_hat": 0.0024},
                {"alpha": 0.15, "q_hat": 0.0018},
                {"alpha": 0.20, "q_hat": 0.0017},
            ],
        }

    def predict(self, text: str, *, alpha: float = 0.10) -> dict[str, Any]:
        self.last_text = text
        is_fake = "shocking" in text.lower() or "secret" in text.lower()
        p_fake = 0.998 if is_fake else 0.002
        p_real = 1.0 - p_fake
        return {
            "verdict": "FAKE" if is_fake else "REAL",
            "predictedLabel": "FAKE" if is_fake else "REAL",
            "predictionSet": ["FAKE"] if is_fake else ["REAL"],
            "probabilities": {"real": p_real, "fake": p_fake},
            "rawLogits": [-2.0, 2.0] if is_fake else [2.0, -2.0],
            "temperature": 0.59,
            "conformalAlpha": alpha,
            "conformalQHat": 0.0024,
            "calibrationNote": "Calibrated on clean validation only (val_cal_a2_n=0).",
            "latencyMs": 12.5,
            "numValidChunks": 1,
            "maxChunks": 3,
            "rssMb": 250.0,
            "chunks": [
                {
                    "index": 0,
                    "tokenCount": 24,
                    "attentionWeight": 1.0,
                    "deltaFakeProb": 0.0,
                    "snippet": text[:120],
                }
            ],
        }


def test_api_contracts_validation_and_torch_free(tmp_path: Path) -> None:
    from fakenews.api.app import create_app

    # Verify in a clean subprocess so prior pytest modules cannot mask imports.
    subprocess.check_call(
        [
            sys.executable,
            "-c",
            "import sys; import fakenews.api.app; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
        ]
    )

    fake = _FakePredictor()
    app = create_app(model_dir=tmp_path, predictor=fake, load_real_model=False)
    client = TestClient(app)

    health = client.get("/v1/health")
    assert health.status_code == 200
    h = health.json()
    assert h["status"] == "ok"
    assert h["modelLoaded"] is True
    assert h["pooling"] == "gated"

    # Gallery contains curated synthetic demo samples.
    gallery = client.get("/v1/gallery")
    assert gallery.status_code == 200
    samples = gallery.json()["samples"]
    assert len(samples) >= 6
    sample_id = samples[0]["id"]

    # Valid verify call.
    verify = client.post(
        "/v1/verify",
        json={"text": "Officials published the quarterly budget update on Tuesday.", "alpha": 0.10},
    )
    assert verify.status_code == 200
    body = verify.json()
    assert body["verdict"] in ("REAL", "FAKE", "ABSTAIN", "AMBIGUOUS")
    assert set(body["probabilities"]) == {"real", "fake"}
    assert len(body["chunks"]) == 1

    # Boundary validation uses consistent structured error envelope.
    bad_short = client.post("/v1/verify", json={"text": "short"})
    assert bad_short.status_code == 422
    assert "error" in bad_short.json()
    assert bad_short.json()["error"]["code"] == "VALIDATION_ERROR"

    bad_ws = client.post("/v1/verify", json={"text": " " * 20})
    assert bad_ws.status_code == 422
    assert bad_ws.json()["error"]["code"] == "VALIDATION_ERROR"

    bad_alpha = client.post(
        "/v1/verify",
        json={"text": "Officials published the quarterly budget update on Tuesday.", "alpha": 0.33},
    )
    assert bad_alpha.status_code == 422

    # Attack sandbox accepts curated IDs only and runs deterministic transforms.
    atk = client.post("/v1/attack-sample", json={"sampleId": sample_id, "attack": "a5_dilution"})
    assert atk.status_code == 200
    ab = atk.json()
    assert ab["sampleId"] == sample_id
    assert len(ab["attackedText"]) > len(ab["originalText"])
    assert "deltaFakeProb" in ab and "flippedVerdict" in ab

    atk_noise = client.post("/v1/attack-sample", json={"sampleId": sample_id, "attack": "a6_noise"})
    assert atk_noise.status_code == 200

    atk_404 = client.post(
        "/v1/attack-sample", json={"sampleId": "nonexistent-id", "attack": "a6_noise"}
    )
    assert atk_404.status_code == 404
    assert atk_404.json()["error"]["code"] == "SAMPLE_NOT_FOUND"

    # Verify optional normalizeHomoglyphs folds Cyrillic confusables before inference.
    spoof_resp = client.post(
        "/v1/verify",
        json={
            "text": "Th\u0435 \u0430g\u0435n\u0441y \u0430pproved the budg\u0435t report.",
            "alpha": 0.10,
            "normalizeHomoglyphs": True,
        },
    )
    assert spoof_resp.status_code == 200
    assert fake.last_text == "The agency approved the budget report."

    # Benchmarks endpoint exposes verified Phase 0 + Step 3-6 metadata even before eval finishes.
    bench = client.get("/v1/benchmarks")
    assert bench.status_code == 200
    bj = bench.json()
    assert len(bj["dataAudit"]) == 3
    assert len(bj["lunAblation"]) == 5
    assert bj["unifiedVal"]["bestValF1"] > 0.9
