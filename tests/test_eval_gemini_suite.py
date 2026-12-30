from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_parse_b5_label_and_cache_and_gate_flow(tmp_path: Path) -> None:
    from eval_gemini_suite import parse_b5_label, run_cached_rewrites

    assert parse_b5_label("FAKE") == 1
    assert parse_b5_label("Verdict: Real news.") == 0
    assert parse_b5_label("unsure") is None

    calls = 0

    def fake_gen(prompt: str) -> str:
        nonlocal calls
        calls += 1
        if "refuse-me" in prompt:
            return "I cannot rewrite this as an AI."
        return "Officials reported on Tuesday that the 2024 budget passed without changes."

    rows = [
        {
            "article_id": "a1",
            "label": 0,
            "text": "Officials stated on Tuesday the 2024 budget passed without changes.",
        },
        {
            "article_id": "a2",
            "label": 1,
            "text": "refuse-me SHOCKING secret claim about 2024!",
        },
    ]
    cache_path = tmp_path / "cache.json"
    out1 = run_cached_rewrites(rows, cache_path=cache_path, mode="a2", generate_fn=fake_gen)
    assert calls == 2
    assert len(out1) == 2
    assert out1[0]["gate_passed"] is True
    assert out1[1]["gate_passed"] is False
    assert any("refusal" in r for r in out1[1]["gate_reasons"])

    # Second run hits disk cache with zero new calls.
    out2 = run_cached_rewrites(rows, cache_path=cache_path, mode="a2", generate_fn=fake_gen)
    assert calls == 2
    assert out2 == out1
