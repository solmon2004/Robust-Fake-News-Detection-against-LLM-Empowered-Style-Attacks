from fakenews.data.shortcut_audit import extract_style_features, run_shortcut_probe


def test_extract_style_features_returns_fixed_vector_length() -> None:
    feats = extract_style_features("SHOCKING!! Read NOW at 100%!!!")
    assert len(feats) == 6
    assert feats[1] > 0.0  # exclamation density
    assert feats[3] > 0.0  # uppercase ratio


def test_shortcut_probe_detects_obvious_style_leakage() -> None:
    raw_texts = [f"SHOCKING BREAKING ALERT #{i}!!! WOW!!!" for i in range(20)] + [
        f"Officials issued a routine statement on item {i}." for i in range(20)
    ]
    labels = [1] * 20 + [0] * 20
    metrics = run_shortcut_probe(raw_texts, labels, seed=42)
    assert metrics["macro_f1"] > 0.9
    assert metrics["auroc"] > 0.9
