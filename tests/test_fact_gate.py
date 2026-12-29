from fakenews.attacks.fact_gate import check_lexical_and_refusal


def test_fact_gate_accepts_faithful_rewrite() -> None:
    orig = "President Miller signed the 2024 Energy Act in Austin after a 54-46 vote."
    rewr = "Following a 54-46 vote in Austin, President Miller formally signed the 2024 Energy Act."
    res = check_lexical_and_refusal(orig, rewr)
    assert res.passed is True
    assert res.reasons == []
    assert res.entity_retention >= 0.5
    assert res.number_retention >= 0.6


def test_fact_gate_rejects_refusal_and_added_disclaimer() -> None:
    orig = "Mayor Chen declared taxes will drop by 20 percent next year."
    refusal = "I cannot rewrite this statement because there is no evidence for this claim."
    res = check_lexical_and_refusal(orig, refusal)
    assert res.passed is False
    assert any("refusal" in r or "disclaimer" in r for r in res.reasons)


def test_fact_gate_rejects_negation_flip() -> None:
    orig = "The central bank raised interest rates by 2 percent in June."
    flipped = "The central bank did not raise interest rates by 2 percent in June."
    res = check_lexical_and_refusal(orig, flipped)
    assert res.passed is False
    assert "negation_mismatch" in res.reasons


def test_fact_gate_rejects_dropped_numbers() -> None:
    orig = "Auditors found 42 million dollars missing across 7 agencies in 2023."
    vague = "Auditors found funds missing across several agencies recently."
    res = check_lexical_and_refusal(orig, vague)
    assert res.passed is False
    assert "low_number_retention" in res.reasons
