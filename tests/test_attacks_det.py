from fakenews.attacks.dilution import apply_dilution_attack
from fakenews.attacks.noise import apply_surface_noise


def test_dilution_attack_prepends_500_plus_filler_words_and_preserves_claim() -> None:
    claim = "Senator Vance announced a secret 900 million dollar merger yesterday."
    fillers = [
        "Local transit officials completed scheduled track inspections across northern stations."
    ]
    diluted = apply_dilution_attack(claim, fillers=fillers, min_filler_words=520)
    assert diluted.endswith(claim)
    prefix = diluted[: -len(claim)]
    assert len(prefix.split()) >= 520


def test_surface_noise_is_deterministic_and_mutates_text() -> None:
    text = "The committee approved the annual infrastructure budget on Tuesday morning."
    noisy_a = apply_surface_noise(text, seed=42)
    noisy_b = apply_surface_noise(text, seed=42)
    assert noisy_a == noisy_b
    assert noisy_a != text
    assert len(noisy_a.strip()) > 0


def test_normalize_confusables_restores_homoglyphs_and_strips_zero_width() -> None:
    from fakenews.attacks.noise import normalize_confusables

    clean = "The agency approved the budget statement on Tuesday."
    spoofed = (
        "Th\u0435 \u0430g\u0435n\u0441y \u200b\u0430ppr\u043eved th\u0435 "
        "budg\u0435t st\u0430t\u0435m\u0435nt \u043en Tu\u0435sd\u0430y."
    )
    assert normalize_confusables(spoofed) == clean
    # Fullwidth ASCII via NFKC + uppercase Cyrillic confusable.
    assert normalize_confusables("\uff28\uff45llo \u0410lpha\ufeff") == "Hello Alpha"


def test_sample_liar2_binary_drops_ambiguous_and_balances_classes(tmp_path: object) -> None:
    import csv
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_batch_a import sample_liar2_binary

    csv_path = Path(str(tmp_path)) / "liar2.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "label", "statement"])
        for i in range(6):
            w.writerow([f"r{i}", i, f"Statement for label {i}."])
        for i in range(4):
            w.writerow([f"f{i}", 0, f"Extra fake statement {i}."])
            w.writerow([f"t{i}", 5, f"Extra real statement {i}."])

    sampled = sample_liar2_binary(csv_path, per_class=3, seed=42)
    assert len(sampled) == 6
    assert sum(1 for r in sampled if r["label"] == 1) == 3
    assert sum(1 for r in sampled if r["label"] == 0) == 3
    assert all(r["liar2_label"] in {0, 1, 4, 5} for r in sampled)
