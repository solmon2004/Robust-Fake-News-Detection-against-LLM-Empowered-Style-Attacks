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
