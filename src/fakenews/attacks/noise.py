"""A6 deterministic surface noise: typos, Unicode homoglyphs, and copy-paste debris."""

from __future__ import annotations

import numpy as np

_HOMOGLYPHS = {
    "a": "\u0430",  # Cyrillic a
    "e": "\u0435",  # Cyrillic e
    "o": "\u043e",  # Cyrillic o
    "c": "\u0441",  # Cyrillic c
}


def apply_surface_noise(
    text: str,
    seed: int = 42,
    typo_rate: float = 0.08,
    homoglyph_rate: float = 0.08,
) -> str:
    """Inject reproducible character swaps, homoglyphs, and minor whitespace debris."""
    rng = np.random.default_rng(seed)
    words = text.split()
    out: list[str] = []
    mutated = False
    for word in words:
        chars = list(word)
        if len(chars) >= 4 and rng.random() < typo_rate:
            pos = int(rng.integers(1, len(chars) - 2))
            chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
            mutated = True
        elif rng.random() < homoglyph_rate:
            for i, ch in enumerate(chars):
                if ch in _HOMOGLYPHS:
                    chars[i] = _HOMOGLYPHS[ch]
                    mutated = True
                    break
        out.append("".join(chars))
    if not mutated and out:
        for wi, word in enumerate(out):
            for ci, ch in enumerate(word):
                if ch in _HOMOGLYPHS:
                    out[wi] = word[:ci] + _HOMOGLYPHS[ch] + word[ci + 1 :]
                    return " ".join(out)
    return " ".join(out)
