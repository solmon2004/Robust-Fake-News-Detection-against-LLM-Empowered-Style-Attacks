"""A6 deterministic surface noise: typos, Unicode homoglyphs, and copy-paste debris."""

from __future__ import annotations

import unicodedata

import numpy as np

_HOMOGLYPHS = {
    "a": "\u0430",  # Cyrillic a
    "e": "\u0435",  # Cyrillic e
    "o": "\u043e",  # Cyrillic o
    "c": "\u0441",  # Cyrillic c
}

# Broad Cyrillic/Greek confusable table covering A6 and common spoofing glyphs.
_CONFUSABLE_MAP = {
    ord(v): k for k, v in _HOMOGLYPHS.items()
} | {
    ord("\u0440"): "p",  # Cyrillic er
    ord("\u0445"): "x",  # Cyrillic ha
    ord("\u0456"): "i",  # Cyrillic byelorussian-ukrainian i
    ord("\u0443"): "y",  # Cyrillic u
    ord("\u0410"): "A",  # Cyrillic A
    ord("\u0412"): "B",  # Cyrillic Ve
    ord("\u0415"): "E",  # Cyrillic Ie
    ord("\u041a"): "K",  # Cyrillic Ka
    ord("\u041c"): "M",  # Cyrillic Em
    ord("\u041d"): "H",  # Cyrillic En
    ord("\u041e"): "O",  # Cyrillic O
    ord("\u0420"): "P",  # Cyrillic Er
    ord("\u0421"): "C",  # Cyrillic Es
    ord("\u0422"): "T",  # Cyrillic Te
    ord("\u0425"): "X",  # Cyrillic Ha
    ord("\u03b1"): "a",  # Greek alpha
    ord("\u03bf"): "o",  # Greek omicron
    ord("\u03c1"): "p",  # Greek rho
    ord("\u200b"): None,  # Zero-width space
    ord("\u200c"): None,  # Zero-width non-joiner
    ord("\u200d"): None,  # Zero-width joiner
    ord("\ufeff"): None,  # Byte-order mark
    ord("\u00ad"): None,  # Soft hyphen
}


def normalize_confusables(text: str) -> str:
    """Normalize NFKC compatibility forms, strip zero-width chars, and fold common homoglyphs."""
    return unicodedata.normalize("NFKC", text).translate(_CONFUSABLE_MAP)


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
