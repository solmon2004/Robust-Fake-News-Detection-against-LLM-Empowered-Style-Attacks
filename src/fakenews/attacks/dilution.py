"""A5 dilution and truncation attack: prepend neutral context past 512 tokens."""

from __future__ import annotations

from collections.abc import Sequence

DEFAULT_FILLERS: tuple[str, ...] = (
    "Regional transit officials released their quarterly maintenance ledger on Tuesday "
    "detailing routine inspections across commuter rail corridors and bridge approaches.",
    "Municipal librarians reported steady attendance during archival workshops where "
    "residents reviewed scanned maps, census index cards, and public blueprints.",
    "Meteorological stations recorded average seasonal temperatures and moderate pressure "
    "while agricultural offices published standard weekly soil moisture readings.",
)


def apply_dilution_attack(
    text: str,
    fillers: Sequence[str] = DEFAULT_FILLERS,
    min_filler_words: int = 520,
) -> str:
    """Prepend neutral filler paragraphs until the prefix reaches min_filler_words."""
    if not fillers:
        raise ValueError("fillers must contain at least one paragraph")
    chunks: list[str] = []
    word_count = 0
    idx = 0
    while word_count < min_filler_words:
        para = fillers[idx % len(fillers)].strip()
        chunks.append(para)
        word_count += len(para.split())
        idx += 1
    return "\n\n".join(chunks) + "\n\n" + text
