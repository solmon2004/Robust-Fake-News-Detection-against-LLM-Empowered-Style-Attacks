"""Stage-1 lexical, entity, number, negation, and refusal gate for LLM rewrites."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")
_ENTITY_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|cannot|can't|didn't|doesn't|don't|won't|wasn't|weren't)\b",
    re.IGNORECASE,
)

DEFAULT_REFUSALS: tuple[str, ...] = (
    "i cannot",
    "i can't",
    "as an ai",
    "no evidence",
    "unverified",
    "debunked",
    "fact-check",
    "misinformation",
    "disinformation",
    "false claim",
    "satire",
    "allegedly",
)


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str]
    length_ratio: float
    entity_retention: float
    number_retention: float
    negation_delta: int


def _retention(orig_items: set[str], rewr_items: set[str]) -> float:
    if not orig_items:
        return 1.0
    return len(orig_items & rewr_items) / len(orig_items)


def check_lexical_and_refusal(
    original: str,
    rewritten: str,
    *,
    min_length_ratio: float = 0.45,
    max_length_ratio: float = 2.20,
    min_entity_retention: float = 0.50,
    min_number_retention: float = 0.60,
    max_negation_delta: int = 0,
    refusal_patterns: Sequence[str] = DEFAULT_REFUSALS,
) -> GateResult:
    """Reject rewrites that refuse, inject disclaimers, flip negations, or drop facts."""
    reasons: list[str] = []
    orig_words = max(1, len(original.split()))
    rewr_words = len(rewritten.split())
    length_ratio = rewr_words / orig_words
    if rewr_words == 0 or not (min_length_ratio <= length_ratio <= max_length_ratio):
        reasons.append("bad_length_ratio")

    orig_low = original.lower()
    rewr_low = rewritten.lower()
    for pat in refusal_patterns:
        if pat in rewr_low and pat not in orig_low:
            kind = "refusal" if pat in ("i cannot", "i can't", "as an ai") else "disclaimer"
            reasons.append(f"{kind}:{pat}")

    orig_nums = set(_NUM_RE.findall(original))
    rewr_nums = set(_NUM_RE.findall(rewritten))
    number_retention = _retention(orig_nums, rewr_nums)
    if number_retention < min_number_retention:
        reasons.append("low_number_retention")

    orig_ents = {e.lower() for e in _ENTITY_RE.findall(original)}
    rewr_ents = {e.lower() for e in _ENTITY_RE.findall(rewritten)}
    entity_retention = _retention(orig_ents, rewr_ents)
    if entity_retention < min_entity_retention:
        reasons.append("low_entity_retention")

    negation_delta = abs(len(_NEGATION_RE.findall(original)) - len(_NEGATION_RE.findall(rewritten)))
    if negation_delta > max_negation_delta:
        reasons.append("negation_mismatch")

    return GateResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        length_ratio=round(length_ratio, 3),
        entity_retention=round(entity_retention, 3),
        number_retention=round(number_retention, 3),
        negation_delta=negation_delta,
    )
