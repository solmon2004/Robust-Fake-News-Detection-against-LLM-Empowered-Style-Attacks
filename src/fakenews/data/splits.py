"""Deterministic article IDs, deduplication, and leak-free grouped splitting."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_NORM_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ArticleRecord:
    article_id: str
    text: str
    label: int
    title: str = ""
    source: str = ""
    style: str = "original"


def _normalize_key(value: str) -> str:
    return _NORM_RE.sub(" ", value.strip().lower())


def make_article_id(title: str, text: str) -> str:
    """Return a stable 16-hex SHA-256 prefix over normalized title + body."""
    payload = f"{_normalize_key(title)}||{_normalize_key(text)}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def deduplicate_records(records: list[ArticleRecord]) -> list[ArticleRecord]:
    """Keep the first record for each unique normalized body or non-empty title."""
    seen_texts: set[str] = set()
    seen_titles: set[str] = set()
    kept: list[ArticleRecord] = []
    for rec in records:
        text_key = _normalize_key(rec.text)
        title_key = _normalize_key(rec.title)
        if text_key in seen_texts:
            continue
        if title_key and title_key in seen_titles:
            continue
        seen_texts.add(text_key)
        if title_key:
            seen_titles.add(title_key)
        kept.append(rec)
    return kept


def split_train_val_grouped(
    records: list[ArticleRecord],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[ArticleRecord], list[ArticleRecord]]:
    """Carve a stratified validation split grouped strictly by article_id."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    groups: dict[str, list[ArticleRecord]] = {}
    for rec in records:
        groups.setdefault(rec.article_id, []).append(rec)

    by_label: dict[int, list[str]] = {}
    for aid, items in sorted(groups.items()):
        by_label.setdefault(items[0].label, []).append(aid)

    rng = np.random.default_rng(seed)
    val_ids: set[str] = set()
    for _label, ids in sorted(by_label.items()):
        n_val = max(1, round(len(ids) * val_ratio)) if len(ids) > 1 else 0
        if n_val > 0:
            chosen = rng.choice(len(ids), size=n_val, replace=False)
            val_ids.update(ids[int(i)] for i in chosen)

    train: list[ArticleRecord] = []
    val: list[ArticleRecord] = []
    for rec in records:
        (val if rec.article_id in val_ids else train).append(rec)
    return train, val


def filter_test_overlaps(
    train: list[ArticleRecord],
    val: list[ArticleRecord],
    test: list[ArticleRecord],
    extra_train_val_texts: Sequence[str] = (),
) -> tuple[list[ArticleRecord], int]:
    """Drop test records colliding on article_id or text with train/val or their rewrites."""
    blocked_ids = {r.article_id for r in train} | {r.article_id for r in val}
    blocked_texts = (
        {_normalize_key(r.text) for r in train}
        | {_normalize_key(r.text) for r in val}
        | {_normalize_key(t) for t in extra_train_val_texts if t.strip()}
    )
    kept: list[ArticleRecord] = []
    dropped = 0
    for rec in test:
        if rec.article_id in blocked_ids or _normalize_key(rec.text) in blocked_texts:
            dropped += 1
        else:
            kept.append(rec)
    return kept, dropped


def assert_no_split_leakage(
    split_a: list[ArticleRecord],
    split_b: list[ArticleRecord],
    extra_a_texts: Sequence[str] = (),
    extra_b_texts: Sequence[str] = (),
) -> None:
    """Fail fast if two splits share any article_id or normalized original/rewrite text."""
    ids_a = {r.article_id for r in split_a}
    ids_b = {r.article_id for r in split_b}
    shared_ids = ids_a & ids_b
    if shared_ids:
        raise ValueError(f"Cross-split article_id leakage detected: {sorted(shared_ids)[:3]}")

    texts_a = {_normalize_key(r.text) for r in split_a} | {
        _normalize_key(t) for t in extra_a_texts if t.strip()
    }
    texts_b = {_normalize_key(r.text) for r in split_b} | {
        _normalize_key(t) for t in extra_b_texts if t.strip()
    }
    shared_texts = texts_a & texts_b
    if shared_texts:
        raise ValueError(f"Cross-split text leakage detected ({len(shared_texts)} duplicates)")
