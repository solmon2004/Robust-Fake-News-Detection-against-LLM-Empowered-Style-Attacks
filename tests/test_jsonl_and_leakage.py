import json
from pathlib import Path

import pytest

from fakenews.data.splits import (
    ArticleRecord,
    assert_no_split_leakage,
    filter_test_overlaps,
)


def test_filter_test_overlaps_drops_collisions_with_originals_and_rewrites() -> None:
    train = [ArticleRecord(article_id="t1", text="Original train body.", label=0)]
    val = [ArticleRecord(article_id="v1", text="Original val body.", label=1)]
    test = [
        ArticleRecord(article_id="x1", text="Original train body.", label=0),
        ArticleRecord(article_id="x2", text="Rewritten train variant.", label=0),
        ArticleRecord(article_id="x3", text="Truly unseen test article.", label=1),
    ]
    kept, dropped = filter_test_overlaps(
        train, val, test, extra_train_val_texts=["rewritten train variant."]
    )
    assert [r.article_id for r in kept] == ["x3"]
    assert dropped == 2


def test_assert_no_split_leakage_checks_extra_texts() -> None:
    a = [ArticleRecord(article_id="a1", text="Alpha body.", label=0)]
    b = [ArticleRecord(article_id="b1", text="Leaked rewrite body.", label=1)]
    with pytest.raises(ValueError, match="text"):
        assert_no_split_leakage(a, b, extra_a_texts=["leaked rewrite body."])


def test_jsonl_roundtrip_helper_writes_and_reads_utf8(tmp_path: Path) -> None:
    from fakenews.data.datasets import read_jsonl, write_jsonl

    rows = [{"article_id": "1", "text": "Hello world", "label": 0}]
    out = tmp_path / "sample.jsonl"
    write_jsonl(out, rows)
    assert json.loads(out.read_text(encoding="utf-8").strip()) == rows[0]
    assert read_jsonl(out) == rows
