import pytest

from fakenews.data.splits import (
    ArticleRecord,
    assert_no_split_leakage,
    deduplicate_records,
    make_article_id,
    split_train_val_grouped,
)


def test_make_article_id_is_stable_across_whitespace_and_case() -> None:
    a = make_article_id("Breaking  News", "The bill passed.")
    b = make_article_id("breaking news", "the bill passed.")
    assert a == b
    assert len(a) == 16


def test_deduplicate_records_drops_exact_and_title_duplicates() -> None:
    records = [
        ArticleRecord(
            article_id="1", text="Same body text here for test.", label=0, title="Title A"
        ),
        ArticleRecord(
            article_id="2", text="Same body text here for test.", label=0, title="Other"
        ),
        ArticleRecord(
            article_id="3", text="Completely different body text.", label=1, title="title a"
        ),
        ArticleRecord(
            article_id="4", text="Unique real article content now.", label=0, title="Title B"
        ),
    ]
    deduped = deduplicate_records(records)
    assert [r.article_id for r in deduped] == ["1", "4"]


def test_split_train_val_grouped_keeps_labels_stratified_and_zero_overlap() -> None:
    records = [
        ArticleRecord(article_id=f"r{i}", text=f"Real article number {i} content.", label=0)
        for i in range(20)
    ] + [
        ArticleRecord(article_id=f"f{i}", text=f"Fake article number {i} content.", label=1)
        for i in range(20)
    ]
    train, val = split_train_val_grouped(records, val_ratio=0.2, seed=42)
    assert len(train) == 32
    assert len(val) == 8
    assert sum(r.label for r in val) == 4
    assert_no_split_leakage(train, val)

    train2, val2 = split_train_val_grouped(records, val_ratio=0.2, seed=42)
    assert [r.article_id for r in val] == [r.article_id for r in val2]
    assert [r.article_id for r in train] == [r.article_id for r in train2]


def test_assert_no_split_leakage_raises_on_shared_article_id_or_text() -> None:
    r1 = ArticleRecord(article_id="dup", text="Alpha beta gamma delta.", label=0)
    r2 = ArticleRecord(article_id="dup", text="Rewritten alpha beta gamma.", label=0)
    with pytest.raises(ValueError, match="article_id"):
        assert_no_split_leakage([r1], [r2])

    r3 = ArticleRecord(article_id="a", text="Exact duplicate across splits.", label=0)
    r4 = ArticleRecord(article_id="b", text="exact duplicate across splits.", label=0)
    with pytest.raises(ValueError, match="text"):
        assert_no_split_leakage([r3], [r4])
