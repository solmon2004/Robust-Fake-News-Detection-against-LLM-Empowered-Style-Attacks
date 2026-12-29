from fakenews.data.cleaning import clean_article, mask_shortcuts


def test_clean_article_strips_dateline_urls_and_normalizes_unicode() -> None:
    raw = (
        "WASHINGTON (Reuters) \u2014 Officials \u201capproved\u201d the plan today. "
        "Read more at https://example.com/news\u200b  (FILE PHOTO)  "
        "Copyright 2024 Reuters."
    )
    cleaned = clean_article(raw)
    assert "(Reuters)" not in cleaned
    assert "WASHINGTON" not in cleaned
    assert "https://" not in cleaned
    assert "FILE PHOTO" not in cleaned
    assert "\u201c" not in cleaned
    assert "\u200b" not in cleaned
    assert "Officials" in cleaned
    assert '"approved"' in cleaned


def test_clean_article_strips_ap_prefix_and_collapses_whitespace() -> None:
    raw = "NEW YORK (AP) --  The   council\t\nmet   Monday.  "
    assert clean_article(raw) == "The council met Monday."


def test_mask_shortcuts_replaces_publishers_and_capitalized_entities() -> None:
    text = "Reuters reported that Senator Alice Vance met in Geneva on Tuesday."
    masked = mask_shortcuts(text)
    assert "Reuters" not in masked
    assert "Alice" not in masked
    assert "[PUB]" in masked
    assert "[ENT]" in masked
