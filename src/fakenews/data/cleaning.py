"""Text normalization, dateline stripping, and shortcut masking utilities."""

from __future__ import annotations

import html
import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_DATELINE_RE = re.compile(
    r"^\s*[A-Z][A-Z\s.,/]{1,40}\((?:Reuters|AP|AFP|UPI|Bloomberg|CNN|FOX)\)\s*(?:--|—|-|:)?\s*"
)
_FILE_PHOTO_RE = re.compile(r"\(?\bFILE\s+PHOTO\b\)?", re.IGNORECASE)
_COPYRIGHT_RE = re.compile(
    r"\bCopyright\s+\d{4}\s+[^.]*\.\s*$", re.IGNORECASE
)
_WHITESPACE_RE = re.compile(r"\s+")

_PUBLISHERS_RE = re.compile(
    r"\b(?:Reuters|Associated Press|AP|AFP|UPI|Bloomberg|CNN|Fox News|BBC|"
    r"National Enquirer|Breitbart|InfoWars|MSNBC|CNBC|Politico|New York Times|"
    r"Washington Post|The Guardian)\b",
    re.IGNORECASE,
)
_CAPITALIZED_SPAN_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")

_UNICODE_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def clean_article(text: str) -> str:
    """Normalize punctuation/whitespace and strip common publisher shortcuts."""
    out = html.unescape(text).translate(_UNICODE_TRANS)
    out = _ZERO_WIDTH_RE.sub("", out)
    out = unicodedata.normalize("NFKC", out)
    out = _DATELINE_RE.sub("", out)
    out = _URL_RE.sub("", out)
    out = _FILE_PHOTO_RE.sub("", out)
    out = _COPYRIGHT_RE.sub("", out)
    return _WHITESPACE_RE.sub(" ", out).strip()


def mask_shortcuts(text: str) -> str:
    """Mask publisher names and multi-word capitalized entities for shortcut audits."""
    out = _PUBLISHERS_RE.sub("[PUB]", text)
    return _CAPITALIZED_SPAN_RE.sub("[ENT]", out)
