"""Download upstream benchmark files once, convert .pkl -> JSONL, and audit leakage."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

from fakenews.data.cleaning import clean_article, mask_shortcuts
from fakenews.data.datasets import (
    load_attribution_pair,
    load_sheepdog_articles,
    load_sheepdog_reframings,
    write_jsonl,
)
from fakenews.data.shortcut_audit import run_shortcut_probe
from fakenews.data.splits import (
    ArticleRecord,
    assert_no_split_leakage,
    filter_test_overlaps,
    make_article_id,
    split_train_val_grouped,
)

RAW_BASE = "https://raw.githubusercontent.com/jiayingwu19/SheepDog/main/data"
ADV_SETS = ("A", "B", "C", "D")


def _download_file(rel_path: str, raw_dir: Path) -> Path:
    dest = raw_dir / rel_path
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{RAW_BASE}/{rel_path}", dest)
    return dest


def download_dataset(name: str, raw_dir: Path) -> None:
    rels = [
        f"news_articles/{name}_train.pkl",
        f"news_articles/{name}_test.pkl",
        *(f"adversarial_test/{name}_test_adv_{a}.pkl" for a in ADV_SETS),
        *(
            f"reframings/{name}_train_{s}.pkl"
            for s in ("objective", "neutral", "emotionally_triggering", "sensational")
        ),
        f"veracity_attributions/{name}_fake_standards_objective_emotionally_triggering.pkl",
        f"veracity_attributions/{name}_fake_standards_neutral_sensational.pkl",
    ]
    for rel in rels:
        _download_file(rel, raw_dir)


def _dedupe_with_indices(records: list[ArticleRecord]) -> tuple[list[ArticleRecord], list[int]]:
    seen_texts: set[str] = set()
    kept: list[ArticleRecord] = []
    kept_idx: list[int] = []
    for idx, rec in enumerate(records):
        key = " ".join(rec.text.strip().lower().split())
        if key in seen_texts:
            continue
        seen_texts.add(key)
        kept.append(rec)
        kept_idx.append(idx)
    return kept, kept_idx


def _norm_set(texts: list[str]) -> set[str]:
    return {" ".join(t.strip().lower().split()) for t in texts if t.strip()}


def process_and_audit_dataset(
    name: str,
    raw_dir: Path,
    processed_dir: Path,
    seed: int,
    val_ratio: float,
) -> dict[str, Any]:
    bundle = load_sheepdog_articles(raw_dir, name, adv_set="A")
    mainstream_raw, tabloid_raw, replace_idx = load_sheepdog_reframings(raw_dir, name, seed=seed)
    orig_fg, main_fg, tab_fg = load_attribution_pair(raw_dir, name, replace_idx)
    adv_raw: dict[str, list[str]] = {}
    for adv in ADV_SETS:
        adv_bundle = load_sheepdog_articles(raw_dir, name, adv_set=adv)
        assert adv_bundle.x_test_adv is not None
        adv_raw[adv] = [clean_article(t) for t in adv_bundle.x_test_adv]

    raw_probe = run_shortcut_probe(bundle.x_train, bundle.y_train, seed=seed)
    cleaned_train = [clean_article(t) for t in bundle.x_train]
    cleaned_main = [clean_article(t) for t in mainstream_raw]
    cleaned_tab = [clean_article(t) for t in tabloid_raw]
    cleaned_test = [clean_article(t) for t in bundle.x_test]

    clean_probe = run_shortcut_probe(cleaned_train, bundle.y_train, seed=seed)
    masked_probe = run_shortcut_probe(
        [mask_shortcuts(t) for t in cleaned_train], bundle.y_train, seed=seed
    )

    all_train_recs = [
        ArticleRecord(article_id=make_article_id("", t), text=t, label=y, source=name)
        for t, y in zip(cleaned_train, bundle.y_train, strict=True)
    ]
    dedup_train, train_keep_idx = _dedupe_with_indices(all_train_recs)

    # Validation split is carved strictly from deduplicated training records.
    train_split, val_split = split_train_val_grouped(dedup_train, val_ratio=val_ratio, seed=seed)
    train_meta: dict[str, dict[str, Any]] = {
        all_train_recs[i].article_id: {
            "mainstream_rewrite": cleaned_main[i],
            "tabloid_rewrite": cleaned_tab[i],
            "orig_fg": orig_fg[i].tolist(),
            "mainstream_fg": main_fg[i].tolist(),
            "tabloid_fg": tab_fg[i].tolist(),
        }
        for i in train_keep_idx
    }

    train_rewrites = [
        t
        for r in train_split
        for t in (
            train_meta[r.article_id]["mainstream_rewrite"],
            train_meta[r.article_id]["tabloid_rewrite"],
        )
    ]
    val_rewrites = [
        t
        for r in val_split
        for t in (
            train_meta[r.article_id]["mainstream_rewrite"],
            train_meta[r.article_id]["tabloid_rewrite"],
        )
    ]

    all_test_recs = [
        ArticleRecord(article_id=make_article_id("", t), text=t, label=y, source=name)
        for t, y in zip(cleaned_test, bundle.y_test, strict=True)
    ]
    dedup_test, test_keep_idx = _dedupe_with_indices(all_test_recs)
    test_idx_by_id = {
        rec.article_id: idx for rec, idx in zip(dedup_test, test_keep_idx, strict=True)
    }
    test_kept, test_overlap_dropped = filter_test_overlaps(
        train_split,
        val_split,
        dedup_test,
        extra_train_val_texts=[*train_rewrites, *val_rewrites],
    )
    kept_test_indices = [test_idx_by_id[r.article_id] for r in test_kept]

    # Fail fast unless strictly zero overlap remains across originals and paired rewrites.
    assert_no_split_leakage(train_split, val_split, train_rewrites, val_rewrites)
    assert_no_split_leakage(train_split, test_kept, train_rewrites)
    assert_no_split_leakage(val_split, test_kept, val_rewrites)

    tv_overlap = len(
        (_norm_set([r.text for r in train_split]) | _norm_set(train_rewrites))
        & (_norm_set([r.text for r in val_split]) | _norm_set(val_rewrites))
    )
    tt_overlap = len(
        (_norm_set([r.text for r in train_split]) | _norm_set(train_rewrites))
        & _norm_set([r.text for r in test_kept])
    )
    vt_overlap = len(
        (_norm_set([r.text for r in val_split]) | _norm_set(val_rewrites))
        & _norm_set([r.text for r in test_kept])
    )

    out_dir = processed_dir / name
    write_jsonl(
        out_dir / "train.jsonl",
        (
            {
                "article_id": r.article_id,
                "text": r.text,
                "label": r.label,
                "source": name,
                **train_meta[r.article_id],
            }
            for r in train_split
        ),
    )
    write_jsonl(
        out_dir / "val.jsonl",
        (
            {
                "article_id": r.article_id,
                "text": r.text,
                "label": r.label,
                "source": name,
                **train_meta[r.article_id],
            }
            for r in val_split
        ),
    )
    write_jsonl(
        out_dir / "test.jsonl",
        (
            {"article_id": r.article_id, "text": r.text, "label": r.label, "source": name}
            for r in test_kept
        ),
    )
    for adv in ADV_SETS:
        write_jsonl(
            out_dir / f"test_adv_{adv}.jsonl",
            (
                {
                    "article_id": r.article_id,
                    "text": adv_raw[adv][orig_idx],
                    "label": r.label,
                    "source": name,
                    "adv_set": adv,
                }
                for r, orig_idx in zip(test_kept, kept_test_indices, strict=True)
            ),
        )

    return {
        "dataset": name,
        "raw_train": len(bundle.x_train),
        "raw_test": len(bundle.x_test),
        "deduped_train": len(dedup_train),
        "train_split": len(train_split),
        "val_split": len(val_split),
        "val_origin": "carved_from_deduped_train",
        "deduped_test_before_overlap_filter": len(dedup_test),
        "test_overlaps_dropped": test_overlap_dropped,
        "final_test": len(test_kept),
        "post_dedup_overlap": {
            "train_val_including_rewrites": tv_overlap,
            "train_test_including_rewrites": tt_overlap,
            "val_test_including_rewrites": vt_overlap,
        },
        "shortcut_probe_raw": raw_probe,
        "shortcut_probe_cleaned": clean_probe,
        "shortcut_probe_masked": masked_probe,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert benchmark .pkl files to clean JSONL.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/audit_summary.json"))
    parser.add_argument("--datasets", nargs="+", default=["politifact", "gossipcop", "lun"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    results = []
    for name in args.datasets:
        if args.download:
            download_dataset(name, args.raw_dir)
        results.append(
            process_and_audit_dataset(
                name, args.raw_dir, args.processed_dir, seed=args.seed, val_ratio=args.val_ratio
            )
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
