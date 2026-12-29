"""Validated, deterministic loaders for external benchmark archives."""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ATTR_VIEW_KEYS = ("orig_fg", "mainstream_fg", "tabloid_fg")
EXPECTED_ATTR_COLS = 4


@dataclass(frozen=True)
class ArticleBundle:
    x_train: list[str]
    y_train: list[int]
    x_test: list[str]
    y_test: list[int]
    x_test_adv: list[str] | None = None


def _load_pickle_dict(path: Path, required_keys: tuple[str, ...]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Expected dataset file not found: {path}")
    # shortcut: loads upstream pickle files from trusted local data/raw/; convert to JSONL once.
    with path.open("rb") as fh:
        obj = pickle.load(fh)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict in {path}, got {type(obj).__name__}")
    for key in required_keys:
        if key not in obj:
            raise KeyError(f"Missing required key '{key}' in {path}; found {sorted(obj)}")
    return obj


def _validate_binary_labels(labels: list[Any], path: Path) -> list[int]:
    ints = [int(v) for v in labels]
    invalid = sorted({v for v in ints if v not in (0, 1)})
    if invalid:
        raise ValueError(f"Expected binary labels {{0, 1}} in {path}, found {invalid}")
    return ints


def load_sheepdog_articles(
    raw_dir: Path,
    dataset_name: str,
    adv_set: str | None = "A",
) -> ArticleBundle:
    """Load train, test, and optional adversarial test articles with schema checks."""
    train_path = raw_dir / "news_articles" / f"{dataset_name}_train.pkl"
    test_path = raw_dir / "news_articles" / f"{dataset_name}_test.pkl"
    train_dict = _load_pickle_dict(train_path, ("news", "labels"))
    test_dict = _load_pickle_dict(test_path, ("news", "labels"))

    x_train = [str(t) for t in train_dict["news"]]
    y_train = _validate_binary_labels(list(train_dict["labels"]), train_path)
    x_test = [str(t) for t in test_dict["news"]]
    y_test = _validate_binary_labels(list(test_dict["labels"]), test_path)

    if len(x_train) != len(y_train) or len(x_test) != len(y_test):
        raise ValueError(f"Mismatched article/label lengths in {dataset_name}")

    x_test_adv: list[str] | None = None
    if adv_set is not None:
        adv_path = raw_dir / "adversarial_test" / f"{dataset_name}_test_adv_{adv_set}.pkl"
        adv_dict = _load_pickle_dict(adv_path, ("news",))
        x_test_adv = [str(t) for t in adv_dict["news"]]
        if len(x_test_adv) != len(y_test):
            raise ValueError(f"Adversarial split {adv_set} length mismatch in {dataset_name}")

    return ArticleBundle(
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        x_test_adv=x_test_adv,
    )


def load_sheepdog_reframings(
    raw_dir: Path,
    dataset_name: str,
    seed: int = 42,
) -> tuple[list[str], list[str], list[int]]:
    """Pair mainstream and tabloid reframings using an isolated RNG generator."""
    ref_dir = raw_dir / "reframings"
    obj_d = _load_pickle_dict(ref_dir / f"{dataset_name}_train_objective.pkl", ("rewritten",))
    neu_d = _load_pickle_dict(ref_dir / f"{dataset_name}_train_neutral.pkl", ("rewritten",))
    emo_d = _load_pickle_dict(
        ref_dir / f"{dataset_name}_train_emotionally_triggering.pkl", ("rewritten",)
    )
    sen_d = _load_pickle_dict(ref_dir / f"{dataset_name}_train_sensational.pkl", ("rewritten",))

    mainstream = [str(t) for t in obj_d["rewritten"]]
    mainstream_alt = [str(t) for t in neu_d["rewritten"]]
    tabloid = [str(t) for t in emo_d["rewritten"]]
    tabloid_alt = [str(t) for t in sen_d["rewritten"]]

    n = len(mainstream)
    if not (len(mainstream_alt) == len(tabloid) == len(tabloid_alt) == n):
        raise ValueError(f"Reframing view lengths differ for {dataset_name}")

    rng = np.random.default_rng(seed)
    replace_indices = sorted(int(i) for i in rng.choice(n, size=n // 2, replace=False))
    for idx in replace_indices:
        mainstream[idx] = mainstream_alt[idx]
        tabloid[idx] = tabloid_alt[idx]

    return mainstream, tabloid, replace_indices


def _validate_attr_matrix(arr_like: Any, key: str, path: Path) -> NDArray[np.int64]:
    arr = np.asarray(arr_like, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != EXPECTED_ATTR_COLS:
        raise ValueError(
            f"Expected {key} shape (N, {EXPECTED_ATTR_COLS}) in {path}, got {arr.shape}"
        )
    if not np.isin(arr, [0, 1]).all():
        raise ValueError(f"Expected binary {{0, 1}} values in {key} from {path}")
    return arr


def load_attribution_pair(
    raw_dir: Path,
    dataset_name: str,
    replace_indices: list[int],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Load the 3 attribution views (each an (N, 4) binary attribute matrix)."""
    attr_dir = raw_dir / "veracity_attributions"
    p1 = attr_dir / f"{dataset_name}_fake_standards_objective_emotionally_triggering.pkl"
    p2 = attr_dir / f"{dataset_name}_fake_standards_neutral_sensational.pkl"
    d1 = _load_pickle_dict(p1, ATTR_VIEW_KEYS)
    d2 = _load_pickle_dict(p2, ATTR_VIEW_KEYS)

    orig = _validate_attr_matrix(d1["orig_fg"], "orig_fg", p1).copy()
    main = _validate_attr_matrix(d1["mainstream_fg"], "mainstream_fg", p1).copy()
    tab = _validate_attr_matrix(d1["tabloid_fg"], "tabloid_fg", p1).copy()

    orig2 = _validate_attr_matrix(d2["orig_fg"], "orig_fg", p2)
    main2 = _validate_attr_matrix(d2["mainstream_fg"], "mainstream_fg", p2)
    tab2 = _validate_attr_matrix(d2["tabloid_fg"], "tabloid_fg", p2)

    for idx in replace_indices:
        orig[idx] = orig2[idx]
        main[idx] = main2[idx]
        tab[idx] = tab2[idx]
    return orig, main, tab


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write UTF-8 JSONL rows so downstream code never calls pickle.load."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL records into a list of dicts."""
    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
