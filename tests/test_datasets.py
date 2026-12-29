import pickle
from pathlib import Path

import numpy as np
import pytest

from fakenews.data.datasets import (
    load_attribution_pair,
    load_sheepdog_articles,
    load_sheepdog_reframings,
)


def _write_pkl(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(obj, fh)


def test_load_sheepdog_articles_validates_schema_and_labels(tmp_path: Path) -> None:
    _write_pkl(
        tmp_path / "news_articles" / "lun_train.pkl",
        {"news": ["Real one", "Fake one"], "labels": [0, 1]},
    )
    _write_pkl(
        tmp_path / "news_articles" / "lun_test.pkl",
        {"news": ["Real test", "Fake test"], "labels": [0, 1]},
    )
    _write_pkl(
        tmp_path / "adversarial_test" / "lun_test_adv_A.pkl",
        {"news": ["Restyled real", "Restyled fake"]},
    )

    bundle = load_sheepdog_articles(tmp_path, "lun", adv_set="A")
    assert bundle.x_train == ["Real one", "Fake one"]
    assert bundle.y_train == [0, 1]
    assert bundle.x_test_adv == ["Restyled real", "Restyled fake"]


def test_load_sheepdog_articles_fails_fast_on_bad_label_or_missing_key(tmp_path: Path) -> None:
    _write_pkl(
        tmp_path / "news_articles" / "lun_train.pkl",
        {"news": ["Oops"], "labels": [2]},
    )
    _write_pkl(
        tmp_path / "news_articles" / "lun_test.pkl",
        {"news": ["Ok"], "labels": [0]},
    )
    with pytest.raises(ValueError, match="binary"):
        load_sheepdog_articles(tmp_path, "lun", adv_set=None)

    _write_pkl(
        tmp_path / "news_articles" / "lun_train.pkl",
        {"wrong_key": ["Oops"], "labels": [0]},
    )
    with pytest.raises(KeyError, match="news"):
        load_sheepdog_articles(tmp_path, "lun", adv_set=None)


def test_load_reframings_uses_isolated_default_rng_without_mutating_global_state(
    tmp_path: Path,
) -> None:
    n = 6
    for suffix, tag in [
        ("objective", "obj"),
        ("neutral", "neu"),
        ("emotionally_triggering", "emo"),
        ("sensational", "sen"),
    ]:
        _write_pkl(
            tmp_path / "reframings" / f"lun_train_{suffix}.pkl",
            {"rewritten": [f"{tag}_{i}" for i in range(n)]},
        )
    np.random.seed(999)
    expected_global = np.random.random()

    np.random.seed(999)
    m1, t1, idx1 = load_sheepdog_reframings(tmp_path, "lun", seed=42)
    after_global = np.random.random()

    m2, t2, idx2 = load_sheepdog_reframings(tmp_path, "lun", seed=42)
    assert after_global == expected_global
    assert m1 == m2
    assert t1 == t2
    assert idx1 == idx2
    assert len(idx1) == n // 2


def test_load_attribution_pair_checks_three_views_and_four_binary_columns(tmp_path: Path) -> None:
    attrs_a = np.array([[0, 0, 0, 0], [1, 0, 1, 0]], dtype=np.int64)
    attrs_b = np.array([[0, 0, 0, 0], [0, 1, 1, 1]], dtype=np.int64)
    p1 = (
        tmp_path
        / "veracity_attributions"
        / "lun_fake_standards_objective_emotionally_triggering.pkl"
    )
    _write_pkl(
        p1,
        {"orig_fg": attrs_a, "mainstream_fg": attrs_a, "tabloid_fg": attrs_a},
    )
    _write_pkl(
        tmp_path / "veracity_attributions" / "lun_fake_standards_neutral_sensational.pkl",
        {"orig_fg": attrs_b, "mainstream_fg": attrs_b, "tabloid_fg": attrs_b},
    )

    orig, main, tab = load_attribution_pair(tmp_path, "lun", replace_indices=[1])
    assert orig.shape == (2, 4)
    assert main.shape == (2, 4)
    assert tab.shape == (2, 4)
    assert np.array_equal(orig[0], np.array([0, 0, 0, 0]))
    assert np.array_equal(orig[1], np.array([0, 1, 1, 1]))

    bad = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.int64)
    _write_pkl(
        p1,
        {"orig_fg": bad, "mainstream_fg": bad, "tabloid_fg": bad},
    )
    with pytest.raises(ValueError, match="4"):
        load_attribution_pair(tmp_path, "lun", replace_indices=[])
