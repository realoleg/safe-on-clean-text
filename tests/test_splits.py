from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from conftest import REPO

from safe_on_clean_text.data.splits import split_by_group
from safe_on_clean_text.evaluation.resplits import make_replicates
from safe_on_clean_text.text import normalize_text_key

SPLITS = ["train", "validation", "calibration", "test"]


def test_split_reports_have_no_shared_posts_or_authors():
    for name in ["dreaddit", "sdcnl"]:
        report = pd.read_csv(REPO / "data/processed" / name / "split_report.csv")
        overlap = report[report["section"] == "overlap"]
        assert len(overlap) > 0 and (overlap["value"].astype(int) == 0).all(), name


def test_dreaddit_splits_share_no_post_and_no_text():
    paths = {name: REPO / "data/processed/dreaddit" / f"{name}.csv" for name in SPLITS}
    if not all(path.exists() for path in paths.values()):
        pytest.skip("processed Dreaddit splits not generated")
    splits = {name: pd.read_csv(path) for name, path in paths.items()}
    for a, b in combinations(SPLITS, 2):
        assert not set(splits[a]["post_id"]) & set(splits[b]["post_id"])
        assert not set(normalize_text_key(splits[a]["text"])) & set(normalize_text_key(splits[b]["text"]))


def test_author_split_keeps_every_author_in_one_split(rng):
    n = 2000
    frame = pd.DataFrame(
        {
            "author_group": rng.integers(0, 900, size=n).astype(str),
            "label": rng.integers(0, 2, size=n),
            "post_id": np.arange(n),
        }
    )
    config = {
        "n_splits": 20,
        "train_folds": [0, 9],
        "validation_folds": [10, 11],
        "calibration_folds": [12, 15],
        "test_folds": [16, 19],
        "random_state": 42,
        "min_rows": 300,
        "min_rows_per_class": 100,
    }
    splits, _ = split_by_group(frame, "author_group", config, SPLITS, ["calibration", "test"])
    assert sum(len(df) for df in splits.values()) == n
    for a, b in combinations(splits, 2):
        assert not set(splits[a]["author_group"]) & set(splits[b]["author_group"])


def test_resplits_keep_groups_together(rng):
    n = 1400
    pool = pd.DataFrame(
        {
            "label": rng.integers(0, 2, size=n),
            "group": rng.integers(0, 1100, size=n),
        }
    )
    replicates = make_replicates(pool, 20, seed=0)
    groups = pool["group"].to_numpy()
    for calibration, test in replicates:
        assert len(calibration) + len(test) == n and not set(calibration) & set(test)
        assert not set(groups[calibration]) & set(groups[test])


def test_every_group_lands_on_both_sides_equally_often_whatever_its_size():
    # As in ToxicChat: a few large groups of one class among many single messages.
    sizes = [50, 17, 13, 10] + [1] * 400
    pool = pd.DataFrame({"group": np.repeat(np.arange(len(sizes)), sizes)})
    pool["label"] = (pool["group"] < 4).astype(int)
    first_row = pool.drop_duplicates("group").index.to_numpy()
    calibration = np.zeros((1000, len(pool)), dtype=bool)
    for side, (positions, _) in zip(calibration, make_replicates(pool, 1000, seed=0), strict=True):
        side[positions] = True
    share = calibration[:, first_row].mean(axis=0)
    assert (abs(share[:4] - 0.5) < 0.05).all()  # 3 standard errors
    # Independent: the two largest groups are on the same side half of the time.
    assert abs((calibration[:, first_row[0]] == calibration[:, first_row[1]]).mean() - 0.5) < 0.05


def test_the_first_resplits_do_not_depend_on_their_number():
    pool = pd.DataFrame({"group": np.arange(100) // 2})
    for few, many in zip(make_replicates(pool, 5, seed=0), make_replicates(pool, 50, seed=0)[:5], strict=True):
        assert np.array_equal(few[0], many[0]) and np.array_equal(few[1], many[1])
