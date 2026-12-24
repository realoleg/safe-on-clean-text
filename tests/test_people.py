from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import REPO, requires_prepared_data
from scipy.stats import binomtest

from safe_on_clean_text.config import load_config
from safe_on_clean_text.evaluation.people import (
    answers_without_own_post,
    excerpt_groups,
    fleiss_kappa,
    load_labels,
    wilson_interval,
)

LABELS = REPO / "data/annotations/dreaddit_visibility.csv"
POOL = pd.read_csv(REPO / "data/manifests/dreaddit_pool.csv")


def test_committed_labels_follow_the_pool():
    labels = load_labels(LABELS, POOL)
    assert len(labels) == labels["id"].nunique() == labels["post_id"].nunique() == 180
    assert labels["post_id"].str.fullmatch(r"[a-z0-9]{6}").all()  # a spreadsheet turns 887e64 into 8.87E+66
    assert excerpt_groups(labels)["main"].sum() == 39


@requires_prepared_data
def test_post_ids_equal_the_dataset():
    config = load_config(str(REPO / "configs/dreaddit.yaml"))["data"]
    pool = pd.concat([pd.read_csv(REPO / config["processed_dir"] / f"{name}.csv") for name in config["pool_splits"]])
    labels = load_labels(LABELS, POOL)
    assert pool.set_index("id")["post_id"].loc[labels["id"]].tolist() == labels["post_id"].tolist()


@pytest.mark.parametrize(
    ("column", "value"), [("majority", "yes"), ("dreaddit_id", "-1"), ("label", "1"), ("rater_a", "maybe")]
)
def test_a_damaged_labels_file_is_an_error(tmp_path: Path, column: str, value: str):
    table = pd.read_csv(LABELS, dtype=str)
    table.loc[0, column] = value
    table.to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(ValueError):
        load_labels(tmp_path / "labels.csv", POOL)


@pytest.mark.parametrize(("count", "n"), [(0, 21), (1, 24), (33, 39), (39, 39)])
def test_wilson_interval(count: int, n: int):
    expected = binomtest(count, n).proportion_ci(method="wilson")
    assert wilson_interval(count, n) == pytest.approx((expected.low, expected.high), abs=1e-12)


def test_fleiss_kappa_on_a_published_example():
    # Fleiss (1971) as worked out on Wikipedia: 10 subjects, 14 raters, 5 categories.
    rows = """0 0 0 0 14|0 2 6 4 2|0 0 3 5 6|0 3 9 2 0|2 2 8 1 1|7 7 0 0 0|3 2 6 3 0|2 5 3 2 2|6 5 2 1 0|0 2 2 3 7"""
    counts = np.array([[int(value) for value in row.split()] for row in rows.split("|")])
    assert fleiss_kappa(counts) == pytest.approx(0.210, abs=5e-4)
    assert fleiss_kappa(np.stack([counts, counts])).tolist() == [fleiss_kappa(counts)] * 2


def test_thresholds_never_see_the_same_post():
    # 20 of 80 risk texts belong to the post of the excerpt. Their scores must not change its answer: the threshold is 0.87
    # without them and 0.82 with low scores of the same post.
    n = 80
    label = np.array([1] * n + [0] * n)
    pool = pd.DataFrame({"id": range(2 * n), "group": np.maximum(np.arange(2 * n), 20), "label": label})
    score = np.tile(np.linspace(-1, 1, n), 2)
    excerpt = pd.DataFrame({"id": [0], "condition": ["head_25"]})
    cut = pd.DataFrame({"label": label, "score_0": 0.5, "score_1": 0.85})
    answers = []
    for value in (-100.0, 100.0):
        own = np.where(pool["group"] == 20, value, score)
        clean = pd.DataFrame({"label": label, "score_0": score, "score_1": own})
        answers.append(answers_without_own_post({"clean": clean, "head_25": cut}, pool, excerpt, 0.1))
    pd.testing.assert_frame_equal(*answers)
    assert answers[0].loc[0, "both"] == 1
