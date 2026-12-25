from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import REPO, requires_prepared_data
from scipy.stats import binomtest

from safe_on_clean_text.config import load_config
from safe_on_clean_text.evaluation.people import (
    RATERS,
    answers_without_own_post,
    decide_people,
    fleiss_kappa,
    load_labels,
    people_tables,
    wilson_interval,
)

LABELS = REPO / "data/annotations/dreaddit_visibility.csv"
POOL = pd.read_csv(REPO / "data/manifests/dreaddit_pool.csv")


def test_committed_labels_follow_the_pool():
    labels = load_labels(LABELS, POOL)
    assert len(labels) == labels["id"].nunique() == labels["post_id"].nunique() == 180
    assert labels["post_id"].str.fullmatch(r"[a-z0-9]{6}").all()  # a spreadsheet turns 887e64 into 8.87E+66
    risk_fragments = labels[(labels["label"] == 1) & (labels["condition"] != "clean")]
    # Not one cut: half of them are the first quarter of a post, half the last.
    assert risk_fragments["condition"].value_counts().to_dict() == {"head_25": 50, "tail_25": 50}


def test_toxicchat_labels_follow_the_items_chosen_before():
    folder = REPO / "data/annotations"
    pool = pd.read_csv(REPO / "data/manifests/toxicchat_pool.csv")
    labels = load_labels(folder / "toxicchat_visibility.csv", pool)
    items = pd.read_csv(folder / "toxicchat_visibility_items.csv", dtype={"item": str})
    keys = ["item", "id", "label", "condition"]
    pd.testing.assert_frame_equal(labels[keys], items[keys])
    assert pool.set_index("id")["group"].loc[labels["id"]].is_unique
    assert ((labels["label"] == 1) & (labels["condition"] == "head_25")).sum() == 100


def test_the_human_rule_needs_enough_models_and_counts_an_exact_gap():
    rule = {"models": ["a", "b", "c"], "min_above_people": 0.2, "min_models": 2}
    gaps = pd.DataFrame(
        {"text": "fragments", "against": "people", "model": ["a", "b", "c"], "value": [0.5 - 0.3, 0.3, 0.1]}
    )
    assert decide_people(gaps, rule)["holds"]
    assert not decide_people(gaps.assign(value=[0.19, 0.3, 0.1]), rule)["holds"]
    # One rater alone decides nothing.
    other = gaps.assign(against=RATERS[0], value=0.0)
    assert decide_people(pd.concat([gaps, other]), rule)["models_met"] == 2


@requires_prepared_data
def test_post_ids_equal_the_dataset():
    config = load_config(str(REPO / "configs/dreaddit.yaml"))["data"]
    pool = pd.concat([pd.read_csv(REPO / config["processed_dir"] / f"{name}.csv") for name in config["pool_splits"]])
    labels = load_labels(LABELS, POOL)
    assert pool.set_index("id")["post_id"].loc[labels["id"]].tolist() == labels["post_id"].tolist()


@pytest.mark.parametrize(("column", "value"), [("dreaddit_id", "-1"), ("label", "1"), ("rater_a", "maybe")])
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
    # 20 of 80 risk texts belong to the post of the excerpt. Their scores must not change its answer: the threshold is
    # 0.87 without them and 0.82 with low scores of the same post.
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
    assert answers[0].loc[0, "cant_tell"] == 1


def test_people_against_a_model_on_a_small_example(tmp_path: Path):
    pool = pd.DataFrame({"id": range(40), "group": range(40), "label": [1] * 20 + [0] * 20, "split": "pool"})
    pool.to_csv(tmp_path / "toy_pool.csv", index=False)
    # Whole texts are easy. Of the four fragments of risk texts the first seed calls three safe, the second all four.
    whole = np.r_[np.arange(1.0, 21.0), -np.arange(1.0, 21.0)]
    for seed, fragments in [("a", [-50, -50, -50, 50]), ("b", [-50, -50, -50, -50])]:
        cut = np.r_[fragments, whole[4:]]
        parts = [
            pool.assign(condition=condition, logit_stress=margin, logit_not_stress=0.0)
            for condition, margin in [("clean", whole), ("head_25", cut)]
        ]
        folder = tmp_path / "runs/toy/model" / f"seed_{seed}"
        folder.mkdir(parents=True)
        pd.concat(parts).to_csv(folder / "predictions.csv.gz", index=False)
    rows = [("no", "no", "cant_tell"), ("no", "yes", "cant_tell"), ("cant_tell", "yes", "cant_tell"), ("yes",) * 3]
    rows += [("yes", "no", "yes"), ("no", "no", "yes")]
    labels = pd.DataFrame(rows, columns=RATERS).assign(
        item=list("ABCDEF"),
        id=[0, 1, 2, 3, 10, 30],
        label=[1, 1, 1, 1, 1, 0],
        condition=["head_25"] * 4 + ["clean"] * 2,
    )
    labels.to_csv(tmp_path / "labels.csv", index=False)
    config = {"data": {"name": "toy"}, "paths": {"manifests_dir": tmp_path, "runs_dir": tmp_path / "runs"}, "seed": 0}
    out = people_tables(config, tmp_path / "labels.csv", {"model": "model"}, 0.1, 200)

    gaps = out["gaps"].set_index("against")
    # "Only safe" is 3.5 of 4 on average over the seeds; "no" is 2, 1 and 0 of 4.
    assert gaps["value"].to_dict() == pytest.approx(
        {"people": 0.625, "rater_a": 0.375, "rater_b": 0.625, "rater_c": 0.875}
    )
    assert ((gaps["low"] <= gaps["value"]) & (gaps["value"] <= gaps["high"])).all() and (gaps["n"] == 4).all()
    quiet = out["quiet"].set_index("group")[["count", "n"]]
    assert quiet.loc["nobody_no"].tolist() == [1.5, 2] and quiet.loc["most_cant_tell"].tolist() == [1, 1]
    answers = out["answers"].set_index(["who", "text", "class", "answer"])["count"]
    assert answers["model", "fragments", "risk", "no"] == 3.5 and answers["people", "fragments", "risk", "no"] == 1
