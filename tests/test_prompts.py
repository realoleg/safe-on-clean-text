import numpy as np
import pandas as pd
import pytest

from safe_on_clean_text.evaluation.answers import resplit_metrics
from safe_on_clean_text.evaluation.prompts import (
    paired_difference,
    queue_metrics,
    repeatability,
    unsure_first,
    unsure_shares,
)
from safe_on_clean_text.evaluation.resplits import make_replicates, pool_frames

CONDITIONS = ["clean", "head_25"]
ALPHAS, RISK_SHARE = [0.1, 0.2], 0.1


@pytest.fixture
def example(rng) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    n = 300
    pool = pd.DataFrame({"id": range(n), "group": np.arange(n) // 2, "label": np.arange(n) // 2 % 2, "split": "pool"})
    parts = []
    for condition, signal, unsure in [("clean", 3.0, 0.1), ("head_25", 1.0, 0.6)]:
        odds = np.exp(signal * (2 * pool["label"] - 1) + rng.normal(size=n))
        p_unsure = unsure * rng.random(n) * 1.5
        p_yes = (1 - p_unsure) * odds / (1 + odds)
        parts.append(
            pool[["id", "split", "label"]].assign(
                condition=condition,
                prob_stress=odds / (1 + odds),
                logit_stress=np.log(p_yes),
                logit_not_stress=np.log(1 - p_unsure - p_yes),
                prob_unsure=p_unsure,
            )
        )
    return pool, pd.concat(parts, ignore_index=True), make_replicates(pool, 20, seed=0)


def test_cant_tell_is_first_only_above_both_answers():
    frame = pd.DataFrame({"prob_unsure": [0.5, 0.4, 0.3], "p_yes": [0.3, 0.45, 0.3], "p_no": [0.2, 0.15, 0.4]})
    frame["logit_stress"], frame["logit_not_stress"] = np.log(frame["p_yes"]), np.log(frame["p_no"])
    assert unsure_first(frame).tolist() == [True, False, False]


@pytest.mark.parametrize("method", ["M1", "M3"])
def test_queue_without_cant_tell_equals_the_answers_table(example, method):
    pool, predictions, replicates = example
    keys = ["replicate", "condition", "method", "alpha"]
    ours = queue_metrics(pool_frames(predictions, pool, CONDITIONS), replicates, method, ALPHAS, RISK_SHARE)
    table = resplit_metrics(predictions, pool, replicates, CONDITIONS, ALPHAS, RISK_SHARE)
    expected = table["risk"][[*keys, "sensitivity"]].merge(table["all"][[*keys, "queue_per_1000"]], on=keys)
    both = ours.merge(expected, on=keys)
    assert len(both) == len(ours) == 20 * 2 * 2
    for metric in ["sensitivity", "queue_per_1000"]:
        np.testing.assert_allclose(both[f"{metric}_x"], both[f"{metric}_y"])


def test_cant_tell_posts_join_the_queue(example):
    pool, predictions, replicates = example
    frames = pool_frames(predictions, pool, CONDITIONS)
    without, added = (
        queue_metrics(frames, replicates, "M1", ALPHAS, RISK_SHARE, add_unsure=add) for add in (False, True)
    )
    assert (added["sensitivity"] >= without["sensitivity"]).all()
    cut = added["condition"] == "head_25"
    assert (added["queue_per_1000"] > without["queue_per_1000"])[cut].all()
    # With every post at "Can't tell" the queue is everything.
    everything = {name: frame.assign(prob_unsure=2.0) for name, frame in frames.items()}
    full = queue_metrics(everything, replicates, "M1", ALPHAS, RISK_SHARE, add_unsure=True)
    assert (full["sensitivity"] == 1).all() and full["queue_per_1000"].to_numpy() == pytest.approx(1000)


def test_shares_of_cant_tell_count_test_posts_of_one_class(example):
    pool, predictions, replicates = example
    frames = pool_frames(predictions, pool, CONDITIONS)
    row = unsure_shares(frames, replicates).query("condition == 'head_25' and replicate == 3").iloc[0]
    test = replicates[3][1]
    frame = frames["head_25"].iloc[test]
    assert row["risk"] == pytest.approx(unsure_first(frame[frame["label"] == 1]).mean())
    assert row["safe"] == pytest.approx(unsure_first(frame[frame["label"] == 0]).mean())


def test_difference_is_paired_within_a_resplit():
    first = pd.DataFrame({"replicate": [0, 1, 2], "condition": "head_25", "method": "M1", "alpha": 0.1})
    second = first.assign(sensitivity=[0.1, 0.5, 0.9])
    first = first.assign(sensitivity=[0.2, 0.6, 1.0]).iloc[::-1]  # order must not matter
    row = paired_difference(first, second).iloc[0]
    assert (row["median"], row["q025"], row["q975"]) == pytest.approx((0.1, 0.1, 0.1))


def test_repeatability(example):
    pool, predictions, replicates = example
    frames = pool_frames(predictions, pool, CONDITIONS)
    sample = predictions[predictions["id"].isin(range(0, 300, 5))]
    same = repeatability(frames, sample, replicates, ALPHAS, seed=0)
    assert (same[["median", "q025", "q975"]] == 0).all(axis=None) and (same["n_posts"] == 60).all()
    # Answers turned around: posts far from the threshold change sides.
    turned = sample.rename(columns={"logit_stress": "logit_not_stress", "logit_not_stress": "logit_stress"})
    turned["prob_stress"] = 1 - turned["prob_stress"]
    other = repeatability(frames, turned, replicates, ALPHAS, seed=0).set_index(["condition", "metric", "alpha"])
    assert (other["median"] > 0.1).all()
    clean = sample[sample["condition"] == "clean"]["prob_stress"]
    assert other["median"]["clean", "median_change"].iloc[0] == pytest.approx(np.median(abs(2 * clean - 1)))
