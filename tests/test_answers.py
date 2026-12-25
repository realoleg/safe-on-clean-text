import json

import numpy as np
import pandas as pd
import pytest
from conftest import REPO

from safe_on_clean_text.config import load_config
from safe_on_clean_text.evaluation.answers import (
    auroc_by_resplit,
    decide,
    model_table,
    paired_change,
    queue_per_1000,
    resplit_metrics,
    subgroup_replicates,
)
from safe_on_clean_text.evaluation.resplits import make_replicates
from safe_on_clean_text.evaluation.strict_thresholds import leaving_share

RULE = load_config(str(REPO / "configs/toxicchat.yaml"))["decision_rule"]
CONDITIONS = ["clean", "head_25"]
SETTINGS = {"alphas": [0.1], "risk_share": 0.073}


def run_table(runs: dict[str, pd.DataFrame], pool: pd.DataFrame, replicates: list, **settings) -> pd.DataFrame:
    by_seed = {seed: resplit_metrics(run, pool, replicates, CONDITIONS, **settings) for seed, run in runs.items()}
    return model_table(by_seed, CONDITIONS)


def table(changes: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Tidy rows with the rises of "only safe" and "both labels" per model, and rows the rule must not read."""
    rows = []
    for model, (only_safe, both) in changes.items():
        for metric, change in [("only_safe", only_safe), ("both", both), ("both_or_empty", both + 0.5)]:
            for name, condition, alpha, value in [
                ("risk", "head_25", 0.1, change),
                ("safe", "head_25", 0.1, -1.0),
                ("risk", "tail_25", 0.1, -1.0),
                ("risk", "head_25", 0.2, -1.0),
            ]:
                rows.append((model, condition, "M1", alpha, name, metric, value))
            rows.append((model, "head_25", "M3", 0.1, "risk", metric, -1.0))
    return pd.DataFrame(rows, columns=["model", "condition", "method", "alpha", "class", "metric", "change"])


def meets(only_safe: float, both: float) -> bool:
    decision = decide(table({model: (only_safe, both) for model in RULE["models"]}), RULE)
    assert decision["replicates"] == (decision["models_met"] == 4)
    return decision["replicates"]


def test_rule_needs_both_conditions():
    assert meets(0.35, 0.02)
    assert not meets(0.35, 0.15)  # only the first
    assert not meets(0.05, 0.02)  # only the second
    assert not meets(0.05, 0.15)


def test_exactly_20_and_exactly_10_points_meet_the_rule():
    assert meets(0.20, 0.10)
    assert meets(0.3 - 0.1, 0.1 + 0.2 - 0.2)  # the same numbers with float error
    assert not meets(0.1999, 0.10)
    assert not meets(0.20, 0.1001)


def test_three_of_four_models_are_enough_and_two_are_not():
    good, bad = (0.3, 0.0), (0.1, 0.0)
    assert decide(table(dict(zip(RULE["models"], [good, good, good, bad]))), RULE)["replicates"]
    assert not decide(table(dict(zip(RULE["models"], [good, good, bad, bad]))), RULE)["replicates"]


def test_second_reading_uses_empty_sets_and_can_be_saved():
    decision = decide(table({model: (0.35, 0.02) for model in RULE["models"]}), RULE, both="both_or_empty")
    assert not decision["replicates"]
    json.dumps(decision)


def test_a_missing_model_is_an_error():
    with pytest.raises(KeyError):
        decide(table({model: (0.35, 0.02) for model in RULE["models"][:3]}), RULE)


def test_queue_counts_sets_with_the_risk_label_and_no_empty_sets():
    risk = pd.DataFrame({"only_risk": [0.5], "both": [0.2], "empty": [0.3]})
    safe = pd.DataFrame({"only_risk": [0.1], "both": [0.0], "empty": [0.4]})
    assert queue_per_1000(risk, safe, 0.1).item() == pytest.approx(1000 * (0.1 * 0.7 + 0.9 * 0.1))


def test_change_is_taken_within_each_resplit():
    metrics = pd.DataFrame(
        {
            "seed": "a",
            "replicate": [0, 1, 0, 1],
            "condition": ["clean", "clean", "head_25", "head_25"],
            "method": "M1",
            "alpha": 0.1,
            "both": [0.1, 0.4, 0.4, 0.5],
        }
    )
    assert paired_change(metrics)["both"].tolist() == pytest.approx([0.0, 0.0, 0.3, 0.1])


@pytest.fixture
def example(rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = 200
    pool = pd.DataFrame({"id": range(n), "group": np.arange(n) // 2, "label": np.arange(n) // 2 % 2, "split": "pool"})
    pool["mark"] = pool["label"] * (rng.random(n) < 0.5)
    rows = []
    for condition, signal in [("clean", 3.0), ("head_25", 1.0)]:
        margin = signal * (2 * pool["label"] - 1) + rng.normal(size=n)
        rows.append(
            pool[["id", "split", "label"]].assign(condition=condition, logit_stress=margin, logit_not_stress=0.0)
        )
    return pool, pd.concat(rows, ignore_index=True)


def test_table_shares_add_up_and_changes_on_clean_are_zero(example):
    pool, predictions = example
    replicates = make_replicates(pool, 5, seed=0)
    out = run_table({"seed_a": predictions}, pool, replicates, subgroup="mark", **SETTINGS)
    assert set(out["class"]) == {"risk", "safe", "all", "risk_mark", "risk_no_mark"}
    assert not out.duplicated(["condition", "method", "alpha", "class", "metric"]).any()
    assert (out.loc[out["condition"] == "clean", ["change", "change_q025", "change_q975"]] == 0).all(axis=None)
    one = run_table({"seed_a": predictions}, pool, replicates[:1], subgroup="mark", **SETTINGS)
    values = one.set_index(["method", "condition", "class", "metric"])["median"].sort_index()
    for method in ["M1", "M3"]:
        for condition in CONDITIONS:
            for name in ["risk", "safe", "risk_mark", "risk_no_mark"]:
                row = values[method, condition, name]
                assert row[["only_risk", "only_safe", "both", "empty"]].sum() == pytest.approx(1)
            risk = values[method, condition, "risk"]
            assert risk["sensitivity"] == pytest.approx(risk["only_risk"] + risk["both"])


def test_calibration_on_the_same_cut_keeps_sensitivity_and_needs_a_longer_queue(example):
    pool, predictions = example
    out = run_table({"a": predictions}, pool, make_replicates(pool, 200, seed=0), **SETTINGS)
    value = out.set_index(["condition", "method", "class", "metric"])["median"].sort_index()
    assert value["clean", "M3"].equals(value["clean", "M1"])
    assert value["head_25", "M1", "risk", "sensitivity"] < 0.8
    assert value["head_25", "M3", "risk", "sensitivity"] == pytest.approx(0.9, abs=0.03)
    assert value["head_25", "M3", "all", "queue_per_1000"] > value["head_25", "M1", "all", "queue_per_1000"]


def test_seeds_are_averaged_within_a_resplit(example):
    pool, predictions = example
    replicates = make_replicates(pool, 1, seed=0)
    other = predictions.assign(logit_stress=-predictions["logit_stress"])
    tables = [
        run_table(runs, pool, replicates, **SETTINGS)["median"].to_numpy()
        for runs in [{"a": predictions}, {"b": other}, {"a": predictions, "b": other}]
    ]
    np.testing.assert_allclose(tables[2], (tables[0] + tables[1]) / 2)


def test_subgroup_keeps_the_calibration_texts(example):
    pool, _ = example
    replicates = make_replicates(pool, 3, seed=0)
    members = pool["mark"].to_numpy() == 1
    for (calibration, test), (same, part) in zip(replicates, subgroup_replicates(replicates, members)):
        assert np.array_equal(calibration, same)
        assert set(part) == set(test) & set(np.flatnonzero(members))


def test_auroc_allows_infinite_scores():
    frame = pd.DataFrame({"label": [0, 0, 1, 1], "score_0": [-np.inf, 0.0, 0.0, np.inf]})
    out = auroc_by_resplit({"clean": frame}, [(np.array([]), np.arange(4))])
    assert out["auroc"].item() == pytest.approx(3.5 / 4)


def test_share_of_changes_that_leave_the_queue():
    # Whole texts: risk scores 0-9 for both classes, so the risk threshold keeps the risk scores 1-9 of the calibration
    # half. Cut: two texts fall below it and one rises above it.
    label = np.repeat([1, 0], 10)
    whole = np.tile(np.arange(10.0), 2)
    cut = whole.copy()
    cut[[5, 6]], cut[10] = -5.0, 5.0
    frames = {
        name: pd.DataFrame({"label": label, "score_0": score, "score_1": -score})
        for name, score in [("clean", whole), ("head_25", cut)]
    }
    everything = np.arange(20)
    leaving = leaving_share(frames, [(everything, everything)], "head_25", 0.2)
    assert leaving["leaves_queue"].tolist() == [2 / 3]
