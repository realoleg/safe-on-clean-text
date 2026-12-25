from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.methods import predict_sets
from safe_on_clean_text.conformal.scores import RISK_CLASS, true_class_scores
from safe_on_clean_text.conformal.thresholds import conformal_threshold
from safe_on_clean_text.evaluation.aggregation import aggregate
from safe_on_clean_text.evaluation.answers import (
    CLASSES,
    KEYS,
    queue_per_1000,
    resplit_metrics,
    run_paths,
    summary_table,
)
from safe_on_clean_text.evaluation.resplits import Replicates, load_resplits, pool_frames
from safe_on_clean_text.models.llm.confidence import METHOD as CONFIDENCE

SUMMARY = ["median", "q025", "q975"]
# The rule in unsure_remedy.csv where posts whose most likely answer is "Can't tell" also go to the queue.
UNSURE_TO_QUEUE = "can't tell to queue"


def paired_difference(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """
    first - second of every metric within each (resplit, condition, method, alpha): median and 2.5-97.5% over resplits.
    """

    difference = first.set_index(KEYS) - second.set_index(KEYS)
    assert len(difference) == len(first) == len(second)
    rows = aggregate(difference.reset_index().drop(columns="method"), ["condition", "alpha"])
    return rows[["condition", "alpha", "metric", *SUMMARY]]


def unsure_first(frame: pd.DataFrame) -> np.ndarray:
    """
    Whether "Can't tell" is more likely than Yes and than No.
    """

    yes_no = np.exp(frame[["logit_stress", "logit_not_stress"]].to_numpy())
    return frame["prob_unsure"].to_numpy() > yes_no.max(axis=1)


def unsure_shares(frames: dict[str, pd.DataFrame], replicates: Replicates) -> pd.DataFrame:
    """
    Share of test posts of each class where "Can't tell" is the most likely answer, for every resplit and condition.
    """

    rows = []
    for condition, frame in frames.items():
        labels, unsure = frame["label"].to_numpy(), unsure_first(frame)
        for replicate, (_, test) in enumerate(replicates):
            shares = {name: unsure[test][labels[test] == label].mean() for label, name in CLASSES.items()}
            rows.append({"replicate": replicate, "condition": condition, **shares})
    return pd.DataFrame(rows)


def queue_metrics(
    frames: dict[str, pd.DataFrame],
    replicates: Replicates,
    method: str,
    alphas: list[float],
    risk_share: float,
    add_unsure: bool = False,
) -> pd.DataFrame:
    """
    Sensitivity and queue per 1,000 posts for every resplit, condition and alpha. A post is in the queue if its set has
    the risk label or, with add_unsure, if "Can't tell" is its most likely answer.
    """

    columns = ["label", "score_0", "score_1"]
    rows = []
    for condition, frame in frames.items():
        extra = unsure_first(frame) if add_unsure else np.zeros(len(frame), dtype=bool)
        source, target = (frame if method == "M3" else frames["clean"])[columns], frame[columns]
        for replicate, (calibration, test) in enumerate(replicates):
            calibration_rows, test_rows = source.iloc[calibration], target.iloc[test]
            risk = test_rows["label"].to_numpy() == RISK_CLASS
            for alpha in alphas:
                in_queue = predict_sets(calibration_rows, test_rows, alpha)[:, RISK_CLASS] | extra[test]
                sensitivity = in_queue[risk].mean()
                queue = queue_per_1000(sensitivity, in_queue[~risk].mean(), risk_share)
                rows.append((replicate, condition, method, alpha, sensitivity, queue))
    return pd.DataFrame(rows, columns=[*KEYS, "sensitivity", "queue_per_1000"])


def percentile_interval(
    values: np.ndarray, percent: float, rng: np.random.Generator, n_draws: int = 1000
) -> list[float]:
    """
    Percentile of values with a 95% bootstrap interval over posts.
    """

    draws = np.percentile(rng.choice(values, size=(n_draws, len(values))), percent, axis=1)
    return [float(np.percentile(values, percent)), *np.percentile(draws, [2.5, 97.5]).tolist()]


def repeatability(
    first: dict[str, pd.DataFrame], second: pd.DataFrame, replicates: Replicates, alphas: list[float], seed: int
) -> pd.DataFrame:
    """
    First against second answers for the posts of `second`, per condition: absolute change in P(Yes), given Yes or No
    (median and 95th percentile), and the share of posts that change sides of the risk threshold. The threshold is
    calibrated on the first answers to whole posts, once per resplit.
    """

    rng = np.random.default_rng(seed)
    clean = first["clean"]
    scores, labels = true_class_scores(clean), clean["label"].to_numpy()
    thresholds = {
        alpha: np.array([conformal_threshold(scores[c][labels[c] == RISK_CLASS], alpha) for c, _ in replicates])
        for alpha in alphas
    }
    rows = []
    for condition, again in second.groupby("condition", sort=False):
        before = first[condition].set_index("id").loc[again["id"]]
        change = np.abs(before["prob_stress"].to_numpy() - again["prob_stress"].to_numpy())
        for name, percent in [("median_change", 50), ("p95_change", 95)]:
            rows.append((condition, np.nan, name, *percentile_interval(change, percent, rng)))
        risk_scores = [(f["logit_not_stress"] - f["logit_stress"]).to_numpy() for f in (before, again)]
        for alpha, values in thresholds.items():
            sides = [score[None, :] <= values[:, None] for score in risk_scores]
            changed = (sides[0] != sides[1]).mean(axis=1)
            rows.append((condition, alpha, "share_changed_sides", *np.percentile(changed, [50, 2.5, 97.5])))
    return pd.DataFrame(rows, columns=["condition", "alpha", "metric", *SUMMARY]).assign(n_posts=second["id"].nunique())


def prompt_tables(config: dict, n_replicates: int | None = None) -> dict[str, pd.DataFrame]:
    """
    Tables of `prompt_analysis` for the stored runs; sensitivity, answers, queue and AUROC of every prompt are in the
    answers table.
    """

    plan = config["prompt_analysis"]
    pool, replicates = load_resplits(config, n_replicates)
    alphas, risk_share = config["conformal"]["alpha_values"], config["evaluation"]["queue_risk_share"]
    conditions = ["clean", plan["condition"]]

    def stored(model: str, prompt: str) -> pd.DataFrame:
        (path,) = run_paths(config, f"{model}_{CONFIDENCE}_{prompt}")
        return pd.read_csv(path)

    tables: dict[str, list[pd.DataFrame]] = {}
    for name in ("warning", "unsure_share", "unsure_remedy", "repeatability"):
        tables[name] = []
    for model in plan["models"]:
        with_note = [
            resplit_metrics(stored(model, plan[role]), pool, replicates, conditions, alphas, risk_share)
            for role in ("warning", "neutral")
        ]
        for name in with_note[0]:
            first, second = (metrics[name].query("method == 'M1'") for metrics in with_note)
            table = paired_difference(first, second)
            tables["warning"].append(
                table[table["condition"] == plan["condition"]].assign(model=model, **{"class": name})
            )

        unsure = pool_frames(stored(model, plan["unsure"]), pool, conditions)
        shares = summary_table(unsure_shares(unsure, replicates)).rename(columns={"metric": "class"})
        tables["unsure_share"].append(shares.assign(model=model))

        plain = pool_frames(stored(model, plan["plain"]), pool, conditions)
        rules = [
            (plan["plain"], plain, "M1", False),
            (f"{plan['plain']}, same cut", plain, "M3", False),
            (plan["unsure"], unsure, "M1", False),
            (f"{plan['unsure']}, {UNSURE_TO_QUEUE}", unsure, "M1", True),
        ]
        for rule, frames, method, add_unsure in rules:
            metrics = queue_metrics(frames, replicates, method, alphas, risk_share, add_unsure)
            tables["unsure_remedy"].append(summary_table(metrics).assign(model=model, rule=rule))

        if model in plan["repeated_models"]:
            again = pd.read_csv(Path(config["llm"]["output_dir"]) / f"repeat_{model}.csv.gz")
            tables["repeatability"].append(
                repeatability(plain, again, replicates, alphas, config["seed"]).assign(model=model)
            )

    first_columns = ["model", "rule", "class"]
    out = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    return {
        name: table[[c for c in first_columns if c in table] + [c for c in table if c not in first_columns]]
        for name, table in out.items()
    }
