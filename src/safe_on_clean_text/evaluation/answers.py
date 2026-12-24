from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from safe_on_clean_text.config import all_conditions
from safe_on_clean_text.conformal.scores import RISK_CLASS
from safe_on_clean_text.evaluation.aggregation import aggregate
from safe_on_clean_text.evaluation.resplits import available_conditions, load_pool, make_replicates, pool_frames
from safe_on_clean_text.evaluation.runs import evaluate_run

# One threshold per class, calibrated on whole texts (M1) or on texts cut the same way as the test texts (M3).
METHODS = ["M1", "M3"]
# The answer to a text is its prediction set; names of the indicators in conformal/metrics.py.
ANSWERS = {"only_risk": "flag", "only_safe": "dismiss", "both": "full", "empty": "empty"}
CLASSES = {RISK_CLASS: "risk", 1 - RISK_CLASS: "safe"}
RUN_KEYS = ["seed", "replicate", "condition", "method", "alpha"]
COLUMNS = ["model", "condition", "method", "alpha", "class", "metric", "median", "q025", "q975"]
CHANGE_COLUMNS = ["change", "change_q025", "change_q975"]
# Shares are multiples of 1 / n. This only absorbs float error, so that exactly 20 points count as 20.
FLOAT_ERROR = 1e-9

Replicates = list[tuple[np.ndarray, np.ndarray]]


def class_shares(long: pd.DataFrame, label: int) -> pd.DataFrame:
    """
    Per row of `evaluate_run`: shares of the four answers among the test texts of one class. both_or_empty is only for
    the second reading of the decision rule.
    """

    shares = pd.DataFrame({answer: long[f"{indicator}_{label}"] for answer, indicator in ANSWERS.items()})
    shares["both_or_empty"] = shares["both"] + shares["empty"]
    if label == RISK_CLASS:
        shares["sensitivity"] = shares["only_risk"] + shares["both"]
    return shares


def queue_per_1000(risk: pd.DataFrame, safe: pd.DataFrame, risk_share: float) -> pd.Series:
    """
    Texts per 1,000 whose set contains the risk label, at the given share of risk texts. Empty sets are not in the queue.
    """

    in_queue = [shares["only_risk"] + shares["both"] for shares in (risk, safe)]
    return 1000 * (risk_share * in_queue[0] + (1 - risk_share) * in_queue[1])


def auroc_by_resplit(frames: dict[str, pd.DataFrame], replicates: Replicates) -> pd.DataFrame:
    """
    AUROC of the risk score on the test texts of every resplit. Ranks allow infinite scores.
    """

    rows = []
    for condition, frame in frames.items():
        labels, scores = frame["label"].to_numpy(), frame["score_0"].to_numpy()
        for replicate, (_, test) in enumerate(replicates):
            rows.append((replicate, condition, roc_auc_score(labels[test], rankdata(scores[test]))))
    return pd.DataFrame(rows, columns=["replicate", "condition", "auroc"])


def subgroup_replicates(replicates: Replicates, members: np.ndarray) -> Replicates:
    """
    The same calibration texts, so the same thresholds; only the test texts in `members` (boolean, pool order).
    """

    return [(calibration, test[members[test]]) for calibration, test in replicates]


def resplit_metrics(
    predictions: pd.DataFrame,
    pool: pd.DataFrame,
    replicates: Replicates,
    conditions: list[str],
    alphas: list[float],
    risk_share: float,
    subgroup: str | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Metrics of one run for every (resplit, condition, method, alpha), by class: "risk", "safe" and "all" (queue and AUROC). With
    a subgroup column of the pool also the risk texts with (risk_<name>) and without it (risk_no_<name>).
    """

    keys = ["replicate", "condition", "method", "alpha"]
    long = evaluate_run(predictions, pool, replicates, conditions, METHODS, alphas)
    shares = {name: class_shares(long, label) for label, name in CLASSES.items()}
    frames = pool_frames(predictions, pool, available_conditions(predictions, conditions))
    overall = long[keys].merge(auroc_by_resplit(frames, replicates), on=["replicate", "condition"], how="left")
    overall["queue_per_1000"] = queue_per_1000(shares["risk"], shares["safe"], risk_share)
    out = {name: pd.concat([long[keys], frame], axis=1) for name, frame in shares.items()} | {"all": overall}

    if subgroup:
        is_risk, has_it = pool["label"].to_numpy() == RISK_CLASS, pool[subgroup].to_numpy() == 1
        for name, members in [(f"risk_{subgroup}", is_risk & has_it), (f"risk_no_{subgroup}", is_risk & ~has_it)]:
            part = evaluate_run(
                predictions, pool, subgroup_replicates(replicates, members), conditions, METHODS, alphas
            )
            out[name] = pd.concat([part[keys], class_shares(part, RISK_CLASS)], axis=1)
    return out


def paired_change(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Every metric minus its value on `clean` in the same resplit (and seed, method, alpha).
    """

    keys = [key for key in RUN_KEYS if key != "condition"]
    names = [column for column in metrics.columns if column not in RUN_KEYS]
    clean = metrics[metrics["condition"] == "clean"].set_index(keys)[names]
    assert clean.index.is_unique
    values = metrics.set_index(keys)[names]
    changes = values.to_numpy() - clean.loc[values.index].to_numpy()
    return pd.concat([metrics[RUN_KEYS].reset_index(drop=True), pd.DataFrame(changes, columns=names)], axis=1)


def summary_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Median and 2.5-97.5% over resplits of every metric and of its paired change; seeds are averaged within a resplit first.
    """

    keys = ["condition", "method", "alpha"]
    values, changes = (
        aggregate(frame, keys).set_index([*keys, "metric"]) for frame in (metrics, paired_change(metrics))
    )
    table = values[["median", "q025", "q975"]].copy()
    table[CHANGE_COLUMNS] = changes[["median", "q025", "q975"]]
    return table.reset_index()


def model_table(
    runs: dict[str, pd.DataFrame], pool: pd.DataFrame, replicates: Replicates, conditions: list[str], **settings: Any
) -> pd.DataFrame:
    """
    Tidy table of one model from the predictions of its runs, one per seed.
    """

    by_seed = {seed: resplit_metrics(run, pool, replicates, conditions, **settings) for seed, run in runs.items()}
    tables = []
    for name in next(iter(by_seed.values())):
        metrics = pd.concat([parts[name].assign(seed=seed) for seed, parts in by_seed.items()], ignore_index=True)
        tables.append(summary_table(metrics).assign(**{"class": name}))
    table = pd.concat(tables, ignore_index=True)
    order = table["condition"].map(conditions.index)
    return table.iloc[np.lexsort([table.index, order])].reset_index(drop=True)


def decide(table: pd.DataFrame, rule: dict[str, Any], both: str = "both") -> dict[str, Any]:
    """
    The decision rule of docs/decision_rule.md on the tidy table (thresholds from whole texts, M1). A model meets it if, on risk texts, the share of "only
    safe" rises by at least min_only_safe_rise and the share of `both` by at most max_both_rise. The finding
    replicates if at least min_models of rule["models"] meet it.
    """

    rows = table[
        (table["class"] == "risk")
        & (table["condition"] == rule["condition"])
        & (table["method"] == "M1")
        & (table["alpha"] == rule["alpha"])
    ].set_index(["model", "metric"])["change"]
    models = {}
    for model in rule["models"]:
        only_safe, both_rise = float(rows[model, "only_safe"]), float(rows[model, both])
        first = only_safe >= rule["min_only_safe_rise"] - FLOAT_ERROR
        second = both_rise <= rule["max_both_rise"] + FLOAT_ERROR
        models[model] = {
            "only_safe_rise": only_safe,
            f"{both}_rise": both_rise,
            "first_condition": first,
            "second_condition": second,
            "meets_rule": first and second,
        }
    n_met = sum(model["meets_rule"] for model in models.values())
    return {"replicates": n_met >= rule["min_models"], "models_met": n_met, "models": models}


def load_runs(runs_dir: Path, model: str) -> dict[str, pd.DataFrame]:
    """
    Predictions of every seed (LLMs: the prompt) of one model.
    """

    paths = sorted((runs_dir / model).glob("seed_*/predictions.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"no predictions in {runs_dir / model}")
    return {path.parent.name: pd.read_csv(path) for path in paths}


def stored_model_table(
    model: str, runs_dir: Path, pool: pd.DataFrame, replicates: Replicates, conditions: list[str], **settings: Any
) -> pd.DataFrame:
    return model_table(load_runs(runs_dir, model), pool, replicates, conditions, **settings).assign(model=model)


def answers_table(
    config: dict, models: list[str], group_column: str | None = None, n_replicates: int | None = None
) -> pd.DataFrame:
    """
    The tidy table for stored runs of one dataset: one row per (model, condition, method, alpha, class, metric). Models are
    independent, so they are evaluated in parallel processes.
    """

    evaluation = config["evaluation"]
    subgroup = evaluation.get("subgroup_column")
    pool = load_pool(
        Path(config["data"]["processed_dir"]),
        config["data"]["pool_splits"],
        group_column or evaluation["group_column"],
        [subgroup] if subgroup else [],
    )
    replicates = make_replicates(pool, int(n_replicates or evaluation["n_replicates"]), int(config["seed"]))
    one_model = partial(
        stored_model_table,
        runs_dir=Path(config["paths"]["runs_dir"]) / config["data"]["name"],
        pool=pool,
        replicates=replicates,
        conditions=all_conditions(config),
        alphas=[float(alpha) for alpha in config["conformal"]["alpha_values"]],
        risk_share=float(evaluation["queue_risk_share"]),
        subgroup=subgroup,
    )
    with ProcessPoolExecutor(max_workers=int(evaluation["workers"])) as executor:
        tables = list(executor.map(one_model, models))
    return pd.concat(tables, ignore_index=True)[[*COLUMNS, *CHANGE_COLUMNS]]
