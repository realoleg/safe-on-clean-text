from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from safe_on_clean_text.config import all_conditions
from safe_on_clean_text.conformal.methods import predict_sets
from safe_on_clean_text.conformal.scores import RISK_CLASS
from safe_on_clean_text.evaluation.aggregation import aggregate
from safe_on_clean_text.evaluation.resplits import Replicates, available_conditions, load_resplits, pool_frames

# Thresholds from whole texts (M1) or from texts cut the same way as the test texts (M3).
METHODS = ["M1", "M3"]
CLASSES = {RISK_CLASS: "risk", 1 - RISK_CLASS: "safe"}
KEYS = ["replicate", "condition", "method", "alpha"]
COLUMNS = ["model", "condition", "method", "alpha", "class", "metric", "median", "q025", "q975"]
CHANGE_COLUMNS = ["change", "change_q025", "change_q975"]
# Shares are multiples of 1 / n. This only absorbs float error, so that exactly 20 points count as 20.
FLOAT_ERROR = 1e-9

logger = logging.getLogger(__name__)


def answers_of(sets: np.ndarray) -> dict[str, np.ndarray]:
    """
    The four answers, one boolean per text: the answer to a text is its prediction set.
    """

    risk, safe = sets[:, RISK_CLASS], sets[:, 1 - RISK_CLASS]
    return {"only_risk": risk & ~safe, "only_safe": safe & ~risk, "both": risk & safe, "empty": ~risk & ~safe}


def queue_per_1000(risk: Any, safe: Any, risk_share: float) -> Any:
    """
    Texts in the queue per 1,000 at the given share of risk texts, from the shares of risk and of other texts in it.
    """

    return 1000 * (risk_share * risk + (1 - risk_share) * safe)


def answer_shares(
    frames: dict[str, pd.DataFrame], replicates: Replicates, members: dict[str, np.ndarray], alphas: list[float]
) -> dict[str, pd.DataFrame]:
    """
    Shares of the four answers among the test texts of every class, one row per (resplit, condition, method, alpha).
    members: class -> boolean, in pool order. both_or_empty is only for the second reading of the decision rule.
    """

    # Only the columns the sets need: rows are taken from these frames thousands of times.
    frames = {condition: frame[["label", "score_0", "score_1"]] for condition, frame in frames.items()}
    rows: dict[str, list[tuple]] = {name: [] for name in members}
    for replicate, (calibration, test) in enumerate(replicates):
        in_class = {name: member[test] for name, member in members.items()}
        assert all(member.any() for member in in_class.values()), "a class has no test text"
        for condition, frame in frames.items():
            test_rows = frame.iloc[test]
            for method in METHODS:
                calibration_rows = (frames["clean"] if method == "M1" else frame).iloc[calibration]
                for alpha in alphas:
                    answers = answers_of(predict_sets(calibration_rows, test_rows, alpha))
                    for name, member in in_class.items():
                        shares = [answer[member].mean() for answer in answers.values()]
                        rows[name].append((replicate, condition, method, alpha, *shares))
    out = {}
    for name in members:
        table = pd.DataFrame(rows[name], columns=[*KEYS, "only_risk", "only_safe", "both", "empty"])
        table["both_or_empty"] = table["both"] + table["empty"]
        out[name] = table
    return out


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
    Metrics of one run for every (resplit, condition, method, alpha), by class: "risk", "safe" and "all" (queue and
    AUROC). With a subgroup column of the pool also the risk texts with it (risk_<name>) and without (risk_no_<name>).
    """

    frames = pool_frames(predictions, pool, available_conditions(predictions, conditions))
    members = {name: pool["label"].to_numpy() == label for label, name in CLASSES.items()}
    if subgroup:
        marked = pool[subgroup].to_numpy() == 1
        members[f"risk_{subgroup}"] = members["risk"] & marked
        members[f"risk_no_{subgroup}"] = members["risk"] & ~marked
    shares = answer_shares(frames, replicates, members, alphas)
    in_queue = {name: table["only_risk"] + table["both"] for name, table in shares.items()}
    for name in shares.keys() - {"safe"}:
        shares[name]["sensitivity"] = in_queue[name]
    overall = shares["risk"][KEYS].merge(auroc_by_resplit(frames, replicates), on=["replicate", "condition"])
    overall["queue_per_1000"] = queue_per_1000(in_queue["risk"], in_queue["safe"], risk_share)
    return {"risk": shares.pop("risk"), "safe": shares.pop("safe"), "all": overall} | shares


def paired_change(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Every metric minus its value on `clean` in the same resplit (and seed, method, alpha, if the table has them).
    """

    keys = [key for key in ("seed", *KEYS) if key in metrics]
    within = [key for key in keys if key != "condition"]
    names = [column for column in metrics if column not in keys]
    clean = metrics[metrics["condition"] == "clean"].set_index(within)[names]
    assert clean.index.is_unique
    values = metrics.set_index(within)[names]
    changes = values.to_numpy() - clean.loc[values.index].to_numpy()
    return pd.concat([metrics[keys].reset_index(drop=True), pd.DataFrame(changes, columns=names)], axis=1)


def summary_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Median and 2.5-97.5% over resplits of every metric and of its paired change; seeds are averaged within a resplit
    first.
    """

    keys = [key for key in ("condition", "method", "alpha") if key in metrics]
    values, changes = (
        aggregate(frame, keys).set_index([*keys, "metric"]) for frame in (metrics, paired_change(metrics))
    )
    table = values[["median", "q025", "q975"]].copy()
    table[CHANGE_COLUMNS] = changes[["median", "q025", "q975"]]
    return table.reset_index()


def model_table(by_seed: dict[str, dict[str, pd.DataFrame]], conditions: list[str]) -> pd.DataFrame:
    """
    Tidy table of one model from the `resplit_metrics` of its runs, one per seed.
    """

    tables = []
    for name in next(iter(by_seed.values())):
        metrics = pd.concat([parts[name].assign(seed=seed) for seed, parts in by_seed.items()], ignore_index=True)
        tables.append(summary_table(metrics).assign(**{"class": name}))
    table = pd.concat(tables, ignore_index=True)
    order = table["condition"].map(conditions.index)
    return table.iloc[np.lexsort([table.index, order])].reset_index(drop=True)


def decide(table: pd.DataFrame, rule: dict[str, Any], both: str = "both") -> dict[str, Any]:
    """
    The decision rule of docs/decision_rule.md on the tidy table (thresholds from whole texts, M1). A model meets it if,
    on risk texts, the share of "only safe" rises by at least min_only_safe_rise and the share of `both` by at most
    max_both_rise. The finding replicates if at least min_models of rule["models"] meet it.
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


def run_paths(config: dict, model: str) -> list[Path]:
    """
    Stored predictions of one model, one file per seed (LLMs: the prompt).
    """

    runs_dir = Path(config["paths"]["runs_dir"]) / config["data"]["name"]
    paths = sorted((runs_dir / model).glob("seed_*/predictions.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"no predictions in {runs_dir / model}")
    return paths


def stored_run_metrics(path: Path, **settings: Any) -> dict[str, pd.DataFrame]:
    return resplit_metrics(pd.read_csv(path), **settings)


def answers_table(config: dict, models: list[str] | None = None, n_replicates: int | None = None) -> pd.DataFrame:
    """
    The tidy table for stored runs of one dataset (default: all): one row per (model, condition, method, alpha, class,
    metric). Runs are independent, so they are evaluated in parallel processes.
    """

    evaluation, conditions = config["evaluation"], all_conditions(config)
    runs_dir = Path(config["paths"]["runs_dir"]) / config["data"]["name"]
    models = models or sorted(path.name for path in runs_dir.iterdir() if path.is_dir())
    paths = {model: run_paths(config, model) for model in models}
    pool, replicates = load_resplits(config, n_replicates)
    one_run = partial(
        stored_run_metrics,
        pool=pool,
        replicates=replicates,
        conditions=conditions,
        alphas=config["conformal"]["alpha_values"],
        risk_share=evaluation["queue_risk_share"],
        subgroup=evaluation.get("subgroup_column"),
    )
    tables = []
    with ProcessPoolExecutor(max_workers=evaluation["workers"]) as executor:
        runs = executor.map(one_run, [path for model in models for path in paths[model]])
        for model in models:
            by_seed = {path.parent.name: next(runs) for path in paths[model]}
            tables.append(model_table(by_seed, conditions).assign(model=model))
            logger.info("%s: %s", config["data"]["name"], model)
    return pd.concat(tables, ignore_index=True)[[*COLUMNS, *CHANGE_COLUMNS]]
