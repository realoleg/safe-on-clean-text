from __future__ import annotations

import pandas as pd

from safe_on_clean_text.conformal.scores import RISK_CLASS
from safe_on_clean_text.conformal.sets import predict_sets
from safe_on_clean_text.evaluation.aggregation import aggregate
from safe_on_clean_text.evaluation.answers import KEYS, queue_per_1000, run_paths, summary_table
from safe_on_clean_text.evaluation.prompts import queue_metrics
from safe_on_clean_text.evaluation.resplits import Replicates, load_resplits, pool_frames


def queue_ratios(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Queue on a text divided by the queue on whole texts with whole-text thresholds (M1), within each resplit.
    """

    whole = metrics[(metrics["condition"] == "clean") & (metrics["method"] == "M1")]
    whole = whole.set_index("replicate")["queue_per_1000"]
    ratio = metrics["queue_per_1000"].to_numpy() / whole.loc[metrics["replicate"]].to_numpy()
    return metrics.drop(columns=["sensitivity", "queue_per_1000"]).assign(queue_ratio=ratio)


def leaving_share(
    frames: dict[str, pd.DataFrame], replicates: Replicates, cut: str, alpha: float, risk_share: float
) -> pd.DataFrame:
    """
    Among the test texts that are in the queue only whole or only cut, the share that leaves it when the text is cut,
    for every resplit. Both are counted per 1,000 texts at the given share of risk texts, as the queue. Thresholds from
    whole texts (M1).
    """

    labels = frames["clean"]["label"].to_numpy()
    rows = []
    for replicate, (calibration, test) in enumerate(replicates):
        source = frames["clean"].iloc[calibration]
        whole, short = (
            predict_sets(source, frames[condition].iloc[test], alpha)[:, RISK_CLASS] for condition in ("clean", cut)
        )
        risk = labels[test] == RISK_CLASS
        leaves, changes = (
            queue_per_1000(texts[risk].mean(), texts[~risk].mean(), risk_share)
            for texts in (whole & ~short, whole != short)
        )
        rows.append((replicate, cut, "M1", alpha, leaves / changes))
    return pd.DataFrame(rows, columns=[*KEYS, "leaves_queue"])


def threshold_table(config: dict, runs: dict[str, str], cut: str, alphas: list[float], alpha: float) -> pd.DataFrame:
    """
    Sensitivity and queue on whole and cut texts for thresholds from whole texts (M1) at every level of alphas, next to
    calibration on the same cut (M3) at alpha; at alpha also the queue as a multiple of the whole-text queue, and the
    share of `leaving_share`. Every rule is one cut-off on the same risk score, so all of them lie on one curve of
    sensitivity against queue.
    """

    pool, replicates = load_resplits(config)
    risk_share = config["evaluation"]["queue_risk_share"]
    tables = []
    for model, folder in runs.items():
        (path,) = run_paths(config, folder)
        frames = pool_frames(pd.read_csv(path), pool, ["clean", cut])
        whole = queue_metrics(frames, replicates, "M1", alphas, risk_share)
        same = queue_metrics(frames, replicates, "M3", [alpha], risk_share)
        ratios = queue_ratios(pd.concat([whole[whole["alpha"] == alpha], same], ignore_index=True))
        metrics = pd.concat([whole, same], ignore_index=True)
        tables += [summary_table(part).assign(model=model) for part in (metrics, ratios)]
        leaving = leaving_share(frames, replicates, cut, alpha, risk_share)
        tables.append(aggregate(leaving, ["condition", "method", "alpha"]).assign(model=model))
    return pd.concat(tables, ignore_index=True)
