from __future__ import annotations

import pandas as pd

from safe_on_clean_text.evaluation.answers import run_paths, summary_table
from safe_on_clean_text.evaluation.prompts import queue_metrics
from safe_on_clean_text.evaluation.resplits import load_pool, make_replicates, pool_frames


def queue_ratios(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Queue on a text divided by the queue on whole texts with whole-text thresholds (M1), within each resplit.
    """

    whole = metrics[(metrics["condition"] == "clean") & (metrics["method"] == "M1")]
    whole = whole.set_index("replicate")["queue_per_1000"]
    ratio = metrics["queue_per_1000"].to_numpy() / whole.loc[metrics["replicate"]].to_numpy()
    return metrics.drop(columns=["sensitivity", "queue_per_1000"]).assign(queue_ratio=ratio)


def threshold_table(
    config: dict, runs: dict[str, str], cut: str, alphas: list[float], alpha: float, n_replicates: int | None = None
) -> pd.DataFrame:
    """
    Sensitivity and queue on whole and cut texts for thresholds from whole texts (M1) at every level of alphas, next to
    calibration on the same cut (M3) at alpha; at alpha also the queue as a multiple of the whole-text queue. Every rule
    is one cut-off on the same risk score, so all of them lie on one curve of sensitivity against queue.
    """

    evaluation = config["evaluation"]
    pool = load_pool(config)
    replicates = make_replicates(pool, int(n_replicates or evaluation["n_replicates"]), int(config["seed"]))
    risk_share = float(evaluation["queue_risk_share"])
    tables = []
    for model, folder in runs.items():
        (path,) = run_paths(config, folder)
        frames = pool_frames(pd.read_csv(path), pool, ["clean", cut])
        whole = queue_metrics(frames, replicates, "M1", alphas, risk_share)
        same = queue_metrics(frames, replicates, "M3", [alpha], risk_share)
        ratios = queue_ratios(pd.concat([whole[whole["alpha"] == alpha], same], ignore_index=True))
        metrics = pd.concat([whole, same], ignore_index=True)
        tables += [summary_table(part).assign(model=model) for part in (metrics, ratios)]
    return pd.concat(tables, ignore_index=True)
