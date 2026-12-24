from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.methods import METHODS, predict_sets
from safe_on_clean_text.conformal.metrics import (
    INDICATORS,
    reference_band,
    reweight,
    summarize_indicators,
    triage_frame,
)
from safe_on_clean_text.evaluation.resplits import available_conditions, pool_frames

logger = logging.getLogger(__name__)

CLASS_INDICATORS = [name for name in INDICATORS if name != "covered"]
LONG_METRICS = (
    ["n", "n_0", "n_1", "coverage", "c0", "c1", "sensitivity"]
    + CLASS_INDICATORS
    + [f"{name}_{label}" for name in CLASS_INDICATORS for label in [0, 1]]
)


def evaluate_run(
    predictions: pd.DataFrame,
    pool: pd.DataFrame,
    replicates: list[tuple[np.ndarray, np.ndarray]],
    conditions: list[str],
    methods: list[str],
    alphas: list[float],
) -> pd.DataFrame:
    """
    Metrics of one run: one row per (replicate, condition, method, alpha). Conditions without predictions are skipped.
    """

    conditions = available_conditions(predictions, conditions)
    # Only the columns the sets need: rows are taken from these frames thousands of times.
    frames = {
        condition: frame[["label", "score_0", "score_1"]]
        for condition, frame in pool_frames(predictions, pool, conditions).items()
    }

    rows: list[dict[str, Any]] = []
    for replicate, (calibration_positions, test_positions) in enumerate(replicates):
        calibration_by_condition = {condition: frame.iloc[calibration_positions] for condition, frame in frames.items()}

        for condition in conditions:
            test = frames[condition].iloc[test_positions]
            labels = test["label"].to_numpy()

            for method in methods:
                source = METHODS[method].calibration
                calibration = calibration_by_condition["clean" if source == "clean" else condition]
                calibration_labels = calibration["label"].to_numpy()

                for alpha in alphas:
                    sets, n_infinite = predict_sets(calibration, test, method, alpha)
                    summary = summarize_indicators(triage_frame(sets, labels), labels)
                    rows.append(
                        {
                            "replicate": replicate,
                            "condition": condition,
                            "method": method,
                            "calibration": source,
                            "alpha": alpha,
                            "n_calibration": len(calibration_labels),
                            "n_calibration_0": int((calibration_labels == 0).sum()),
                            "n_calibration_1": int((calibration_labels == 1).sum()),
                            "n_infinite_thresholds": n_infinite,
                            **{metric: summary[metric] for metric in LONG_METRICS},
                        }
                    )

        if (replicate + 1) % 100 == 0:
            logger.info("resplit %d/%d", replicate + 1, len(replicates))

    return pd.DataFrame(rows)


def add_band_flags(table: pd.DataFrame) -> pd.DataFrame:
    """
    Per replicate: is coverage (c0, c1) below / inside / above its reference band at that replicate's sizes.
    Sensitivity uses the class-1 band.
    Adds the columns in place.
    """

    out = table
    for metric, n_calibration, n_test in [
        ("coverage", "n_calibration", "n"),
        ("c0", "n_calibration_0", "n_0"),
        ("c1", "n_calibration_1", "n_1"),
        ("sensitivity", "n_calibration_1", "n_1"),
    ]:
        sizes = out[[n_calibration, n_test, "alpha"]].drop_duplicates()
        bands = {
            (a, b, c): reference_band(int(a), int(b), float(c)) for a, b, c in sizes.itertuples(index=False, name=None)
        }
        low_high = np.array([bands[key] for key in zip(out[n_calibration], out[n_test], out["alpha"])])
        out[f"{metric}_below_band"] = (out[metric] < low_high[:, 0]).astype(float)
        out[f"{metric}_above_band"] = (out[metric] > low_high[:, 1]).astype(float)
        out[f"{metric}_in_band"] = 1.0 - out[f"{metric}_below_band"] - out[f"{metric}_above_band"]
    return out


def add_prevalence_metrics(table: pd.DataFrame, prevalence_grid: list[float]) -> pd.DataFrame:
    out = table
    for prevalence in prevalence_grid:
        at_prevalence = reweight(out, prevalence)
        out[f"coverage_pi={prevalence}"] = at_prevalence["coverage"]
        out[f"workload_per_1000_pi={prevalence}"] = 1000 * at_prevalence["workload"]
        out[f"uncertainty_referrals_per_1000_pi={prevalence}"] = 1000 * at_prevalence["uncertainty_referral"]
    return out


def quantile_summary(table: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """
    Long summary: one row per (keys, metric) with the number of values, mean, median, 2.5% and 97.5% quantiles.
    Computed on the wide table (no melt), so memory stays proportional to the input.
    """

    grouped = table.groupby(keys, observed=True, sort=True)[metrics]
    quantiles = grouped.quantile([0.025, 0.5, 0.975])
    statistics = {
        "mean": grouped.mean(),
        "q025": quantiles.xs(0.025, level=-1),
        "median": quantiles.xs(0.5, level=-1),
        "q975": quantiles.xs(0.975, level=-1),
    }
    out = (
        pd.concat({name: frame.stack() for name, frame in statistics.items()}, axis=1)
        .rename_axis([*keys, "metric"])
        .reset_index()
    )
    sizes = grouped.size().rename("n_values").reset_index()
    out = out.merge(sizes, on=keys, how="left")
    return out[[*keys, "metric", "n_values", "mean", "median", "q025", "q975"]]
