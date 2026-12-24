from __future__ import annotations

from pathlib import Path

import pandas as pd

from safe_on_clean_text.config import load_config
from safe_on_clean_text.conformal.methods import METHODS
from safe_on_clean_text.evaluation.resplits import load_pool, make_replicates
from safe_on_clean_text.evaluation.runs import add_band_flags, add_prevalence_metrics, quantile_summary, evaluate_run

REQUIRED_COLUMNS = ["id", "split", "condition", "label", "n_words", "prob_stress", "logit_stress", "logit_not_stress"]
REPORT_METRICS = [
    "coverage",
    "c0",
    "c1",
    "c1_below_band",
    "workload_per_1000_pi=0.1",
    "uncertainty_referrals_per_1000_pi=0.1",
]


def reliability_report(
    predictions_path: str | Path,
    output_dir: str | Path,
    config_path: str = "configs/dreaddit.yaml",
    methods: list[str] | None = None,
    n_replicates: int | None = None,
) -> pd.DataFrame:
    """
    Reliability report of one model's predictions on a dataset of this repository.

    predictions_path: a CSV (optionally .gz) in the format of results/runs/<dataset>/<model>/seed_<seed>/predictions.csv.gz:
        one row per (id, split, condition) with the columns in REQUIRED_COLUMNS, covering every pool id (calibration
        and test) of the config's dataset for at least the clean condition; validation rows are ignored.
    output_dir: receives long.parquet (per resplit x condition x method x alpha), summary.csv (median and 2.5-97.5% over
        resplits of every metric) and report.csv (the headline table returned here).
    methods: conformal methods (default M0, M1, M3).
    n_replicates: number of grouped resplits (default: the config's, 1,000).

    Returns one row per (condition, method, alpha, metric) with the median and 2.5-97.5% over resplits for coverage,
    class coverage c0 / c1, the share of resplits whose c1 is below its reference band (expected about 2.5% when the
    class-conditional guarantee holds), and workload (not dismissed) and referrals (full or empty sets) per 1,000 screened at prevalence 0.10.
    """

    config = load_config(config_path)
    evaluation = config["evaluation"]
    data_dir = Path(config["data"]["processed_dir"])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pool_splits = config["data"]["pool_splits"]
    missing_splits = [name for name in pool_splits if not (data_dir / f"{name}.csv").exists()]
    if missing_splits:
        raise FileNotFoundError(
            f"{data_dir} lacks the prepared splits {missing_splits}; run `safe-on-clean-text prepare` first"
        )

    predictions = pd.read_csv(predictions_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in predictions.columns]
    if missing:
        raise ValueError(f"predictions file lacks columns {missing}")
    if "clean" not in set(predictions["condition"]):
        raise ValueError("predictions file has no clean condition")

    pool = load_pool(data_dir, pool_splits, evaluation["group_column"])
    replicates = make_replicates(
        pool, int(n_replicates or evaluation["n_replicates"]), int(evaluation["resplit_folds"])
    )
    long = evaluate_run(
        predictions,
        pool,
        replicates,
        config["conditions"],
        methods or list(METHODS),
        [float(alpha) for alpha in config["conformal"]["alpha_values"]],
    )
    long.to_parquet(output_dir / "long.parquet", index=False, compression="zstd")

    long = add_prevalence_metrics(add_band_flags(long), [float(p) for p in config["conformal"]["prevalence_grid"]])
    metrics = [c for c in long.columns if c not in ["replicate", "condition", "method", "calibration", "alpha"]]
    summary = quantile_summary(long, ["condition", "method", "alpha"], metrics)
    summary.to_csv(output_dir / "summary.csv", index=False)
    report = summary[summary["metric"].isin(REPORT_METRICS)].copy()
    # For the band flag the mean over resplits is the share of resplits below the band.
    report.loc[report["metric"] == "c1_below_band", "median"] = report.loc[report["metric"] == "c1_below_band", "mean"]
    report = report.rename(columns={"median": "value"})[
        ["condition", "method", "alpha", "metric", "value", "q025", "q975", "n_values"]
    ]
    report.loc[report["metric"] == "c1_below_band", ["q025", "q975"]] = float("nan")
    report.to_csv(output_dir / "report.csv", index=False)
    return report
