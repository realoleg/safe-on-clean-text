from __future__ import annotations

import pandas as pd


def aggregate(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """
    Primary aggregation of per-(seed, replicate) rows: mean over seeds per replicate, then median and 2.5-97.5% over
    replicates of every other numeric column. Returns one row per (keys, metric).
    """

    others = [column for column in frame.columns if column not in [*keys, "replicate", "seed"]]
    metrics = [column for column in others if pd.api.types.is_numeric_dtype(frame[column])]
    per_replicate = frame.groupby([*keys, "replicate"], observed=True, sort=True)[metrics].mean()
    grouped = per_replicate.groupby(level=keys, observed=True)
    statistics = {"median": grouped.median(), "q025": grouped.quantile(0.025), "q975": grouped.quantile(0.975)}
    out = pd.concat({name: table.stack(future_stack=True) for name, table in statistics.items()}, axis=1)
    return out.rename_axis([*keys, "metric"]).reset_index()
