from __future__ import annotations

import pandas as pd


def aggregate(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """
    Mean over seeds within each resplit, then median and 2.5-97.5% over resplits of every column that is not a key.
    Returns one row per (keys, metric).
    """

    metrics = [column for column in frame if column not in [*keys, "replicate", "seed"]]
    per_replicate = frame.groupby([*keys, "replicate"], observed=True, sort=True)[metrics].mean()
    grouped = per_replicate.groupby(level=keys, observed=True)
    statistics = {"median": grouped.median(), "q025": grouped.quantile(0.025), "q975": grouped.quantile(0.975)}
    out = pd.concat({name: table.stack(future_stack=True) for name, table in statistics.items()}, axis=1)
    return out.rename_axis([*keys, "metric"]).reset_index()
