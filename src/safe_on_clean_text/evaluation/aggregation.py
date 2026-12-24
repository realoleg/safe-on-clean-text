from __future__ import annotations

import pandas as pd


def aggregate(
    frame: pd.DataFrame,
    keys: list[str],
    replicate: str = "replicate",
    seed: str = "seed",
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """
    Primary aggregation of per-(seed, replicate) rows: mean over seeds per replicate, then median / mean / 2.5% / 97.5%
    over replicates; seed_min / seed_max = range of the per-seed medians (NaN for single-run models).
    Returns one row per (keys, metric).
    """

    metrics = metrics or [
        c for c in frame.columns if c not in [*keys, replicate, seed] and pd.api.types.is_numeric_dtype(frame[c])
    ]
    per_replicate = frame.groupby([*keys, replicate], observed=True, sort=True)[metrics].mean()
    grouped = per_replicate.groupby(level=keys, observed=True)
    statistics = {
        "median": grouped.median(),
        "mean": grouped.mean(),
        "q025": grouped.quantile(0.025),
        "q975": grouped.quantile(0.975),
    }
    per_seed = frame.groupby([*keys, seed], observed=True, sort=True)[metrics].median()
    n_seeds = frame.groupby(keys, observed=True)[seed].nunique()
    seed_groups = per_seed.groupby(level=keys, observed=True)
    statistics["seed_min"] = seed_groups.min().where(n_seeds > 1)
    statistics["seed_max"] = seed_groups.max().where(n_seeds > 1)
    out = pd.concat({name: table.stack(future_stack=True) for name, table in statistics.items()}, axis=1)
    return out.rename_axis([*keys, "metric"]).reset_index()
