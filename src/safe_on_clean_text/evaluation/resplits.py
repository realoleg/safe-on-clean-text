from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.scores import score_frame


def load_pool(
    data_dir: Path, pool_splits: list[str], group_column: str, extra_columns: list[str] | None = None
) -> pd.DataFrame:
    """
    The resplit pool: the rows of pool_splits in that order, with the columns the evaluation needs;
    "group" = the column resplits keep together (post, author or near-identical messages); extra_columns are kept.
    """

    pool = pd.concat(
        [pd.read_csv(data_dir / f"{name}.csv").assign(split=name) for name in pool_splits], ignore_index=True
    )
    return pool.assign(group=pool[group_column])[["id", "group", "label", "split", *(extra_columns or [])]]


def make_replicates(pool: pd.DataFrame, n_replicates: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    (calibration positions, test positions) in the pool for every resplit. Every group goes to calibration or test with
    probability 1/2, independently of its size, its labels, the other groups and the other resplits.
    """

    names, group = np.unique(pool["group"].to_numpy(), return_inverse=True)
    in_calibration = np.random.default_rng(seed).random((n_replicates, len(names))) < 0.5
    return [(np.flatnonzero(side[group]), np.flatnonzero(~side[group])) for side in in_calibration]


def available_conditions(predictions: pd.DataFrame, conditions: list[str]) -> list[str]:
    """
    Conditions a run has predictions for, in config order (LLM prompts P2-P3 have four).
    """

    present = set(predictions["condition"])
    return [condition for condition in conditions if condition in present]


def pool_frames(predictions: pd.DataFrame, pool: pd.DataFrame, conditions: list[str]) -> dict[str, pd.DataFrame]:
    """
    Evaluation frame of the pool (same rows and order) for every condition.
    """

    frames = {}
    for condition in conditions:
        rows = predictions[predictions["condition"] == condition]
        frame = pd.concat(
            [score_frame(rows[rows["split"] == name]) for name in pool["split"].unique()], ignore_index=True
        )
        assert np.array_equal(frame["id"].to_numpy(), pool["id"].to_numpy())
        frames[condition] = frame
    return frames
