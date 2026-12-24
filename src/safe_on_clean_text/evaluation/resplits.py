from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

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


def make_replicates(pool: pd.DataFrame, n_replicates: int, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    (calibration positions, test positions) in the pool for every resplit.
    Resplit r: StratifiedGroupKFold(n_folds, shuffle=True, random_state=r) by group, fold 0 ->
    calibration, fold 1 -> test.
    """

    labels = pool["label"].to_numpy()
    groups = pool["group"].to_numpy()
    replicates = []
    for r in range(n_replicates):
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=r)
        folds = [test_index for _, test_index in splitter.split(pool, labels, groups=groups)]
        replicates.append((np.sort(folds[0]), np.sort(folds[1])))
    return replicates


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
