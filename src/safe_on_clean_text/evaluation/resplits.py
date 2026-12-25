from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.scores import score_frame

# (calibration positions, test positions) in the pool, for every resplit.
Replicates = list[tuple[np.ndarray, np.ndarray]]


def load_pool(config: dict) -> pd.DataFrame:
    """
    The resplit pool from its committed manifest (data/manifest.py), so no text is needed: id, group, label, split and
    the subgroup column if the dataset has one. Resplits keep a group together (post, author or near-identical
    messages).
    """

    return pd.read_csv(Path(config["paths"]["manifests_dir"]) / f"{config['data']['name']}_pool.csv")


def make_replicates(pool: pd.DataFrame, n_replicates: int, seed: int) -> Replicates:
    """
    Every group goes to calibration or test with probability 1/2, independently of its size, its labels, the other
    groups and the other resplits.
    """

    names, group = np.unique(pool["group"].to_numpy(), return_inverse=True)
    in_calibration = np.random.default_rng(seed).random((n_replicates, len(names))) < 0.5
    return [(np.flatnonzero(side[group]), np.flatnonzero(~side[group])) for side in in_calibration]


def load_resplits(config: dict, n_replicates: int | None = None) -> tuple[pd.DataFrame, Replicates]:
    """
    The pool of a dataset and its resplits (default number: evaluation.n_replicates).
    """

    pool = load_pool(config)
    return pool, make_replicates(pool, n_replicates or config["evaluation"]["n_replicates"], config["seed"])


def available_conditions(predictions: pd.DataFrame, conditions: list[str]) -> list[str]:
    """
    Conditions a run has predictions for, in config order (LLM prompts P2-P3 have four).
    """

    present = set(predictions["condition"])
    return [condition for condition in conditions if condition in present]


def pool_frames(predictions: pd.DataFrame, pool: pd.DataFrame, conditions: list[str]) -> dict[str, pd.DataFrame]:
    """
    Predictions with scores for every condition, checked to have the rows, order and labels of the pool.
    """

    frames = {}
    for condition in conditions:
        rows = predictions[predictions["condition"] == condition]
        frame = pd.concat(
            [score_frame(rows[rows["split"] == name]) for name in pool["split"].unique()], ignore_index=True
        )
        for column in ("id", "label"):
            assert np.array_equal(frame[column].to_numpy(), pool[column].to_numpy()), f"{condition}: {column}"
        frames[condition] = frame
    return frames
