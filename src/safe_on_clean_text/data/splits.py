from __future__ import annotations

from itertools import count
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def duplicates(frame: pd.DataFrame, key: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Among rows with the same key: every copy if the labels differ (conflicting), every copy but the first if they do
    not.
    """

    conflicting = frame.groupby(key)["label"].transform("nunique") > 1
    return conflicting, key.duplicated() & ~conflicting


def deduplicate(frame: pd.DataFrame, key: pd.Series) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    The rows without `duplicates`, with their index, and the counts for the split report.
    """

    conflicting, extra_copy = duplicates(frame, key)
    stats = {
        "duplicate_groups": int(key[key.duplicated()].nunique()),
        "conflicting_label_groups": int(key[conflicting].nunique()),
        "rows_removed_extra_copies": int(extra_copy.sum()),
        "rows_removed_conflicting_labels": int(conflicting.sum()),
    }
    return frame[~conflicting & ~extra_copy], stats


def split_by_group(
    frame: pd.DataFrame, group: str, split_config: dict, names: list[str], checked: list[str]
) -> tuple[dict[str, pd.DataFrame], int]:
    """
    StratifiedGroupKFold by the group column, stratified by label; the fold ranges <name>_folds -> splits. Tries
    random_state, + 1, + 2, ... until every checked split has min_rows rows and min_rows_per_class of each class.
    Returns the splits and the random_state used.
    """

    for random_state in count(split_config["random_state"]):
        splitter = StratifiedGroupKFold(n_splits=split_config["n_splits"], shuffle=True, random_state=random_state)
        folds = np.full(len(frame), -1)
        for fold, (_, members) in enumerate(splitter.split(frame, frame["label"], groups=frame[group])):
            folds[members] = fold
        splits = {}
        for name in names:
            first, last = split_config[f"{name}_folds"]
            splits[name] = frame[(folds >= first) & (folds <= last)].reset_index(drop=True)
        assert sum(len(df) for df in splits.values()) == len(frame)
        smallest_class = [min((splits[name]["label"] == label).sum() for label in (0, 1)) for name in checked]
        if (
            min(len(splits[name]) for name in checked) >= split_config["min_rows"]
            and min(smallest_class) >= split_config["min_rows_per_class"]
        ):
            break
    return splits, random_state


def save_splits(splits: dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(output_dir / f"{name}.csv", index=False)


def load_split(path: Path) -> pd.DataFrame:
    """
    One processed split with text as str.
    """

    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `safe-on-clean-text prepare` first")
    return pd.read_csv(path).astype({"text": str})


def load_splits(config: dict) -> dict[str, pd.DataFrame]:
    """
    All splits of a dataset, by name.
    """

    data_dir = Path(config["data"]["processed_dir"])
    return {name: load_split(data_dir / f"{name}.csv") for name in config["data"]["splits"]}
