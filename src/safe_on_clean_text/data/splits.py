from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_split(path: str | Path) -> pd.DataFrame:
    """
    Load one processed CSV split with text as str and label as int.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Processed split not found: {path}")

    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def load_splits(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """
    Load all processed splits needed for transformer.
    """

    data_dir = Path(data_dir)

    return {
        "train": load_split(data_dir / "train.csv"),
        "calibration": load_split(data_dir / "calibration.csv"),
        "validation": load_split(data_dir / "validation.csv"),
        "test": load_split(data_dir / "test.csv"),
    }
