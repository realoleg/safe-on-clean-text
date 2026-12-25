from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset

from safe_on_clean_text.data.splits import deduplicate, save_splits, split_by_group
from safe_on_clean_text.text import normalize_text_key

SPLIT_NAMES = ["train", "validation", "calibration", "test"]
POOL_SPLITS = ["train", "validation", "calibration"]

DOMAIN_TO_SUBREDDITS = {
    "abuse": ["domesticviolence", "survivorsofabuse"],
    "social": ["relationships"],
    "anxiety": ["anxiety", "stress"],
    "ptsd": ["ptsd"],
    "financial": ["almosthomeless", "assistance", "food_pantry", "homeless"],
}
SUBREDDIT_TO_DOMAIN = {
    subreddit: domain for domain, subreddits in DOMAIN_TO_SUBREDDITS.items() for subreddit in subreddits
}

BASE_COLUMNS = [
    "id",
    "post_id",
    "subreddit",
    "domain",
    "text",
    "label",
    "confidence",
    "social_timestamp",
]


def load_dreaddit_dataset(dataset_name: str, revision: str) -> dict[str, pd.DataFrame]:
    dataset = load_dataset(dataset_name, revision=revision)
    return {name: dataset[name].to_pandas() for name in ["train", "validation", "test"]}


def select_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ids, metadata, text, label and the LIWC features; adds the domain. confidence = 0 marks a missing agreement score and
    becomes NaN. Nothing reads the LIWC features, but the split files have committed checksums.
    """

    unknown = sorted(set(df["subreddit"]) - set(SUBREDDIT_TO_DOMAIN))
    if unknown:
        raise ValueError(f"Subreddits without a domain: {unknown}")

    out = df.copy()
    out["domain"] = out["subreddit"].map(SUBREDDIT_TO_DOMAIN)
    out["text"] = out["text"].astype(str).str.strip()
    out["label"] = out["label"].astype(int)
    out["confidence"] = out["confidence"].astype(float).replace(0.0, np.nan)

    if (out["text"] == "").any():
        raise ValueError("Found empty texts.")

    liwc_columns = [col for col in df.columns if col.startswith("lex_liwc_")]
    return out[BASE_COLUMNS + liwc_columns].reset_index(drop=True)


def deduplicate_pool(pool_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Duplicates within the pool, then pool rows that repeat a test row, are dropped; the test split is not changed.
    """

    deduped, stats = deduplicate(pool_df, normalize_text_key(pool_df["text"]))
    test_key = normalize_text_key(test_df["text"])
    in_test = normalize_text_key(deduped["text"]).isin(test_key)
    stats |= {
        "rows_removed_test_duplicates": int(in_test.sum()),
        "test_duplicate_groups": int(test_key[test_key.duplicated()].nunique()),
    }
    return deduped[~in_test].reset_index(drop=True), stats


def check_overlaps(splits: dict[str, pd.DataFrame]) -> dict[tuple[str, str], dict[str, int]]:
    """
    Count shared posts and shared normalized texts for every pair of splits.
    """

    overlaps = {}
    for name_a, name_b in combinations(SPLIT_NAMES, 2):
        df_a, df_b = splits[name_a], splits[name_b]
        overlaps[(name_a, name_b)] = {
            "shared_posts": len(set(df_a["post_id"]) & set(df_b["post_id"])),
            "shared_texts": len(set(normalize_text_key(df_a["text"])) & set(normalize_text_key(df_b["text"]))),
        }
    return overlaps


def build_split_report(
    dataset_name: str,
    raw_sizes: dict[str, int],
    dedup_stats: dict[str, int],
    split_config: dict[str, Any],
    random_state_used: int,
    splits: dict[str, pd.DataFrame],
    overlaps: dict[tuple[str, str], dict[str, int]],
) -> pd.DataFrame:
    """
    Long-format report with columns: section, split, key, value.
    """

    rows: list[tuple[str, str, str, Any]] = []

    rows.append(("source", "all", "dataset_name", dataset_name))
    for split_name, n_rows in raw_sizes.items():
        rows.append(("source", split_name, "n_rows", n_rows))

    for key, value in dedup_stats.items():
        split_name = "test" if key.startswith("test_") else "pool"
        rows.append(("duplicates", split_name, key.removeprefix("test_"), value))

    rows.append(("split_params", "all", "n_splits", split_config["n_splits"]))
    rows.append(("split_params", "all", "random_state_initial", split_config["random_state"]))
    rows.append(("split_params", "all", "random_state_used", random_state_used))
    for split_name in POOL_SPLITS:
        first, last = split_config[f"{split_name}_folds"]
        rows.append(("split_params", split_name, "folds", f"{first}-{last}"))

    for split_name in SPLIT_NAMES:
        df = splits[split_name]
        rows.append(("size", split_name, "n_rows", len(df)))
        rows.append(("size", split_name, "n_posts", df["post_id"].nunique()))
        for label in [0, 1]:
            rows.append(("size", split_name, f"n_label_{label}", int((df["label"] == label).sum())))
        rows.append(("size", split_name, "share_label_1", round(float(df["label"].mean()), 4)))
        rows.append(("size", split_name, "n_confidence_missing", int(df["confidence"].isna().sum())))

        for domain in DOMAIN_TO_SUBREDDITS:
            domain_df = df[df["domain"] == domain]
            rows.append(("domain", split_name, f"{domain}.n_rows", len(domain_df)))
            rows.append(("domain", split_name, f"{domain}.n_label_1", int(domain_df["label"].sum())))

    for (name_a, name_b), counts in overlaps.items():
        for key, value in counts.items():
            rows.append(("overlap", f"{name_a}|{name_b}", key, value))

    return pd.DataFrame(rows, columns=["section", "split", "key", "value"])


def prepare(config: dict) -> None:
    """
    Dreaddit from Hugging Face (pinned revision) -> post-level train / validation / calibration / test splits and
    split_report.csv in data.processed_dir.
    """

    dataset_name = config["data"]["dataset_name"]
    split_config = config["data"]["split"]
    output_dir = Path(config["data"]["processed_dir"])

    raw_splits = load_dreaddit_dataset(dataset_name, config["data"]["revision"])
    raw_sizes = {f"hf_{name}": len(df) for name, df in raw_splits.items()}

    pool_df = select_columns(pd.concat([raw_splits["train"], raw_splits["validation"]], ignore_index=True))
    test_df = select_columns(raw_splits["test"])
    raw_sizes["pool"] = len(pool_df)

    pool_df, dedup_stats = deduplicate_pool(pool_df, test_df)
    pool_splits, random_state_used = split_by_group(pool_df, "post_id", split_config, POOL_SPLITS, ["calibration"])

    processed_splits = {**pool_splits, "test": test_df}
    overlaps = check_overlaps(processed_splits)

    shared = {pair: counts for pair, counts in overlaps.items() if any(counts.values())}
    if shared:
        raise RuntimeError(f"Splits share posts or texts: {shared}")

    report_df = build_split_report(
        dataset_name=dataset_name,
        raw_sizes=raw_sizes,
        dedup_stats=dedup_stats,
        split_config=split_config,
        random_state_used=random_state_used,
        splits=processed_splits,
        overlaps=overlaps,
    )

    save_splits(processed_splits, output_dir)
    report_df.to_csv(output_dir / "split_report.csv", index=False)

    print(report_df.to_string(index=False))
