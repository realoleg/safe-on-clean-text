from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy.sparse import coo_matrix, csr_matrix, diags, triu
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer

from safe_on_clean_text.data.dreaddit import normalize_text_key
from safe_on_clean_text.text import word_count

COLUMNS = ["id", "conv_id", "group", "group_old", "label", "jailbreak", "text"]
LABEL_NAMES = {1: "toxic", 0: "other"}


def load_messages(dataset_name: str, subset: str, revision: str) -> pd.DataFrame:
    """
    User messages of the official train and test parts together. id = row number (train, then test); label = toxicity;
    jailbreak = the dataset's own label, used only to describe results.
    """

    parts = load_dataset(dataset_name, subset, revision=revision)
    raw = pd.concat([parts[name].to_pandas() for name in ["train", "test"]], ignore_index=True)
    return pd.DataFrame(
        {
            "id": raw.index,
            "conv_id": raw["conv_id"],
            "label": raw["toxicity"].astype(int),
            "jailbreak": raw["jailbreaking"].astype(int),
            "text": raw["user_input"].astype(str).str.strip(),
            "human_annotation": raw["human_annotation"],
        }
    )


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Identical texts up to whitespace: conflicting labels -> drop every copy, else keep the first copy.
    Returns the frame after the first and after the second step.
    """

    key = normalize_text_key(frame["text"])
    consistent = frame[frame.groupby(key)["label"].transform("nunique") == 1]
    return consistent, consistent[~key[consistent.index].duplicated()]


def word_sequences(texts: pd.Series, n: int) -> csr_matrix:
    """
    Texts x distinct sequences of n words, 1 if the text has the sequence. Case and punctuation are ignored.
    """

    return CountVectorizer(token_pattern=r"\w+", ngram_range=(n, n), binary=True, dtype=np.int32).fit_transform(texts)


def template_pairs(texts: pd.Series, n: int) -> pd.DataFrame:
    """
    Every pair of texts that shares a sequence of n words: positions a < b and similarity = weight of the shared
    sequences / square root of the weight of the lighter text. A sequence found in k of N texts weighs log(N / k), so
    stock phrases count little. The square root lies between the shared amount, which would link long texts by chance, and
    the shared part, which would miss long templates with many changes.
    """

    counts = word_sequences(texts, n)
    weights = np.log(len(texts) / np.asarray(counts.sum(axis=0)).ravel())
    totals = counts @ weights
    shared = triu(counts @ diags(weights) @ counts.T, k=1).tocoo()
    lighter = np.minimum(totals[shared.row], totals[shared.col])
    with np.errstate(invalid="ignore"):  # 0 / 0 if every sequence of a text is in all texts
        similarity = np.nan_to_num(shared.data / np.sqrt(lighter))
    return pd.DataFrame({"a": shared.row, "b": shared.col, "similarity": similarity})


def near_pairs(texts: pd.Series, n: int) -> pd.DataFrame:
    """
    The first rule, kept for group_old and the check messages. Every pair of texts that shares a sequence of n words:
    positions a < b and similarity = shared distinct sequences / sequences of the shorter text.
    """

    counts = word_sequences(texts, n)
    sizes = np.asarray(counts.sum(axis=1)).ravel()
    shared = triu(counts @ counts.T, k=1).tocoo()
    similarity = shared.data / np.minimum(sizes[shared.row], sizes[shared.col])
    return pd.DataFrame({"a": shared.row, "b": shared.col, "similarity": similarity})


def group_ids(ids: pd.Series, pairs: pd.DataFrame, max_similarity: float) -> np.ndarray:
    """
    Group of every text: texts linked by pairs above max_similarity, directly or through others. Named by its first id.
    """

    links = pairs[pairs["similarity"] > max_similarity]
    graph = coo_matrix((np.ones(len(links)), (links["a"], links["b"])), shape=(len(ids), len(ids)))
    component = connected_components(graph, directed=False)[1]
    return ids.groupby(component).transform("min").to_numpy()


def sample_per_class(frame: pd.DataFrame, sizes: dict[int, int], seed: int) -> pd.DataFrame:
    """
    Up to sizes[label] rows of every class, in id order.
    """

    rows = [frame[frame["label"] == label] for label in sizes]
    samples = [df.sample(n=min(size, len(df)), random_state=seed) for df, size in zip(rows, sizes.values())]
    return pd.concat(samples).sort_values("id").reset_index(drop=True)


def split_report(steps: dict[str, pd.DataFrame], splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Long report (section, split, key, value): messages left after each filter; groups and word counts per split and class.
    """

    rows: list[tuple[str, str, str, Any]] = []
    for step, frame in steps.items():
        for label, name in LABEL_NAMES.items():
            rows.append(("filter", "all", f"{step}.{name}", int((frame["label"] == label).sum())))
    for split, frame in splits.items():
        rows.append(("groups", split, "n_groups", frame["group"].nunique()))
        rows.append(
            ("groups", split, "groups_with_both_labels", int((frame.groupby("group")["label"].nunique() > 1).sum()))
        )
        for label, name in LABEL_NAMES.items():
            members = frame[frame["label"] == label]
            largest = members["group"].value_counts().head(5)
            rows.append(("groups", split, f"{name}.n_groups", members["group"].nunique()))
            rows.append(("groups", split, f"{name}.largest", " ".join(map(str, largest))))
            quartiles = word_count(members["text"]).quantile([0.25, 0.5, 0.75])
            rows += [("words", split, f"{name}.q{int(100 * q)}", value) for q, value in quartiles.items()]
    return pd.DataFrame(rows, columns=["section", "split", "key", "value"])


def border_pairs_text(frame: pd.DataFrame, pairs: pd.DataFrame, max_similarity: float, n_per_side: int) -> str:
    """
    The pairs closest to the cut on both sides, with full texts, for reading; below it also only those in different
    groups, the copies the rule could have missed.
    """

    linked = pairs["similarity"] > max_similarity
    above = pairs[linked].sort_values(["similarity", "a", "b"]).head(n_per_side)
    unlinked = pairs[~linked].sort_values(["similarity", "a", "b"], ascending=[False, True, True])
    group = frame["group"].to_numpy()
    apart = unlinked[group[unlinked["a"]] != group[unlinked["b"]]].head(n_per_side)
    below = unlinked.head(n_per_side)
    lines = [f"# Pairs closest to the cut (linked if similarity > {max_similarity})"]
    for title, side in [("Linked", above), ("Not linked", below), ("Not linked, different groups", apart)]:
        for pair in side.itertuples():
            a, b = frame.iloc[pair.a], frame.iloc[pair.b]
            same = "same group" if a["group"] == b["group"] else "different groups"
            lines.append(f"\n## {title}: {pair.similarity:.3f}, {same}")
            lines += [f"\n[{row['id']}, {LABEL_NAMES[row['label']]}]\n{row['text']}" for row in (a, b)]
    return "\n".join(lines) + "\n"


def prepare(config: dict) -> None:
    """
    ToxicChat from Hugging Face (pinned revision) -> pool.csv (messages with groups; nothing is trained, so there are no
    training parts), check.csv (short messages outside the pool), split_report.csv and border_pairs.md in
    data.processed_dir.
    """

    data, seed = config["data"], int(config["seed"])
    sizes = {1: int(data["max_toxic"]), 0: int(data["max_other"])}
    near, first_rule = data["near_identical"], data["near_identical_old"]
    max_similarity, max_similarity_old = float(near["max_similarity"]), float(first_rule["max_similarity"])
    output_dir = Path(data["processed_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    messages = load_messages(data["dataset_name"], data["subset"], data["revision"])
    annotated = messages[messages["human_annotation"]]
    words = word_count(annotated["text"])
    long = annotated[words >= int(data["min_words"])]
    consistent, unique = deduplicate(long)
    unique = unique.reset_index(drop=True)

    pairs = template_pairs(unique["text"], int(near["n_words"]))
    unique["group"] = group_ids(unique["id"], pairs, max_similarity)
    pairs_old = near_pairs(unique["text"], int(first_rule["n_words"]))
    unique["group_old"] = group_ids(unique["id"], pairs_old, max_similarity_old)
    pool = sample_per_class(unique, sizes, seed)

    # Check messages: shorter than the pool allows and not linked to any message the pool was drawn from (first
    # rule, so that they stay the ones that were checked).
    first, last = data["check_words"]
    short = deduplicate(annotated[words.between(first, last)])[1]
    both = pd.concat([unique, short], ignore_index=True)
    links = near_pairs(both["text"], int(first_rule["n_words"]))
    links = links[(links["similarity"] > max_similarity_old) & (links["a"] < len(unique))]
    free = short[~short["id"].isin(both["id"].iloc[links["b"]])]
    free = free.assign(group=free["id"], group_old=free["id"])
    check = sample_per_class(free, dict.fromkeys(sizes, int(data["check_per_class"])), seed)

    splits = {"pool": pool, "check": check}
    for name, frame in splits.items():
        frame[COLUMNS].to_csv(output_dir / f"{name}.csv", index=False)
    steps = {
        "all": messages,
        "human_annotated": annotated,
        "long_enough": long,
        "no_conflicting_duplicates": consistent,
        "no_duplicates": unique,
        "sampled": pool,
    }
    report = split_report(steps, splits)
    report.to_csv(output_dir / "split_report.csv", index=False)
    (output_dir / "border_pairs.md").write_text(
        border_pairs_text(unique, pairs, max_similarity, int(near["n_border_pairs"]))
    )
    print(report.to_string(index=False))
