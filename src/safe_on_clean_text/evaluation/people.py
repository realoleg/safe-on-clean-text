from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.methods import predict_sets
from safe_on_clean_text.conformal.metrics import triage_frame
from safe_on_clean_text.evaluation.answers import ANSWERS, CLASSES, run_paths
from safe_on_clean_text.evaluation.prompts import unsure_first
from safe_on_clean_text.evaluation.resplits import load_pool, pool_frames

RATERS = ["rater_a", "rater_b", "rater_c"]
CHOICES = ["yes", "no", "cant_tell"]


def majority(answers: pd.DataFrame) -> pd.Series:
    """
    The answer at least two of the three raters gave, or "split".
    """

    counts = np.column_stack([(answers == choice).sum(axis="columns") for choice in CHOICES])
    names = np.array(CHOICES)[counts.argmax(axis=1)]
    return pd.Series(np.where(counts.max(axis=1) >= 2, names, "split"), index=answers.index)


def load_labels(path: Path, pool: pd.DataFrame) -> pd.DataFrame:
    """
    The human answers, one row per excerpt, checked against the pool. Everything is read as text: a post_id such as
    887e64 must not become a number.
    """

    labels = pd.read_csv(path, dtype=str)
    labels["id"], labels["label"] = labels["dreaddit_id"].astype(int), labels["label"].astype(int)
    known = pool.set_index("id")["label"].reindex(labels["id"]).to_numpy()
    if not np.array_equal(known, labels["label"].to_numpy()):
        raise ValueError(f"{path}: ids or labels that are not in the pool")
    if not labels[RATERS].isin(CHOICES).all(axis=None) or not majority(labels[RATERS]).equals(labels["majority"]):
        raise ValueError(f"{path}: unknown answers, or a majority that does not follow from the raters")
    return labels


def excerpt_groups(labels: pd.DataFrame) -> dict[str, pd.Series]:
    """
    Groups of fragments the systems are compared on. "main": most raters can't tell.
    """

    cut = labels["condition"] != "clean"
    most = {choice: cut & (labels["majority"] == choice) for choice in CHOICES}
    a, b, c = (labels[rater] == "cant_tell" for rater in RATERS)
    main = most["cant_tell"]
    return {
        "main": main,
        "most_yes": most["yes"],
        "most_no": most["no"],
        "without_a": cut & b & c,
        "without_b": cut & a & c,
        "a_or_c": cut & (a | c),
        "main_head_25": main & (labels["condition"] == "head_25"),
        "main_tail_25": main & (labels["condition"] == "tail_25"),
        "main_risk": main & (labels["label"] == 1),
        "main_safe": main & (labels["label"] == 0),
    }


def wilson_interval(count: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """
    95% Wilson interval of a share. Counts averaged over seeds need not be whole numbers.
    """

    share, spread = count / n, z**2 / n
    centre = share + spread / 2
    half = z * np.sqrt(share * (1 - share) / n + spread / (4 * n))
    # Exact ends at 0 and 1, where rounding could cross them.
    low = 0.0 if count == 0 else (centre - half) / (1 + spread)
    high = 1.0 if count == n else (centre + half) / (1 + spread)
    return float(low), float(high)


def share_row(count: float, n: int) -> dict[str, float]:
    low, high = wilson_interval(count, n)
    return {"count": count, "n": n, "value": count / n, "low": low, "high": high}


def fleiss_kappa(counts: np.ndarray) -> np.ndarray:
    """
    Fleiss' kappa from the number of raters per answer, shape (..., items, answers).
    """

    raters = counts[0].sum() if counts.ndim == 2 else counts[0, 0].sum()
    observed = ((counts**2).sum(axis=-1) - raters).mean(axis=-1) / (raters * (raters - 1))
    chance = (counts.mean(axis=-2) / raters) ** 2
    expected = chance.sum(axis=-1)
    return (observed - expected) / (1 - expected)


def agreement(labels: pd.DataFrame, n_draws: int, seed: int) -> pd.DataFrame:
    """
    Fleiss' kappa for three answers and for "yes" against the rest, on whole posts and on fragments, with 95% bootstrap
    intervals over excerpts.
    """

    rng = np.random.default_rng(seed)
    whole = labels["condition"] == "clean"
    rows = []
    for text, part in [("clean", labels[whole]), ("fragments", labels[~whole])]:
        three = np.column_stack([(part[RATERS] == choice).sum(axis="columns") for choice in CHOICES])
        yes = np.column_stack([three[:, 0], three[:, 1:].sum(axis=1)])
        draws = rng.integers(len(part), size=(n_draws, len(part)))
        for answers, counts in [("three_answers", three), ("yes_or_not", yes)]:
            low, high = np.percentile(fleiss_kappa(counts[draws]), [2.5, 97.5])
            rows.append((text, answers, float(fleiss_kappa(counts)), low, high, len(part)))
    return pd.DataFrame(rows, columns=["text", "answers", "value", "low", "high", "n"])


def what_people_see(labels: pd.DataFrame) -> pd.DataFrame:
    """
    Answers of the majority and of each rater, for whole posts and fragments, by dataset label.
    """

    text = np.where(labels["condition"] == "clean", "clean", "fragments")
    rows = []
    for rater in ["majority", *RATERS]:
        for (name, label), part in labels.groupby([text, "label"]):
            for answer in [*CHOICES, *(["split"] if rater == "majority" else [])]:
                count = int((part[rater] == answer).sum())
                rows.append(
                    {"rater": rater, "text": name, "label": CLASSES[label], "answer": answer}
                    | share_row(count, len(part))
                )
    return pd.DataFrame(rows)


def answers_without_own_post(
    frames: dict[str, pd.DataFrame], pool: pd.DataFrame, labels: pd.DataFrame, alpha: float
) -> pd.DataFrame:
    """
    The four answers (0 or 1) of a system to every excerpt. The thresholds come from the whole posts of the pool, without
    any text of the same post.
    """

    position = pd.Series(pool.index, index=pool["id"])
    group = pool["group"].to_numpy()
    rows = []
    for example_id, condition in zip(labels["id"], labels["condition"]):
        k = position[example_id]
        test = frames[condition].iloc[[k]]
        sets, _ = predict_sets(frames["clean"][group != group[k]], test, "M1", alpha)
        rows.append(triage_frame(sets, test["label"].to_numpy()))
    indicators = pd.concat(rows, ignore_index=True)
    return pd.DataFrame({answer: indicators[name] for answer, name in ANSWERS.items()})


def people_tables(
    config: dict, labels_path: Path, runs: dict[str, str], unsure_runs: dict[str, str], alpha: float, n_draws: int
) -> dict[str, pd.DataFrame]:
    """
    People against models. runs, unsure_runs: model -> run folder with the main prompt and with "Can't tell".
    system: the four answers in every group of `excerpt_groups`, averaged over seeds. own: how often "Can't tell" is the
    model's own most likely answer to the first 25% of a post, by majority answer of the people.
    """

    pool = load_pool(config)
    labels = load_labels(labels_path, pool)
    groups = excerpt_groups(labels)
    conditions = list(labels["condition"].unique())

    system, own = [], []
    for model, folder in runs.items():
        by_seed = [
            answers_without_own_post(pool_frames(pd.read_csv(path), pool, conditions), pool, labels, alpha)
            for path in run_paths(config, folder)
        ]
        answers = sum(by_seed) / len(by_seed)
        for group, members in groups.items():
            for answer in ANSWERS:
                count = float(answers.loc[members, answer].sum())
                system.append({"group": group, "model": model, "answer": answer} | share_row(count, int(members.sum())))
    for model, folder in unsure_runs.items():
        (path,) = run_paths(config, folder)
        frame = pool_frames(pd.read_csv(path), pool, ["head_25"])["head_25"]
        unsure = pd.Series(unsure_first(frame), index=frame["id"])
        for choice in [*CHOICES, "split"]:
            ids = labels.loc[(labels["condition"] == "head_25") & (labels["majority"] == choice), "id"]
            own.append({"majority": choice, "model": model} | share_row(int(unsure[ids].sum()), len(ids)))
    return {
        "people": what_people_see(labels),
        "system": pd.DataFrame(system),
        "own": pd.DataFrame(own),
        "agreement": agreement(labels, n_draws, int(config["seed"])),
    }
