from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.methods import predict_sets
from safe_on_clean_text.conformal.metrics import triage_frame
from safe_on_clean_text.conformal.scores import RISK_CLASS
from safe_on_clean_text.evaluation.answers import ANSWERS, CLASSES, FLOAT_ERROR, run_paths
from safe_on_clean_text.evaluation.resplits import load_pool, pool_frames

RATERS = ["rater_a", "rater_b", "rater_c"]
CHOICES = ["yes", "no", "cant_tell"]
# What an answer of the system says in the words of the raters. An empty set says nothing and stays on its own.
CHOICE_OF_ANSWER = {"only_risk": "yes", "only_safe": "no", "both": "cant_tell", "empty": "empty"}


def load_labels(path: Path, pool: pd.DataFrame) -> pd.DataFrame:
    """
    The human answers, one row per excerpt, checked against the pool. Everything is read as text: a post_id such as
    887e64 must not become a number.
    """

    labels = pd.read_csv(path, dtype=str).rename(columns={"dreaddit_id": "id"})
    labels["id"], labels["label"] = labels["id"].astype(int), labels["label"].astype(int)
    known = pool.set_index("id")["label"].reindex(labels["id"]).to_numpy()
    if not np.array_equal(known, labels["label"].to_numpy()):
        raise ValueError(f"{path}: ids or labels that are not in the pool")
    if not labels[RATERS].isin(CHOICES).all(axis=None):
        raise ValueError(f"{path}: unknown answers")
    return labels


def rater_answers(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    One 0/1 column per choice for every rater, and "people": the mean of the three raters, each with the same weight.
    """

    raters = {rater: pd.DataFrame({choice: labels[rater] == choice for choice in CHOICES}) * 1.0 for rater in RATERS}
    return {"people": sum(raters.values()) / len(raters)} | raters


def text_groups(labels: pd.DataFrame) -> dict[str, pd.Series]:
    """
    Whole texts, fragments, and each cut on its own if a dataset has more than one.
    """

    cut = labels["condition"] != "clean"
    cuts = labels.loc[cut, "condition"].unique()
    each = {name: labels["condition"] == name for name in cuts} if len(cuts) > 1 else {}
    return {"clean": ~cut, "fragments": cut} | each


def wilson_interval(count: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """
    95% Wilson interval of a share. Counts averaged over seeds or raters need not be whole numbers.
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


def answers_without_own_post(
    frames: dict[str, pd.DataFrame], pool: pd.DataFrame, labels: pd.DataFrame, alpha: float
) -> pd.DataFrame:
    """
    The answers (0 or 1) of a system to every excerpt, in the words of the raters. The thresholds come from the whole texts
    of the pool, without any text of the same group (post or message template).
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
    return pd.DataFrame({CHOICE_OF_ANSWER[answer]: indicators[name] for answer, name in ANSWERS.items()})


def answer_shares(who: str, answers: pd.DataFrame, labels: pd.DataFrame, texts: dict[str, pd.Series]) -> list[dict]:
    """
    Share of every answer by text and dataset label.
    """

    return [
        {"who": who, "text": text, "class": name, "answer": answer}
        | share_row(float(answers.loc[members & (labels["label"] == label), answer].sum()), int(n))
        for text, members in texts.items()
        for label, name in CLASSES.items()
        if (n := (members & (labels["label"] == label)).sum())
        for answer in answers
    ]


def people_tables(
    config: dict, labels_path: Path, runs: dict[str, str], alpha: float, n_draws: int
) -> dict[str, pd.DataFrame]:
    """
    People against models on one dataset. runs: model -> run folder. Answers of a system are averaged over its seeds.
    single: every answer to every excerpt, for the runs with one seed.
    answers: share of every answer, by rater or model, text and dataset label. "fragments_whole" is the system on the whole
    versions of the fragments; people read other whole texts.
    gaps: on fragments of risk texts, the share a system calls safe minus the share the raters call "no" (their mean and
    each rater), with a 95% bootstrap interval over texts.
    quiet: how many risk fragments a system calls safe among those no rater called "no", and among those most raters
    could not tell.
    """

    pool = load_pool(config)
    labels = load_labels(labels_path, pool)
    texts = text_groups(labels)
    people = rater_answers(labels)
    risk = labels["label"] == RISK_CLASS
    rng = np.random.default_rng(int(config["seed"]))
    fragments = {text: np.flatnonzero(risk & members) for text, members in texts.items() if text != "clean"}
    draws = {text: rng.choice(places, size=(n_draws, len(places))) for text, places in fragments.items()}
    quiet_groups = {"nobody_no": people["people"]["no"] == 0, "most_cant_tell": people["people"]["cant_tell"] > 0.5}

    answers = [row for who, frame in people.items() for row in answer_shares(who, frame, labels, texts)]
    single, gaps, quiet = labels[["item", "id", "label", "condition", *RATERS]].copy(), [], []
    for model, folder in runs.items():
        cut, whole = [], []
        for path in run_paths(config, folder):
            frames = pool_frames(pd.read_csv(path), pool, list(labels["condition"].unique()))
            cut.append(answers_without_own_post(frames, pool, labels, alpha))
            whole.append(answers_without_own_post(frames, pool, labels.assign(condition="clean"), alpha))
        if len(cut) == 1:
            single[model] = cut[0].idxmax(axis="columns")
        system, system_whole = sum(cut) / len(cut), sum(whole) / len(whole)
        answers += answer_shares(model, system, labels, texts)
        answers += answer_shares(model, system_whole, labels, {"fragments_whole": texts["fragments"]})
        for text, places in fragments.items():
            for who, frame in people.items():
                gap = (system["no"] - frame["no"]).to_numpy()
                low, high = np.percentile(gap[draws[text]].mean(axis=1), [2.5, 97.5])
                gaps.append((text, model, who, gap[places].mean(), low, high, len(places)))
        for group, members in quiet_groups.items():
            chosen = members & risk & texts["fragments"]
            row = share_row(float(system.loc[chosen, "no"].sum()), int(chosen.sum()))
            quiet.append({"group": group, "model": model} | row)
    return {
        "single": single,
        "answers": pd.DataFrame(answers),
        "gaps": pd.DataFrame(gaps, columns=["text", "model", "against", "value", "low", "high", "n"]),
        "quiet": pd.DataFrame(quiet),
        "agreement": agreement(labels, n_draws, int(config["seed"])),
    }


def decide_people(gaps: pd.DataFrame, rule: dict) -> dict:
    """
    The rule "Human labels on ToxicChat" of docs/decision_rule.md: a model meets it if it calls at least min_above_people
    more fragments safe than the raters do on average. The finding holds if at least min_models meet it.
    """

    rows = gaps[(gaps["text"] == "fragments") & (gaps["against"] == "people")].set_index("model")["value"]
    models = {
        model: {
            "above_people": float(rows[model]),
            "meets_rule": bool(rows[model] >= rule["min_above_people"] - FLOAT_ERROR),
        }
        for model in rule["models"]
    }
    n_met = sum(model["meets_rule"] for model in models.values())
    return {"holds": n_met >= rule["min_models"], "models_met": n_met, "models": models}
