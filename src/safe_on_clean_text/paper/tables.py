from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from safe_on_clean_text.evaluation.answers import run_paths
from safe_on_clean_text.evaluation.prompts import UNSURE_TO_QUEUE
from safe_on_clean_text.models.llm.confidence import METHOD as CONFIDENCE

MAIN_PROMPTS = ["P1", "template", ""]
KEYS = ["dataset", "model", "prompt", "text", "threshold", "class", "quantity"]
VALUES = ["value", "low", "high"]
CHANGES = ["change", "change_low", "change_high"]
RENAMED = {
    "condition": "text",
    "metric": "quantity",
    "median": "value",
    "q025": "low",
    "q975": "high",
    "change_q025": "change_low",
    "change_q975": "change_high",
}


def threshold_keys(table: pd.DataFrame) -> pd.Series:
    """
    whole_90: threshold from whole texts at 90%; same_90: from texts cut in the same way; damaged_90: from texts with the
    same typos or deleted words.
    """

    damaged = table["condition"].str.startswith(("del_", "typo_"))
    source = np.where(table["method"] == "M1", "whole", np.where(damaged, "damaged", "same"))
    return source + "_" + (100 * (1 - table["alpha"].astype(float))).round().astype(int).astype(str)


def tidy_answers(answers: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    The answers tables of all datasets in one, with the run folder split into model and prompt. Rows that would repeat are
    left out: calibration "on the same cut" for whole texts, and the whole texts of the runs made for chars_160.
    """

    table = pd.concat([part.assign(dataset=name) for name, part in answers.items()], ignore_index=True)
    folder = table["model"].str.partition(f"_{CONFIDENCE}_")
    prompt = folder[2].str.partition("_")
    whole = table["condition"] == "clean"
    repeated = whole & ((table["method"] == "M3") | (prompt[2] == "chars160"))
    table = table.assign(
        model=folder[0] + np.where(prompt[2] == "loose", "_loose", ""),
        prompt=prompt[0],
        threshold=threshold_keys(table),
    )
    table = table[~repeated & (table["metric"] != "both_or_empty")].rename(columns=RENAMED)
    return table[[*KEYS, *VALUES, *CHANGES]].reset_index(drop=True)


def select(table: pd.DataFrame, **allowed: list[str]) -> pd.DataFrame:
    """
    Rows whose columns have one of the allowed values, in the order of the values.
    """

    for column, values in allowed.items():
        table = table[table[column].isin(values)]
    order = [table[column].map({value: i for i, value in enumerate(allowed[column])}) for column in reversed(allowed)]
    return table.iloc[np.lexsort(order)] if order else table


def answer_table(answers: pd.DataFrame, spec: dict[str, Any], paper: dict[str, Any]) -> pd.DataFrame:
    """
    One entry of `answer_tables` in the paper config.
    """

    levels = [f"{100 * (1 - alpha):.0f}" for alpha in spec.get("alphas", [paper["alpha"]])]
    allowed = {
        "dataset": spec["datasets"],
        "model": paper[spec["models"]] if "models" in spec else [*paper["trained"], *paper["llms"]],
        "prompt": spec.get("prompts", MAIN_PROMPTS),
        "threshold": [f"{source}_{level}" for level in levels for source in ("whole", "same", "damaged")],
        "class": spec["classes"],
    }
    if "texts" in spec:
        allowed["text"] = spec["texts"]
    return select(answers, **allowed)


def as_printed(table: pd.DataFrame) -> pd.DataFrame:
    """
    Sensitivity and queue in the units of the main text: risk texts missed, of 100, and queue per 1,000.
    """

    table = table[table["quantity"].isin(["sensitivity", "queue_per_1000"])].copy()
    found = table["quantity"] == "sensitivity"
    table.loc[found, VALUES] = 100 * (1 - table.loc[found, ["value", "high", "low"]].to_numpy())
    return table.replace({"quantity": {"sensitivity": "missed_per_100"}}).rename(columns={"model": "who"})


def queue_points(answers: pd.DataFrame, paper: dict[str, Any]) -> pd.DataFrame:
    """
    Figure 2: every LLM on whole texts, on cut texts, and on cut texts with the threshold from the same cut.
    """

    spec = {"datasets": ["dreaddit", "toxicchat"], "models": "llms", "classes": ["risk", "all"]}
    rows = answer_table(answers, spec | {"texts": ["clean", paper["cut"]]}, paper)
    cut = np.where(rows["threshold"] == "same_90", "needed", "cut")
    return as_printed(rows.assign(case=np.where(rows["text"] == "clean", "whole", cut)))


def remedies(
    answers: pd.DataFrame, thresholds: pd.DataFrame, unsure_remedy: pd.DataFrame, paper: dict[str, Any]
) -> pd.DataFrame:
    """
    Table 1: what we tried on cut Dreaddit posts.
    """

    cut = paper["cut"]
    warned = select(answers, dataset=["dreaddit"], prompt=["P1cut"], text=[cut], threshold=["whole_90"])
    joined = unsure_remedy.assign(threshold=threshold_keys(unsure_remedy)).rename(columns=RENAMED)
    joined = joined[joined["rule"].str.endswith(UNSURE_TO_QUEUE) & (joined["text"] == cut)]
    by_threshold = thresholds[(thresholds["dataset"] == "dreaddit") & (thresholds["text"] == cut)]
    parts = [
        by_threshold.assign(case=by_threshold["threshold"].replace("whole_90", "nothing")),
        warned.assign(case="warning"),
        joined[joined["threshold"] == "whole_90"].assign(case="unsure_queue"),
    ]
    cases = ["nothing", "warning", "unsure_queue", "whole_97", "whole_99", "same_90"]
    return as_printed(select(pd.concat(parts), case=cases, model=paper["llms"])).assign(dataset="dreaddit")


def main_text(
    points: pd.DataFrame, tried: pd.DataFrame, people: dict[str, dict[str, pd.DataFrame]], raters: list[str]
) -> pd.DataFrame:
    """
    Everything the figures and the table of the main text show, with intervals.
    """

    answers = by_dataset(people, "answers")
    own_rows = answers["who"].isin([*raters, *points["who"].unique()])
    shown = answers[own_rows & (answers["text"] == "fragments") & (answers["class"] == "risk")]
    shown = shown[shown["answer"] == "no"].assign(case="cut", quantity="no_per_100")
    shown[VALUES] *= 100
    parts = {"figure1": shown, "figure2": points, "table1": tried}
    table = pd.concat(parts, names=["shown_in"]).reset_index(level=0)
    return table[["shown_in", "dataset", "who", "case", "quantity", *VALUES]].reset_index(drop=True)


def table1(tried: pd.DataFrame) -> pd.DataFrame:
    """
    The remedies as the paper prints them, in whole numbers.
    """

    table = tried.pivot_table(index=["case", "who"], columns="quantity", values="value", sort=False)
    return table.round().astype(int)[["missed_per_100", "queue_per_1000"]].reset_index()


def single_answers(people: dict[str, dict[str, pd.DataFrame]], raters: list[str], llms: list[str]) -> pd.DataFrame:
    """
    Figure 1: every answer to the fragments of risk texts. The answers of the raters alone set the order: from "yes" to
    "no", by their sum (yes -1, can't tell 0, no 1), equal sums by rater A, then B, then C. The LLMs have no part in it.
    """

    parts = []
    for dataset, tables in people.items():
        table = tables["single"]
        table = table[(table["label"] == 1) & (table["condition"] != "clean")]
        votes = table[raters].replace({"yes": -1, "cant_tell": 0, "no": 1}).astype(int)
        order = np.lexsort([table["item"], *(votes[rater] for rater in reversed(raters)), votes.sum(axis="columns")])
        rows = table.iloc[order].assign(dataset=dataset, place=range(1, len(table) + 1))
        parts.append(rows.rename(columns={"condition": "text"}))
    return pd.concat(parts)[["dataset", "place", "item", "text", *raters, *llms]]


def by_dataset(results: dict[str, dict[str, pd.DataFrame]], name: str) -> pd.DataFrame:
    """
    One table of the people analysis for all datasets.
    """

    parts = {dataset: tables[name] for dataset, tables in results.items()}
    return pd.concat(parts, names=["dataset"]).reset_index(level=0).reset_index(drop=True)


def thresholds_tidy(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    table = pd.concat([part.assign(dataset=name) for name, part in tables.items()], ignore_index=True)
    table = table.assign(threshold=threshold_keys(table))
    table = table[(table["condition"] != "clean") | (table["method"] == "M1")]
    # The whole-text queue as a multiple of itself is always 1.
    table = table[(table["metric"] != "queue_ratio") | (table["condition"] != "clean")]
    return table.rename(columns=RENAMED)[["dataset", "model", "text", "threshold", "quantity", *VALUES]]


def prompt_rows(table: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """
    A table of `prompts` at the main level; rows without a level need no threshold.
    """

    kept = table["alpha"].isna() | (table["alpha"] == alpha)
    table = table[kept & (table["metric"] != "both_or_empty")].drop(columns="alpha")
    return table.rename(columns=RENAMED | {"n_posts": "n"})


def decision_table(decisions: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """
    Both rules for ToxicChat: the finding with the first and with the fixed splits, and the human labels.
    """

    rows = [
        {"rule": name, "model": folder.split(f"_{CONFIDENCE}_")[0], "quantity": key, "value": float(value)}
        for name, decision in decisions.items()
        for folder, model in decision["models"].items()
        for key, value in model.items()
        if key in ("only_safe_rise", "both_rise", "above_people", "meets_rule")
    ]
    return pd.DataFrame(rows)


def data_table(configs: dict[str, dict], pools: dict[str, pd.DataFrame], main_runs: dict[str, str]) -> pd.DataFrame:
    """
    Texts per split, and texts, groups and median length of the pool by class.
    """

    rows: list[tuple[str, str, str, str, float]] = []
    for name, config in configs.items():
        manifest = pd.read_csv(Path(config["paths"]["manifests_dir"]) / f"{name}.csv")
        splits = manifest.loc[manifest["split"] != "pool", "split"].value_counts(sort=False)
        rows += [(name, split, "all", "texts", count) for split, count in splits.items()]
        pool = pools[name]
        (path,) = run_paths(config, main_runs[name])
        run = pd.read_csv(path)
        words = run[run["condition"] == "clean"].set_index("id")["n_words"].loc[pool["id"]].to_numpy()
        for group, members in [("all", pool["label"] >= 0), ("risk", pool["label"] == 1), ("safe", pool["label"] == 0)]:
            rows += [
                (name, "pool", group, "texts", int(members.sum())),
                (name, "pool", group, "groups", pool.loc[members, "group"].nunique()),
                (name, "pool", group, "median_words", float(np.median(words[members]))),
            ]
        if "jailbreak" in pool:
            marked = pool["jailbreak"] == 1
            rows.append((name, "pool", "risk_jailbreak", "texts", int((marked & (pool["label"] == 1)).sum())))
            rows.append((name, "pool", "risk_no_jailbreak", "texts", int((~marked & (pool["label"] == 1)).sum())))
    return pd.DataFrame(rows, columns=["dataset", "part", "class", "quantity", "value"])


def numbers(tables: dict[str, pd.DataFrame], paper: dict[str, Any]) -> pd.DataFrame:
    """
    Every number the text can quote: the values of the given tables, named <table>.<key>.<key>..., with interval, count and
    source. Tables with changes also give the change from whole texts; the main text also the smallest and largest value
    among the LLMs.
    """

    parts = []
    for table, frame in tables.items():
        measures = [column for column in [*VALUES, "count", "n"] if column in frame]
        keys = [column for column in frame if column not in [*measures, *CHANGES]]
        pieces = [(frame, "")]
        if "change" in frame:
            changed = frame[frame["text"] != "clean"].drop(columns=VALUES)
            pieces.append((changed.rename(columns=dict(zip(CHANGES, VALUES))), ".change"))
        if table == "appendix_main_text":
            others = [key for key in keys if key != "who"]
            for name in ("min", "max"):
                llms = frame[frame["who"].isin(paper["llms"])]
                extreme = llms.groupby(others, sort=False)["value"].agg(name).reset_index()
                pieces.append((extreme.assign(who=f"{name}_of_llms"), ""))
        for piece, ending in pieces:
            names = piece[keys].astype(str).agg(".".join, axis="columns")
            source = f"tables/{table}.csv"
            parts.append(
                piece[[m for m in measures if m in piece]].assign(
                    name=table.removeprefix("appendix_") + "." + names + ending,
                    source=source,
                )
            )
    out = pd.concat(parts, ignore_index=True).reindex(columns=["name", *VALUES, "count", "n", "source"])
    assert out["name"].is_unique
    return out


def with_names(table: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """
    The table with the names a reader sees instead of keys.
    """

    sources = {"whole": "whole texts", "same": "same cut", "damaged": "same damage"}

    def name(key: Any) -> Any:
        source, _, level = str(key).partition("_")
        return names.get(key, f"{sources[source]}, {level}%" if source in sources and level.isdigit() else key)

    keys = table.select_dtypes(exclude="number").columns
    return table.assign(**{column: table[column].map(name) for column in keys})
