from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from safe_on_clean_text.evaluation.answers import run_paths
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
# Majority answer of the people -> group of excerpts in Table 3.
GROUP_OF_MAJORITY = {"cant_tell": "main", "yes": "most_yes", "no": "most_no"}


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


def main_rows(answers: pd.DataFrame, paper: dict[str, Any]) -> pd.DataFrame:
    """
    The four LLMs with the main prompt on whole and cut texts of both main datasets, thresholds at the main level.
    """

    spec = {"datasets": ["dreaddit", "toxicchat"], "models": "llms", "classes": ["risk", "all"]}
    return answer_table(answers, spec | {"texts": ["clean", paper["cut"]]}, paper)


def table1(answers: pd.DataFrame, paper: dict[str, Any]) -> pd.DataFrame:
    rows = main_rows(answers, paper)
    whole = rows["threshold"].str.startswith("whole")
    shown = rows["quantity"].isin(["sensitivity", "only_safe", "both", "queue_per_1000"])
    return rows[shown & (whole | (rows["quantity"] == "queue_per_1000"))].drop(columns=["prompt", "class"])


def table2(
    answers: pd.DataFrame, thresholds: pd.DataFrame, unsure_remedy: pd.DataFrame, paper: dict[str, Any]
) -> pd.DataFrame:
    """
    Remedies on cut Dreaddit posts: sensitivity and queue of every LLM.
    """

    cut, quantities = paper["cut"], ["sensitivity", "queue_per_1000"]
    warned = select(answers, dataset=["dreaddit"], prompt=["P1cut"], text=[cut], threshold=["whole_90"])
    joined = unsure_remedy.assign(threshold=threshold_keys(unsure_remedy)).rename(columns=RENAMED)
    joined = joined[joined["rule"].str.endswith("can't tell to queue") & (joined["text"] == cut)]
    by_threshold = thresholds[(thresholds["dataset"] == "dreaddit") & (thresholds["text"] == cut)]
    parts = [
        by_threshold.assign(remedy=by_threshold["threshold"]),
        warned.assign(remedy="warning"),
        joined[joined["threshold"] == "whole_90"].assign(remedy="unsure_queue"),
    ]
    remedies = ["whole_90", "warning", "unsure_queue", "whole_95", "whole_97", "whole_99", "same_90"]
    rows = select(pd.concat(parts), remedy=remedies, model=paper["llms"], quantity=quantities)
    return rows[["remedy", "model", "quantity", *VALUES]]


def table3(people: dict[str, pd.DataFrame], paper: dict[str, Any]) -> pd.DataFrame:
    """
    People against LLMs in the main group and the two comparison groups. The model's own "Can't tell" is known for the
    first 25% only, so its n is smaller.
    """

    own = people["own"].assign(group=people["own"]["majority"].map(GROUP_OF_MAJORITY), answer="own_cant_tell")
    rows = pd.concat([people["system"], own.drop(columns="majority")], ignore_index=True)
    return select(rows, group=list(GROUP_OF_MAJORITY.values()), model=paper["llms"])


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
    The decision rule for ToxicChat with the first and with the fixed splits.
    """

    rows = [
        {"splits": splits, "model": folder.split(f"_{CONFIDENCE}_")[0], "quantity": key, "value": float(value)}
        for splits, decision in decisions.items()
        for folder, model in decision["models"].items()
        for key, value in model.items()
        if key in ("only_safe_rise", "both_rise", "meets_rule")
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
    source. Table 1 also gives the change from whole texts and the smallest and largest value among the LLMs.
    """

    parts = []
    for table, frame in tables.items():
        measures = [column for column in [*VALUES, "count", "n"] if column in frame]
        keys = [column for column in frame if column not in [*measures, *CHANGES]]
        pieces = [(frame, "")]
        if "change" in frame:
            changed = frame[frame["text"] != "clean"].drop(columns=VALUES)
            pieces.append((changed.rename(columns=dict(zip(CHANGES, VALUES))), ".change"))
        if table == "table1_main":
            others = [key for key in keys if key != "model"]
            for name in ("min", "max"):
                extreme = frame.groupby(others, sort=False)["value"].agg(name).reset_index()
                pieces.append((extreme.assign(model=f"{name}_of_llms"), ""))
        for piece, ending in pieces:
            names = piece[keys].astype(str).agg(".".join, axis="columns")
            source = f"tables/{table}.csv"
            parts.append(
                piece[[m for m in measures if m in piece]].assign(
                    name=table.split("_", 1)[0 if table.startswith("table") else 1] + "." + names + ending,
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
