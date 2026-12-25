from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import pandas as pd

from safe_on_clean_text.degradations import (
    EXTRA_TEXTS,
    LENGTH_BUCKET_LABELS,
    QWERTY_NEIGHBORS,
    RANDOM_FAMILIES,
    build_condition_texts,
    load_condition_texts,
    make_stream,
    parse_condition,
    stream_seed,
)
from safe_on_clean_text.provenance import file_sha256


def is_subsequence(short: list[str], long: list[str]) -> bool:
    remaining = iter(long)
    return all(word in remaining for word in short)


def check_typos(clean: str, low: str, high: str) -> bool:
    """
    Same length; every change is an ASCII letter replaced by a QWERTY neighbor (case kept);
    every change of the lower level appears in the higher level with the same replacement.
    """

    if not len(clean) == len(low) == len(high):
        return False

    for original, char_low, char_high in zip(clean, low, high, strict=True):
        for changed in (char_low, char_high):
            if changed != original and (
                original.lower() not in QWERTY_NEIGHBORS
                or changed.lower() not in QWERTY_NEIGHBORS[original.lower()]
                or changed.isupper() != original.isupper()
            ):
                return False
        if char_low != original and char_high != char_low:
            return False

    return True


def check_conditions(
    texts: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    conditions: list[str],
    base_seed: int,
) -> list[tuple[str, str, Any]]:
    """
    Checks of the degraded texts, computed on the texts read back from disk. Returns (split, key, value) rows.
    """

    rows: list[tuple[str, str, Any]] = []
    families = {condition: parse_condition(condition)[0] for condition in conditions if condition != "clean"}

    for split_name, df in splits.items():
        by_condition = {
            condition: texts[(texts["split"] == split_name) & (texts["condition"] == condition)]
            .set_index("id")["text"]
            .loc[df["id"].to_numpy()]
            .tolist()
            for condition in conditions
        }
        originals = df["text"].astype(str).tolist()

        rows.append((split_name, "clean_equals_original", by_condition["clean"] == originals))

        for condition, family in families.items():
            if family in ("head", "tail"):
                fraction = parse_condition(condition)[1]
                ok = True
                for original, degraded in zip(originals, by_condition[condition], strict=True):
                    words = original.split()
                    keep_n = max(1, math.ceil(len(words) * fraction))
                    expected = words[:keep_n] if family == "head" else words[-keep_n:]
                    ok &= degraded.split() == expected
                rows.append((split_name, f"{condition}_exact_words", ok))
            elif family == "chars":
                expected_texts = [original[: parse_condition(condition)[1]] for original in originals]
                rows.append((split_name, f"{condition}_exact_characters", by_condition[condition] == expected_texts))

        for family in RANDOM_FAMILIES:
            levels = sorted(
                (condition for condition, fam in families.items() if fam == family),
                key=lambda condition: parse_condition(condition)[1],
            )
            for low, high in itertools.pairwise(levels):
                if family == "del":
                    ok = all(
                        is_subsequence(t_high.split(), t_low.split())
                        and is_subsequence(t_low.split(), original.split())
                        for original, t_low, t_high in zip(
                            originals, by_condition[low], by_condition[high], strict=True
                        )
                    )
                else:
                    ok = all(
                        check_typos(original, t_low, t_high)
                        for original, t_low, t_high in zip(
                            originals, by_condition[low], by_condition[high], strict=True
                        )
                    )
                rows.append((split_name, f"{low}_nested_in_{high}", ok))

    # One stream per (example, family): seeds and the first draws must all differ.
    ids = pd.concat([df["id"] for df in splits.values()]).tolist()
    seeds = [stream_seed(base_seed, example_id, family) for example_id in ids for family in RANDOM_FAMILIES]
    first_draws = [
        tuple(make_stream(base_seed, example_id, family).random(2)) for example_id in ids for family in RANDOM_FAMILIES
    ]
    rows.append(("all", "stream_pairs", len(seeds)))
    rows.append(("all", "stream_unique_seeds", len(set(seeds))))
    rows.append(("all", "stream_unique_first_draws", len(set(first_draws))))
    rows.append(("all", "streams_unique", len(set(seeds)) == len(set(first_draws)) == len(seeds)))

    return rows


def conditions_report(
    texts: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    conditions: list[str],
    base_seed: int,
    texts_path: Path,
    check_rows: list[tuple[str, str, Any]],
) -> pd.DataFrame:
    """
    Long-format report with columns: section, split, key, value.
    """

    rows: list[tuple[str, str, str, Any]] = []

    rows.append(("source", "all", "base_seed", base_seed))
    rows.append(("source", "all", "conditions", " ".join(conditions)))
    rows.append(("file", "all", "conditions_file", texts_path.name))
    rows.append(("file", "all", "conditions_sha256", file_sha256(texts_path)))
    rows.append(("file", "all", "conditions_rows", len(texts)))

    for split_name in splits:
        split_texts = texts[texts["split"] == split_name]
        clean_words = split_texts.loc[split_texts["condition"] == "clean", "n_words"].sum()

        for condition in conditions:
            cond = split_texts[split_texts["condition"] == condition]
            rows.append(("length", split_name, f"{condition}.min_words", int(cond["n_words"].min())))
            rows.append(("length", split_name, f"{condition}.median_words", float(cond["n_words"].median())))
            counts = cond["length_bucket"].value_counts()
            for bucket in LENGTH_BUCKET_LABELS:
                rows.append(("length", split_name, f"{condition}.{bucket}", int(counts.get(bucket, 0))))

            family = condition.split("_")[0]
            if family == "del":
                rows.append(
                    (
                        "rate",
                        split_name,
                        f"{condition}.deleted_word_share",
                        round(1 - cond["n_words"].sum() / clean_words, 4),
                    )
                )
            if family == "typo":
                originals = splits[split_name].set_index("id")["text"].loc[cond["id"].to_numpy()]
                changed = sum(
                    a != b for o, d in zip(originals, cond["text"], strict=True) for a, b in zip(o, d, strict=True)
                )
                letters = sum(char.lower() in QWERTY_NEIGHBORS for text in originals for char in text)
                rows.append(("rate", split_name, f"{condition}.changed_letter_share", round(changed / letters, 4)))

    for split_name, key, value in check_rows:
        rows.append(("checks", split_name, key, value))

    return pd.DataFrame(rows, columns=["section", "split", "key", "value"])


def build_conditions(config: dict) -> None:
    """
    Degraded texts of every condition for data.degraded_splits (conditions.csv) and conditions_report.csv in
    data.processed_dir.
    """

    base_seed = int(config["seed"])
    data_dir = Path(config["data"]["processed_dir"])
    conditions = config["conditions"]

    splits = {name: pd.read_csv(data_dir / f"{name}.csv") for name in config["data"]["degraded_splits"]}

    texts_path = data_dir / "conditions.csv"
    report_path = data_dir / "conditions_report.csv"

    build_condition_texts(splits, conditions, base_seed).to_csv(texts_path, index=False)

    # Checks and report use the texts read back from disk, exactly as the models will see them.
    texts = load_condition_texts(texts_path)
    check_rows = check_conditions(texts, splits, conditions, base_seed)
    report = conditions_report(texts, splits, conditions, base_seed, texts_path, check_rows)
    report.to_csv(report_path, index=False)

    print("Saved condition texts to: ", texts_path.resolve())
    print("Saved report to: ", report_path.resolve())
    print(report[report["section"].isin(["file", "rate", "checks"])].to_string(index=False))

    failed = [(split_name, key) for split_name, key, value in check_rows if isinstance(value, bool) and not value]
    if failed:
        raise RuntimeError(f"Condition checks failed: {failed}")


def build_extra_texts(config: dict) -> None:
    """
    Texts of `extra_texts` -> conditions_extra.csv in data.processed_dir. conditions.csv is not touched.
    """

    data_dir = Path(config["data"]["processed_dir"])
    texts = pd.concat(
        [
            build_condition_texts(
                {entry["split"]: pd.read_csv(data_dir / f"{entry['split']}.csv")},
                [entry["condition"]],
                int(config["seed"]),
            )
            for entry in config["extra_texts"]
        ],
        ignore_index=True,
    )
    texts.to_csv(data_dir / EXTRA_TEXTS, index=False)
    if load_condition_texts(data_dir / EXTRA_TEXTS)["text"].tolist() != texts["text"].tolist():
        raise RuntimeError(f"{EXTRA_TEXTS} does not read back as written")
