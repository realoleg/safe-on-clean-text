from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from safe_on_clean_text.config import all_conditions
from safe_on_clean_text.models.llm.cache import AnswerCache
from safe_on_clean_text.models.llm.clients import build_model
from safe_on_clean_text.models.llm.confidence import METHOD, moderator_probabilities
from safe_on_clean_text.models.llm.prompts import answer_prefix, plan_prompts
from safe_on_clean_text.models.llm.run import answer_examples, plan_entries, planned_examples
from safe_on_clean_text.models.predictions import check_probabilities, save_predictions
from safe_on_clean_text.provenance import commit_hash, library_versions, timestamp, save_json
from safe_on_clean_text.text import word_count


class CachedAnswersOnly:
    """
    Stands in for a model during export: every answer must come from the cache (export never calls a model).
    """

    calls = 0

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(
            f"Cache miss ({name}): the export never calls a model; run `safe-on-clean-text llm run` first."
        )


def prediction_frame(
    rows: list[dict[str, Any]], examples: list[tuple[Any, str, str, str]], labels: pd.Series
) -> pd.DataFrame:
    """
    Rows in the shared schema (no text): id, split, condition, label, n_words, prob_not_stress, prob_stress and
    log-probability columns logit_not_stress = log P(no), logit_stress = log P(yes) (their difference is the log-odds;
    the LAC scores use it). An exact 0 gives -inf. Probabilities are recomputed from P(yes) and P(no), so both tails keep
    full precision. Prompts that offer "Can't tell" have its probability in prob_unsure, on the scale of exp(logit_*).
    """

    frame = pd.DataFrame(
        {
            "id": [example[0] for example in examples],
            "split": [example[1] for example in examples],
            "condition": [example[2] for example in examples],
        }
    )
    frame["label"] = labels.loc[frame["id"]].to_numpy()
    frame["n_words"] = word_count(pd.Series([example[3] for example in examples])).to_numpy()
    p_yes = np.array([row["p_yes"] for row in rows], dtype=np.float64)
    p_no = np.array([row["p_no"] for row in rows], dtype=np.float64)
    frame["prob_not_stress"] = p_no / (p_yes + p_no)
    frame["prob_stress"] = p_yes / (p_yes + p_no)
    with np.errstate(divide="ignore"):
        frame["logit_not_stress"] = np.log(p_no)
        frame["logit_stress"] = np.log(p_yes)
    if "p_unsure" in rows[0]:
        frame["prob_unsure"] = [row["p_unsure"] for row in rows]
    return frame


def exclude_unparsed(frame: pd.DataFrame, pool_splits: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    An id unparsed (NaN) in any condition is excluded from the pool in all conditions,
    so all conditions share one id set; unparsed validation rows are dropped as well. Returns the counts.
    """

    unparsed = frame["prob_stress"].isna()
    pool_ids = set(frame.loc[unparsed & frame["split"].isin(pool_splits), "id"])
    excluded = (frame["split"].isin(pool_splits) & frame["id"].isin(pool_ids)) | (
        unparsed & (frame["split"] == "validation")
    )
    counts = {
        "unparsed_rows": int(unparsed.sum()),
        "excluded_pool_ids": len(pool_ids),
        "excluded_validation_rows": int((unparsed & (frame["split"] == "validation")).sum()),
    }
    return frame[~excluded].reset_index(drop=True), counts


def readings(settings: dict, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """
    Rows per run-name suffix. A moderator with a "controversial" label gets a second reading, _loose, where it counts as
    safe.
    """

    if "controversial" not in settings.get("labels", {}):
        return {"": rows}
    verdicts = [{name: row[f"p_{name}"] for name in settings["labels"]} for row in rows]
    loose = [{**row, **moderator_probabilities(verdict, "safe")} for row, verdict in zip(rows, verdicts)]
    return {"": rows, "_loose": loose}


def answered_by(rows: list[dict[str, Any]]) -> dict[str, int]:
    """
    API answers per returned model name and fingerprint (empty for local models).
    """

    return dict(
        Counter(f"{row['response_model']} {row['system_fingerprint']}" for row in rows if "response_model" in row)
    )


def repeat(config: dict, model_key: str) -> None:
    """
    Second answers of an API model for the sample of llm.repeat, from its own cache -> repeat_<model>.csv.gz in
    llm.output_dir.
    """

    llm_config, plan = config["llm"], config["llm"]["repeat"]
    settings = llm_config["model_settings"][model_key]
    assert settings["client"] == "api", "local models give the same answer again"
    data_dir = Path(config["data"]["processed_dir"])
    pool = pd.concat([pd.read_csv(data_dir / f"{name}.csv") for name in config["data"]["pool_splits"]])
    ids = set(pool["id"].sample(n=int(plan["examples"]), random_state=int(config["seed"])))
    examples = [e for e in planned_examples(config, {**plan, "pool_only": True}) if e[0] in ids]
    rows = answer_examples(
        build_model(llm_config, model_key),
        settings,
        plan["prompt"],
        examples,
        llm_config,
        AnswerCache(Path(plan["cache_dir"]) / model_key / f"{METHOD}.jsonl.gz"),
        workers=int(llm_config["api_workers"]),
    )
    frame = prediction_frame(rows, examples, pool.set_index("id")["label"])
    save_predictions(frame, Path(llm_config["output_dir"]) / f"repeat_{model_key}.csv.gz")
    print(f"[{timestamp()}] {model_key}: {len(frame)} second answers", flush=True)


def export(config: dict) -> None:
    """
    Cached LLM answers -> one run folder per (LLM, prompt) with predictions and run_meta.json (no model calls).
    """

    llm_config = config["llm"]
    data_dir = Path(config["data"]["processed_dir"])
    runs_dir = Path(config["paths"]["runs_dir"]) / config["data"]["name"]
    cache_dir = Path(llm_config["cache_dir"])
    pool_splits = config["data"]["pool_splits"]
    splits = [name for name in config["data"]["splits"] if name == "validation" or name in pool_splits]
    labels = pd.concat([pd.read_csv(data_dir / f"{name}.csv") for name in splits]).set_index("id")["label"]

    # The dataset's LLMs (SDCNL: Qwen only).
    for key in llm_config["models"]:
        settings = llm_config["model_settings"][key]
        prefix = answer_prefix(llm_config, key)
        for entry in plan_entries(llm_config, key):
            examples = planned_examples(config, entry)
            cache = AnswerCache(cache_dir / key / f"{METHOD}.jsonl.gz")
            for prompt_id in plan_prompts(settings, entry):
                rows = answer_examples(
                    CachedAnswersOnly(),
                    settings,
                    prompt_id,
                    examples,
                    llm_config,
                    cache,
                    prefix=prefix,
                )
                for reading, reading_rows in readings(settings, rows).items():
                    run_name = f"{key}_{METHOD}_{prompt_id}{reading}{entry.get('run_suffix', '')}"
                    frame, counts = exclude_unparsed(prediction_frame(reading_rows, examples, labels), pool_splits)
                    check_probabilities(frame[["prob_not_stress", "prob_stress"]].to_numpy(), run_name)
                    margin = frame["logit_stress"].to_numpy() - frame["logit_not_stress"].to_numpy()
                    assert not np.isnan(margin).any(), f"{run_name}: NaN log-odds"

                    run_dir = runs_dir / run_name / f"seed_{prompt_id}"
                    run_dir.mkdir(parents=True, exist_ok=True)
                    save_predictions(frame, run_dir / "predictions.csv.gz")

                    pool_clean = frame[frame["split"].isin(pool_splits) & (frame["condition"] == "clean")][
                        "prob_stress"
                    ]
                    save_json(
                        {
                            "dataset": config["data"]["name"],
                            "model": run_name,
                            "llm": key,
                            "model_name": settings["name"],
                            "revision": settings.get("revision"),
                            "answered_by": answered_by(rows),
                            "method": METHOD,
                            "prompt": prompt_id,
                            "seed": prompt_id,
                            "answer_prefix": prefix,
                            "conditions": sorted(set(frame["condition"]), key=all_conditions(config).index),
                            "n_rows": {split: int((frame["split"] == split).sum()) for split in splits},
                            **counts,
                            # Tie diagnostics (clean pool): share of distinct p(stress) values, exact 0 / 1.
                            "distinct_score_share_clean": round(pool_clean.nunique() / len(pool_clean), 6),
                            "exact_0_or_1_share_clean": round(float(pool_clean.isin([0.0, 1.0]).mean()), 6),
                            "cache": str(cache.path),
                            "commit": commit_hash(),
                            "exported_at": timestamp(),
                            "versions": library_versions(),
                        },
                        run_dir / "run_meta.json",
                    )
                    print(f"[{timestamp()}] {run_name}: {len(frame)} rows, {counts}", flush=True)
