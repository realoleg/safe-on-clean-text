from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from safe_on_clean_text.models.llm.cache import AnswerCache
from safe_on_clean_text.models.llm.clients import build_model
from safe_on_clean_text.models.llm.confidence import S_TOK, moderator_probabilities
from safe_on_clean_text.models.llm.prompts import plan_prompts
from safe_on_clean_text.models.llm.run import answer_examples, plan_entries, planned_examples
from safe_on_clean_text.models.predictions import check_probabilities, save_predictions
from safe_on_clean_text.provenance import commit_hash, library_versions, save_json, timestamp
from safe_on_clean_text.text import word_count


def prediction_frame(
    rows: list[dict[str, Any]], examples: list[tuple[Any, str, str, str]], labels: pd.Series
) -> pd.DataFrame:
    """
    Rows in the shared schema (no text): id, split, condition, label, n_words, prob_not_stress, prob_stress and
    log-probability columns logit_not_stress = log P(no), logit_stress = log P(yes) (their difference is the log-odds;
    the LAC scores use it). An exact 0 gives -inf. Probabilities are recomputed from P(yes) and P(no), so both tails
    keep full precision. Prompts that offer "Can't tell" have its probability in prob_unsure, on the scale of
    exp(logit_*).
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


def readings(settings: dict, rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """
    Rows per run-name suffix. A moderator with a "controversial" label gets a second reading, _loose, where it counts as
    safe.
    """

    if "controversial" not in settings.get("labels", {}):
        return {"": rows}
    verdicts = [{name: row[f"p_{name}"] for name in settings["labels"]} for row in rows]
    loose = [{**row, **moderator_probabilities(verdict, "safe")} for row, verdict in zip(rows, verdicts, strict=True)]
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
    examples = [e for e in planned_examples(config, plan) if e[0] in ids]
    rows = answer_examples(
        build_model(llm_config, model_key),
        settings,
        plan["prompt"],
        examples,
        llm_config,
        AnswerCache(Path(plan["cache_dir"]) / model_key / f"{S_TOK}.jsonl.gz"),
        workers=int(llm_config["api_workers"]),
    )
    frame = prediction_frame(rows, examples, pool.set_index("id")["label"])
    save_predictions(frame, Path(llm_config["output_dir"]) / f"repeat_{model_key}.csv.gz")
    print(f"[{timestamp()}] {model_key}: {len(frame)} second answers", flush=True)


def export(config: dict) -> None:
    """
    Cached LLM answers -> one run folder per (LLM, prompt) with predictions and run_meta.json (no model calls). An
    answer without a score stops the export.
    """

    llm_config = config["llm"]
    data_dir = Path(config["data"]["processed_dir"])
    runs_dir = Path(config["paths"]["runs_dir"]) / config["data"]["name"]
    splits = [name for name in config["data"]["splits"] if name in ("validation", *config["data"]["pool_splits"])]
    labels = pd.concat([pd.read_csv(data_dir / f"{name}.csv") for name in splits]).set_index("id")["label"]

    for key in llm_config["models"]:
        settings = llm_config["model_settings"][key]
        cache = AnswerCache(Path(llm_config["cache_dir"]) / key / f"{S_TOK}.jsonl.gz")
        for entry in plan_entries(llm_config, key):
            examples = planned_examples(config, entry)
            for prompt_id in plan_prompts(settings, entry):
                rows = answer_examples(None, settings, prompt_id, examples, llm_config, cache)
                for reading, reading_rows in readings(settings, rows).items():
                    run_name = f"{key}_{S_TOK}_{prompt_id}{reading}{entry.get('run_suffix', '')}"
                    frame = prediction_frame(reading_rows, examples, labels)
                    check_probabilities(frame[["prob_not_stress", "prob_stress"]].to_numpy(), run_name)

                    run_dir = runs_dir / run_name / f"seed_{prompt_id}"
                    run_dir.mkdir(parents=True, exist_ok=True)
                    save_predictions(frame, run_dir / "predictions.csv.gz")
                    save_json(
                        {
                            "dataset": config["data"]["name"],
                            "model": run_name,
                            "llm": key,
                            "model_name": settings["name"],
                            "revision": settings.get("revision"),
                            "answered_by": answered_by(rows),
                            "method": S_TOK,
                            "prompt": prompt_id,
                            "answer_prefix": rows[0]["answer_prefix"],
                            "conditions": frame["condition"].unique().tolist(),
                            "n_rows": {split: int((frame["split"] == split).sum()) for split in splits},
                            "cache": str(cache.path),
                            "commit": commit_hash(),
                            "exported_at": timestamp(),
                            "versions": library_versions(),
                        },
                        run_dir / "run_meta.json",
                    )
                    print(f"[{timestamp()}] {run_name}: {len(frame)} rows", flush=True)
