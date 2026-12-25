from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from safe_on_clean_text.config import load_config
from safe_on_clean_text.degradations import load_llm_texts, select_condition_texts
from safe_on_clean_text.models.llm.cache import AnswerCache, cache_key, drop_rows_written_since
from safe_on_clean_text.models.llm.clients import APIModel, LocalModel, api_cost, build_model
from safe_on_clean_text.models.llm.confidence import S_TOK, generation_settings
from safe_on_clean_text.models.llm.prompts import build_messages, plan_prompts
from safe_on_clean_text.models.metal_guard import run_guarded
from safe_on_clean_text.provenance import timestamp

CHUNK = 500
# After a Metal error, cache rows written this many seconds before it are removed (they may hold wrong values).
METAL_ERROR_MARGIN_SECONDS = 120


def plan_entries(llm_config: dict, model_key: str) -> list[dict[str, Any]]:
    """
    Run-plan entries of one model.
    """

    return [entry for entry in llm_config["run_plan"] if model_key in entry.get("models", [model_key])]


def planned_examples(config: dict, entry: dict[str, Any]) -> list[tuple[Any, str, str, str]]:
    """
    Examples of one run-plan entry: clean validation (if the dataset has one and the entry is not pool_only), then the
    pool splits in each condition (texts from the saved condition files).
    """

    data_dir = Path(config["data"]["processed_dir"])
    conditions = config["conditions"] if entry["conditions"] == "all" else entry["conditions"]
    examples = []
    if "validation" in config["data"]["splits"] and not entry.get("pool_only"):
        validation = pd.read_csv(data_dir / "validation.csv")
        examples = [
            (int(i), "validation", "clean", str(t)) for i, t in zip(validation["id"], validation["text"], strict=True)
        ]
    condition_texts = load_llm_texts(config)
    for condition in conditions:
        for split_name in config["data"]["pool_splits"]:
            ids = pd.read_csv(data_dir / f"{split_name}.csv")["id"]
            texts = select_condition_texts(condition_texts, split_name, condition, ids)
            examples += [(int(i), split_name, condition, str(t)) for i, t in zip(ids, texts, strict=True)]
    return examples


def missing_variants(frame: pd.DataFrame, llm_config: dict) -> tuple[pd.Series, pd.Series]:
    """
    Answers of an API model where any variant of Yes or No, or every variant of one of them, was not in the top list.
    """

    missing_yes, missing_no = frame["n_missing_yes"], frame["n_missing_no"]
    whole_label = (missing_yes == len(llm_config["yes_tokens"])) | (missing_no == len(llm_config["no_tokens"]))
    return (missing_yes + missing_no) > 0, whole_label


def summarize_answers(rows: list[dict[str, Any]], prompt_id: str, llm_config: dict) -> pd.DataFrame:
    """
    Per (split, condition): n, answers without a score, mean mass, shares of rows with mass < 0.9 and < 0.5 and, for API
    models, the counts of `missing_variants`.
    """

    frame = pd.DataFrame(rows)
    frame["unparsed"] = frame["p_stress"].isna()
    frame["mass_below_0.9"] = frame["mass"] < 0.9
    frame["mass_below_0.5"] = frame["mass"] < 0.5
    aggregations = {
        "n": ("id", "size"),
        "unparsed": ("unparsed", "sum"),
        "mean_mass": ("mass", "mean"),
        "share_mass_below_0.9": ("mass_below_0.9", "mean"),
        "share_mass_below_0.5": ("mass_below_0.5", "mean"),
    }
    if "n_missing_yes" in frame:
        frame["any_variant_missing"], frame["label_missing"] = missing_variants(frame, llm_config)
        aggregations["any_variant_missing"] = ("any_variant_missing", "sum")
        aggregations["label_missing"] = ("label_missing", "sum")
    out = frame.groupby(["split", "condition"], sort=False).agg(**aggregations).reset_index()
    return out.assign(prompt=prompt_id)


def answer_run_plan(config: dict, model_key: str) -> None:
    llm_config = config["llm"]
    cache_dir = Path(llm_config["cache_dir"]) / model_key
    settings = llm_config["model_settings"][model_key]
    model = build_model(llm_config, model_key)
    workers = int(llm_config["api_workers"]) if settings["client"] == "api" else 1

    summaries = []
    for entry in plan_entries(llm_config, model_key):
        examples = planned_examples(config, entry)
        cache = AnswerCache(cache_dir / f"{S_TOK}.jsonl.gz")
        for prompt_id in plan_prompts(settings, entry):
            rows: list[dict[str, Any]] = []
            start = time.perf_counter()
            for offset in range(0, len(examples), CHUNK):
                calls_before = model.calls
                rows += answer_examples(
                    model,
                    settings,
                    prompt_id,
                    examples[offset : offset + CHUNK],
                    llm_config,
                    cache,
                    workers=workers,
                )
                print(
                    f"[{timestamp()}] {model_key} {S_TOK} {prompt_id}: {len(rows)}/{len(examples)} "
                    f"(+{model.calls - calls_before} calls, {time.perf_counter() - start:.0f} s)",
                    flush=True,
                )
            summaries.append(summarize_answers(rows, prompt_id, llm_config))

    summary = pd.concat(summaries, ignore_index=True)
    output = Path(llm_config["output_dir"]) / f"{model_key}_run_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False))
    print(f"[{timestamp()}] {model_key}: done, {model.calls} model calls this run; summary {output}", flush=True)
    if settings["client"] == "api":
        cost = api_cost(settings, model.prompt_tokens, model.completion_tokens)
        print(f"{model_key}: {model.prompt_tokens} prompt + {model.completion_tokens} completion tokens, ${cost:.2f}")


def run_model(config_path: str, model: str, worker: bool = False) -> None:
    """
    Answer the config's run plan with one LLM; cached answers make no call. Local models run as a child process under
    the Metal command-buffer guard.
    """

    config = load_config(config_path)
    check_models([model], config["llm"]["models"])
    if worker or not local_models(config, [model]):
        answer_run_plan(config, model)
    else:
        run_as_worker(config, [model], ["run", "--config", config_path, "--model", model])


def check_models(models: list[str], known: list[str]) -> None:
    unknown = [model for model in models if model not in known]
    if unknown:
        raise SystemExit(f"{unknown} not among this dataset's LLMs {known}")


def local_models(config: dict, models: list[str]) -> list[str]:
    return [model for model in models if config["llm"]["model_settings"][model]["client"] != "api"]


def run_as_worker(config: dict, models: list[str], llm_command: list[str]) -> None:
    """
    An `llm` command as a child process under the Metal command-buffer guard. After a Metal error the recent cache rows
    of its local models are removed.
    """

    n_errors = run_guarded([sys.executable, "-m", "safe_on_clean_text.cli", "llm", *llm_command, "--worker"])
    if n_errors:
        since = time.time() - METAL_ERROR_MARGIN_SECONDS
        cache_dir = Path(config["llm"]["cache_dir"])
        paths = [path for model in local_models(config, models) for path in sorted((cache_dir / model).glob("*.gz"))]
        removed = {str(path.relative_to(cache_dir)): drop_rows_written_since(path, since) for path in paths}
        raise RuntimeError(
            f"{models}: {n_errors} Metal command-buffer error(s); removed recent cache rows {removed}; stopped."
        )


def answer_examples(
    model: LocalModel | APIModel | None,
    settings: dict,
    prompt_id: str,
    examples: list[tuple[Any, str, str, str]],
    llm_config: dict,
    cache: AnswerCache,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """
    Answers for (id, split, condition, text) examples, in order, from the cache when present (no model call).
    Without a model every answer must be in the cache. Rows hold no text; "seconds" is the wall time of the original
    call, "written_at" its Unix time. workers > 1 answers in parallel threads (API models only).
    """

    key_settings = generation_settings(llm_config, settings, prompt_id)

    def answer(example: tuple[Any, str, str, str]) -> dict[str, Any]:
        example_id, split_name, condition, text = example
        messages = build_messages(llm_config, prompt_id, text)
        key = cache_key(settings["name"], S_TOK, messages, key_settings)
        row = cache.get(key)
        if row is None:
            if model is None:
                raise RuntimeError(f"no cached answer for {example_id}, {condition}, {prompt_id}: run `llm run` first")
            start = time.perf_counter()
            result = model.s_tok(messages, key_settings.get("unsure", []))
            row = {
                "key": key,
                "id": example_id,
                "split": split_name,
                "condition": condition,
                "prompt": prompt_id,
                "answer_prefix": key_settings["answer_prefix"],
                **result,
                "seconds": round(time.perf_counter() - start, 4),
                "written_at": round(time.time(), 3),
            }
            cache.put(row)
        # Identical prompts (a cut that left the text unchanged) share one cached answer, so the identity fields come
        # from this example. In parallel threads they can be asked twice; the last row in the file counts.
        return {**row, "id": example_id, "split": split_name, "condition": condition}

    if workers == 1:
        return [answer(example) for example in examples]
    assert isinstance(model, APIModel), "Parallel answering is for API models only."
    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            return list(executor.map(answer, examples))
        except BaseException:
            executor.shutdown(cancel_futures=True)  # no further calls after an error
            raise
