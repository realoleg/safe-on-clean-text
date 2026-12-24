from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from safe_on_clean_text.config import load_config
from safe_on_clean_text.data.splits import load_split
from safe_on_clean_text.degradations import load_llm_texts, select_condition_texts
from safe_on_clean_text.models.llm.cache import AnswerCache
from safe_on_clean_text.models.llm.clients import api_cost, build_model
from safe_on_clean_text.models.llm.confidence import METHOD
from safe_on_clean_text.models.llm.prompts import answer_prefix, plan_prompts
from safe_on_clean_text.models.llm.run import (
    answer_examples,
    check_models,
    local_models,
    plan_entries,
    planned_examples,
    run_as_worker,
)


def check_examples(config: dict) -> tuple[list[tuple[Any, str, str, str]], dict[int, int]]:
    """
    The sample of llm.check in its conditions (clean texts from the split, others from the conditions file), and the
    label of every id.
    """

    check = config["llm"]["check"]
    data_dir = Path(config["data"]["processed_dir"])
    frame = load_split(data_dir / f"{check['split']}.csv")
    sample = frame.sample(n=int(check["examples"]), random_state=int(config["seed"])).sort_values("id")
    examples = []
    for condition in check["conditions"]:
        texts = sample["text"]
        if condition != "clean":
            texts = select_condition_texts(load_llm_texts(config), check["split"], condition, sample["id"])
        examples += [(int(i), check["split"], condition, str(text)) for i, text in zip(sample["id"], texts)]
    return examples, dict(zip(sample["id"].astype(int), sample["label"].astype(int)))


def summary_rows(name: str, rows: list[dict[str, Any]], labels: dict[int, int]) -> list[tuple[str, str, Any]]:
    """
    Mean mass, accuracy at p(stress) > 0.5 on clean texts, answers in the expected form, seconds and tokens per example.
    """

    frame = pd.DataFrame(rows)
    clean = frame[frame["condition"] == "clean"]
    scope = f"{name}/{METHOD}/prefix={rows[0]['answer_prefix']!r}"
    out = [
        (scope, "n", len(frame)),
        (scope, "accuracy_at_0.5", round(float(((clean["p_stress"] > 0.5) == clean["id"].map(labels)).mean()), 4)),
        (scope, "seconds_per_example", round(float(frame["seconds"].mean()), 4)),
        (scope, "mean_mass", round(float(frame["mass"].mean()), 4)),
        (scope, "min_mass", round(float(frame["mass"].min()), 4)),
    ]
    if "p_unsure" in frame:
        covered = frame["mass"] + frame["p_unsure"]
        out += [
            (scope, "mean_p_unsure", round(float(frame["p_unsure"].mean()), 4)),
            (scope, "mean_mass_with_unsure", round(float(covered.mean()), 4)),
            (scope, "min_mass_with_unsure", round(float(covered.min()), 4)),
        ]
    if "in_form" in frame:
        out.append((scope, "examples_in_form", int(frame["in_form"].sum())))
    if "n_top_tokens" in frame:
        out.append((scope, "max_top_tokens", int(frame["n_top_tokens"].max())))
    if "n_missing_yes" in frame:
        out.append(
            (scope, "examples_any_variant_missing", int(((frame["n_missing_yes"] + frame["n_missing_no"]) > 0).sum()))
        )
        out.append(
            (scope, "examples_label_missing", int(((frame["n_missing_yes"] == 4) | (frame["n_missing_no"] == 4)).sum()))
        )
    if "n_prompt_tokens" in frame:
        out.append((scope, "mean_prompt_tokens", round(float(frame["n_prompt_tokens"].mean()), 1)))
    if "n_completion_tokens" in frame:
        out.append((scope, "mean_completion_tokens", round(float(frame["n_completion_tokens"].mean()), 2)))
    return out


def answers_text(
    examples: list[tuple[Any, str, str, str]], labels: dict[int, int], answers: dict[str, list[dict[str, Any]]]
) -> str:
    """
    Every example with the answers of all models, for reading.
    """

    order = sorted(range(len(examples)), key=lambda k: examples[k][0])
    lines = ["# Check texts with the answers of all models", "", "p = P(risk label); answer = most likely token."]
    for k in order:
        example_id, _, condition, text = examples[k]
        lines += [
            "",
            f"## {example_id}, {condition}, label {labels[example_id]}",
            "",
            f"> {text}".replace("\n", "\n> "),
            "",
        ]
        lines += ["| Model | p | answer |", "| --- | --- | --- |"]
        lines += [
            f"| {name} | {rows[k]['p_stress']:.4f} | {rows[k].get('answer_token')!r} |"
            for name, rows in answers.items()
        ]
    return "\n".join(lines) + "\n"


def check_model_names(config: dict) -> list[str]:
    """
    Models of the check: llm.check.models, else the dataset's LLMs.
    """

    return config["llm"]["check"].get("models", config["llm"]["models"])


def run_preflight(config_path: str, models: list[str] | None = None, worker: bool = False) -> None:
    """
    Preflight of the given LLMs (default: all of the config); with local models as a child process under the Metal
    command-buffer guard.
    """

    config = load_config(config_path)
    models = models or check_model_names(config)
    check_models(models, check_model_names(config))
    if worker or not local_models(config, models):
        preflight(config, models)
    else:
        run_as_worker(config, models, ["preflight", "--config", config_path, "--models", *models])


def preflight(config: dict, models: list[str]) -> None:
    """
    Check of each LLM on the sample of llm.check, with the run-time and cost estimate of the run plan -> preflight.csv in
    llm.output_dir; the texts with all answers -> check_answers.md in data.processed_dir.
    """

    llm_config = config["llm"]
    data_dir = Path(config["data"]["processed_dir"])
    cache_dir = Path(llm_config["cache_dir"])
    output_dir = Path(llm_config["output_dir"])
    threshold = float(llm_config["mass_threshold"])

    examples, labels = check_examples(config)
    report: list[tuple[str, str, str, Any]] = []
    answers: dict[str, list[dict[str, Any]]] = {}
    for name in models:
        settings = llm_config["model_settings"][name]
        model = build_model(llm_config, name)
        cache = AnswerCache(cache_dir / name / f"{METHOD}.jsonl.gz")
        volume = sum(
            len(plan_prompts(settings, entry)) * len(planned_examples(config, entry))
            for entry in plan_entries(llm_config, name)
        )
        report.append(("volume", name, f"{METHOD}_examples", volume))
        model_rows = []
        for prompt_id in plan_prompts(settings, llm_config["check"]):
            prefixes = [answer_prefix(llm_config, name)]
            if settings["client"] == "local":
                prefixes.append(llm_config["answer_prefix"])  # tried only if the first one is not enough
            for prefix in prefixes:
                rows = answer_examples(model, settings, prompt_id, examples, llm_config, cache, prefix=prefix)
                report += [
                    ("check", scope, key, value)
                    for scope, key, value in summary_rows(f"{name}/{prompt_id}", rows, labels)
                ]
                mass = float(np.mean([row["mass"] + row.get("p_unsure", 0.0) for row in rows]))
                if mass >= threshold:
                    break
            report.append(("decision", f"{name}/{prompt_id}", "s_tok_answer_prefix", rows[0]["answer_prefix"]))
            report.append(("decision", f"{name}/{prompt_id}", "s_tok_mass_ok", mass >= threshold))
            answers[f"{name} {prompt_id}"] = rows
            model_rows += rows

        seconds = float(np.mean([row["seconds"] for row in model_rows]))
        report.append(
            ("estimate", f"{name}/{METHOD}", "full_volume_hours_sequential", round(volume * seconds / 3600, 2))
        )
        if settings["client"] == "api":
            tokens_in = sum(row["n_prompt_tokens"] for row in model_rows)
            tokens_out = sum(row["n_completion_tokens"] for row in model_rows)
            cost = api_cost(settings, tokens_in, tokens_out)
            report.append(("cost", f"{name}/{METHOD}", "check_usd", round(cost, 5)))
            report.append(("cost", f"{name}/{METHOD}", "full_volume_usd", round(cost / len(model_rows) * volume, 2)))
        report.append(("calls", name, "model_calls_this_run", model.calls))

    table = pd.DataFrame(report, columns=["section", "scope", "key", "value"])
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "preflight.csv", index=False)
    (data_dir / "check_answers.md").write_text(answers_text(examples, labels, answers), encoding="utf-8")
    print(table.to_string(index=False))
