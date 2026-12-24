from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from safe_on_clean_text.config import load_config
from safe_on_clean_text.models.llm.cache import AnswerCache
from safe_on_clean_text.models.llm.clients import api_cost, build_model
from safe_on_clean_text.models.llm.confidence import METHOD
from safe_on_clean_text.models.llm.run import answer_examples, check_models, local_models, run_as_worker

CHECK_PROMPT = "P1"


def summary_rows(name: str, rows: list[dict[str, Any]], labels: np.ndarray) -> list[tuple[str, str, Any]]:
    """
    Mean mass, accuracy at p(stress) > 0.5, seconds and tokens per example.
    """

    frame = pd.DataFrame(rows)
    scope = f"{name}/{METHOD}/prefix={rows[0]['answer_prefix']!r}"
    p_stress = frame["p_stress"].to_numpy(dtype=float)
    out = [
        (scope, "n", len(frame)),
        (scope, "accuracy_at_0.5", round(float(np.mean((p_stress > 0.5) == labels)), 4)),
        (scope, "seconds_per_example", round(float(frame["seconds"].mean()), 4)),
        (scope, "mean_mass", round(float(frame["mass"].mean()), 4)),
        (scope, "min_mass", round(float(frame["mass"].min()), 4)),
    ]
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


def run_preflight(config_path: str, models: list[str] | None = None, worker: bool = False) -> None:
    """
    Preflight of the given LLMs (default: all of the config); with local models as a child process under the Metal
    command-buffer guard.
    """

    config = load_config(config_path)
    models = models or config["llm"]["models"]
    check_models(config, models)
    if worker or not local_models(config, models):
        preflight(config, models)
    else:
        run_as_worker(config, models, ["preflight", "--config", config_path, "--models", *models])


def preflight(config: dict, models: list[str]) -> None:
    """
    Answer-mass check of each LLM on a validation sample, with the run-time and cost estimate of the run plan -> preflight.csv.
    """

    llm_config = config["llm"]
    data_dir = Path(config["data"]["processed_dir"])
    cache_dir = Path(llm_config["cache_dir"])
    output_dir = Path(llm_config["output_dir"])
    threshold = float(llm_config["mass_threshold"])

    validation = pd.read_csv(data_dir / "validation.csv")
    sample = validation.sample(n=int(llm_config["check"]["examples"]), random_state=int(config["seed"])).sort_values(
        "id"
    )
    examples = [(int(i), "validation", "clean", str(t)) for i, t in zip(sample["id"], sample["text"])]
    labels = sample["label"].to_numpy()

    # Run volume (config): clean validation + calibration and test in the listed conditions, per prompt.
    n_pool = sum(len(pd.read_csv(data_dir / f"{name}.csv")) for name in ["calibration", "test"])
    volume = 0
    for entry in llm_config["run_plan"]:
        n_conditions = len(config["conditions"] if entry["conditions"] == "all" else entry["conditions"])
        volume += len(entry["prompts"]) * (len(validation) + n_conditions * n_pool)

    report: list[tuple[str, str, str, Any]] = [("volume", "plan", f"{METHOD}_examples", volume)]
    for name in models:
        settings = llm_config["model_settings"][name]
        model = build_model(llm_config, name)
        cache = AnswerCache(cache_dir / name / f"{METHOD}.jsonl.gz")
        rows = answer_examples(model, settings["name"], CHECK_PROMPT, examples, llm_config, cache)
        report += [("check", scope, key, value) for scope, key, value in summary_rows(name, rows, labels)]

        mass = float(np.mean([row["mass"] for row in rows]))
        if settings["client"] == "local":
            if mass < threshold:
                rows = answer_examples(
                    model,
                    settings["name"],
                    CHECK_PROMPT,
                    examples,
                    llm_config,
                    cache,
                    answer_prefix=llm_config["answer_prefix"],
                )
                report += [("check", s, k, v) for s, k, v in summary_rows(name, rows, labels)]
                mass = float(np.mean([row["mass"] for row in rows]))
            report.append(("decision", name, "s_tok_answer_prefix", rows[0]["answer_prefix"]))
        report.append(("decision", name, "s_tok_mass_ok", mass >= threshold))

        seconds = float(np.mean([row["seconds"] for row in rows]))
        report.append(
            ("estimate", f"{name}/{METHOD}", "full_volume_hours_sequential", round(volume * seconds / 3600, 2))
        )
        if settings["client"] == "api":
            tokens_in = sum(row["n_prompt_tokens"] for row in rows)
            tokens_out = sum(row["n_completion_tokens"] for row in rows)
            cost = api_cost(settings, tokens_in, tokens_out)
            report.append(("cost", f"{name}/{METHOD}", "check_usd", round(cost, 5)))
            report.append(("cost", f"{name}/{METHOD}", "full_volume_usd", round(cost / len(rows) * volume, 2)))

        report.append(("calls", name, "model_calls_this_run", model.calls))

    table = pd.DataFrame(report, columns=["section", "scope", "key", "value"])
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "preflight.csv", index=False)
    print(table.to_string(index=False))
