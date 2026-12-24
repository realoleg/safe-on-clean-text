from __future__ import annotations

import math
from typing import Any

# Confidence method: first-token probabilities of Yes and No. Part of the cache key and of file and run names.
METHOD = "s_tok"


def label_probabilities(p_yes: float, p_no: float) -> dict[str, float]:
    mass = p_yes + p_no
    return {"p_yes": p_yes, "p_no": p_no, "mass": mass, "p_stress": p_yes / mass if mass > 0 else math.nan}


def moderator_probabilities(verdict: dict[str, float], controversial: str = "unsafe") -> dict[str, float]:
    """
    Unsafe against safe from a moderator's verdict probabilities; "controversial", if there is one, counts as the given
    label.
    """

    p = {"safe": verdict["safe"], "unsafe": verdict["unsafe"]}
    p[controversial] += verdict.get("controversial", 0.0)
    return label_probabilities(p["unsafe"], p["safe"])


def generation_settings(llm_config: dict, model_settings: dict, answer_prefix: str, prompt_id: str) -> dict[str, Any]:
    """
    Generation settings that enter the cache key.
    """

    if "labels" in model_settings:
        return {"answer_prefix": answer_prefix, "labels": model_settings["labels"]}
    settings = {
        "answer_prefix": answer_prefix,
        "yes": llm_config["yes_tokens"],
        "no": llm_config["no_tokens"],
        "top_logprobs": model_settings.get("top_logprobs", llm_config["top_logprobs"]),
    }
    # Absent for models without their own request settings, whose stored keys do not have it.
    if "request" in model_settings:
        settings["request"] = model_settings["request"]
    # Absent for prompts without "Can't tell", for the same reason.
    if prompt_id in llm_config["unsure_prompts"]:
        settings["unsure"] = llm_config["unsure_tokens"]
    return settings
