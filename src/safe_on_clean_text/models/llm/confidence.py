from __future__ import annotations

import math
from typing import Any

# Confidence method: first-token probabilities of Yes and No. Part of the cache key and of file and run names.
METHOD = "s_tok"


def label_probabilities(p_yes: float, p_no: float) -> dict[str, float]:
    mass = p_yes + p_no
    return {"p_yes": p_yes, "p_no": p_no, "mass": mass, "p_stress": p_yes / mass if mass > 0 else math.nan}


def generation_settings(llm_config: dict, answer_prefix: str) -> dict[str, Any]:
    """
    Generation settings that enter the cache key.
    """

    return {
        "answer_prefix": answer_prefix,
        "yes": llm_config["yes_tokens"],
        "no": llm_config["no_tokens"],
        "top_logprobs": llm_config["top_logprobs"],
    }
