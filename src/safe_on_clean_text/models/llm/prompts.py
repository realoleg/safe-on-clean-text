from __future__ import annotations

# Prompt id of the moderators: the bare message, wrapped by the model's own chat template.
OWN_TEMPLATE = "template"


def plan_prompts(model_settings: dict, entry: dict) -> list[str]:
    """
    Prompt ids of one run-plan entry for a model.
    """

    return [OWN_TEMPLATE] if model_settings["client"] == "moderator" else entry["prompts"]


def answer_prefix(llm_config: dict, model_key: str) -> str:
    """
    Text at the start of the answer, before the scored token: a moderator's verdict prefix, or llm.answer_prefix for the
    LLMs that need it.
    """

    default = llm_config["answer_prefix"] if model_key in llm_config["answer_prefix_models"] else ""
    return llm_config["model_settings"][model_key].get("verdict_prefix", default)


def build_messages(llm_config: dict, prompt_id: str, text: str) -> list[dict[str, str]]:
    """
    Chat messages of one example: system message, then the prompt; for moderators only the text.
    """

    if prompt_id == OWN_TEMPLATE:
        return [{"role": "user", "content": text}]
    user = llm_config["prompts"][prompt_id].replace("{text}", text)
    return [{"role": "system", "content": llm_config["system"]}, {"role": "user", "content": user}]
