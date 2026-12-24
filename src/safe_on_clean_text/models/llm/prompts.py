from __future__ import annotations


def build_messages(llm_config: dict, prompt_id: str, text: str) -> list[dict[str, str]]:
    """
    Chat messages of one example: system message, then the prompt.
    """

    user = llm_config["prompts"][prompt_id].replace("{text}", text)
    return [{"role": "system", "content": llm_config["system"]}, {"role": "user", "content": user}]
