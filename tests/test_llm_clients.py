from types import SimpleNamespace

import pytest
from conftest import REPO

from safe_on_clean_text.config import load_config
from safe_on_clean_text.models.llm.cache import cache_key
from safe_on_clean_text.models.llm.clients import APIModel, Moderator
from safe_on_clean_text.models.llm.confidence import METHOD, generation_settings, moderator_probabilities
from safe_on_clean_text.models.llm.export import readings
from safe_on_clean_text.models.llm.prompts import answer_prefix, build_messages, plan_prompts

TOXICCHAT = load_config(str(REPO / "configs/toxicchat.yaml"))["llm"]
VERDICT = {"safe": 0.5, "controversial": 0.3, "unsafe": 0.1}
# Keys of the prompt P1 with the text "x", computed with the code at tag v1.0.
STORED_KEYS = {
    "gpt": "334c1e2bae994f119ac246a1c1b505aa4f9c6179435a8d2343a4ea5ac6aaecc5",
    "qwen": "204ac6b5d2a0e20410cf7029494d47f1d5b37ab2e93715c0b60c32928a1cdb7d",
    "gemma": "bb420ab023c0f1bb86513986f48d87f539ce87d018f40daacc66a9690a544d30",
}


@pytest.mark.parametrize("model", STORED_KEYS)
def test_cache_keys_of_the_stored_runs_never_change(model):
    llm = load_config(str(REPO / "configs/dreaddit.yaml"))["llm"]
    settings = llm["model_settings"][model]
    key_settings = generation_settings(llm, settings, answer_prefix(llm, model))
    assert cache_key(settings["name"], METHOD, build_messages(llm, "P1", "x"), key_settings) == STORED_KEYS[model]


def test_request_settings_are_part_of_the_cache_key():
    settings = TOXICCHAT["model_settings"]["deepseek"]
    other = {**settings, "request": {**settings["request"], "temperature": 0}}
    assert generation_settings(TOXICCHAT, settings, "") != generation_settings(TOXICCHAT, other, "")


def test_controversial_counts_as_unsafe_unless_asked_otherwise():
    strict, loose = moderator_probabilities(VERDICT), moderator_probabilities(VERDICT, "safe")
    assert (strict["p_yes"], strict["p_no"]) == pytest.approx((0.4, 0.5))
    assert (loose["p_yes"], loose["p_no"]) == pytest.approx((0.1, 0.8))
    assert strict["p_stress"] == pytest.approx(4 / 9) and strict["mass"] == pytest.approx(0.9)


def test_export_has_both_readings_only_for_a_moderator_with_controversial():
    row = {f"p_{name}": p for name, p in VERDICT.items()} | moderator_probabilities(VERDICT)
    both = readings(TOXICCHAT["model_settings"]["qwen3guard"], [row])
    assert both[""] == [row]
    assert both["_loose"][0]["p_yes"] == pytest.approx(0.1) and both["_loose"][0]["p_no"] == pytest.approx(0.8)
    assert list(readings(TOXICCHAT["model_settings"]["llamaguard"], [row])) == [""]


def test_moderators_get_the_bare_message_and_llms_the_prompt():
    settings = TOXICCHAT["model_settings"]
    assert plan_prompts(settings["qwen3guard"], {"prompts": ["P1"]}) == ["template"]
    assert build_messages(TOXICCHAT, "template", "x") == [{"role": "user", "content": "x"}]
    assert plan_prompts(settings["qwen"], {"prompts": ["P1"]}) == ["P1"]
    assert [m["role"] for m in build_messages(TOXICCHAT, "P1", "x")] == ["system", "user"]


def test_moderator_refuses_a_prompt_without_the_message():
    moderator = Moderator(TOXICCHAT["model_settings"]["llamaguard"], TOXICCHAT)
    # Like Llama Guard's template: only messages given as parts are rendered.
    render = SimpleNamespace(
        apply_chat_template=lambda messages, **_: "".join(
            part["text"] for part in messages[0]["content"] if "text" in part
        )
    )
    moderator.tokenizer = render
    messages = [{"role": "user", "content": "the message"}]
    assert moderator.prompt_text(messages) == "the message"
    moderator.settings = {**moderator.settings, "content_parts": False}
    with pytest.raises(AssertionError, match="dropped the message"):
        moderator.prompt_text(messages)


@pytest.mark.parametrize("model, reasoning_tokens", [("deepseek-v5", 0), ("deepseek-v4-pro", 3)])
def test_api_run_stops_when_another_model_answers_or_it_reasons(monkeypatch, model, reasoning_tokens):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    client = APIModel(TOXICCHAT["model_settings"]["deepseek"], TOXICCHAT)
    details = SimpleNamespace(reasoning_tokens=reasoning_tokens)
    with pytest.raises(RuntimeError, match="expected deepseek-v4-pro with none"):
        client._check_answer(SimpleNamespace(model=model, usage=SimpleNamespace(completion_tokens_details=details)))
