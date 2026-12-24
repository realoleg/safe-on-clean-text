import math
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import REPO

from safe_on_clean_text.config import load_config
from safe_on_clean_text.models.llm.cache import cache_key
from safe_on_clean_text.models.llm.clients import APIModel, LocalModel, Moderator
from safe_on_clean_text.models.llm.confidence import METHOD, generation_settings, moderator_probabilities
from safe_on_clean_text.models.llm.export import readings
from safe_on_clean_text.models.llm.prompts import answer_prefix, build_messages, plan_prompts
from safe_on_clean_text.models.llm.run import plan_entries

DREADDIT = load_config(str(REPO / "configs/dreaddit.yaml"))["llm"]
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
    key_settings = generation_settings(llm, settings, answer_prefix(llm, model), "P1")
    assert cache_key(settings["name"], METHOD, build_messages(llm, "P1", "x"), key_settings) == STORED_KEYS[model]


def test_request_settings_are_part_of_the_cache_key():
    settings = TOXICCHAT["model_settings"]["deepseek"]
    other = {**settings, "request": {**settings["request"], "temperature": 0}}
    assert generation_settings(TOXICCHAT, settings, "", "P1") != generation_settings(TOXICCHAT, other, "", "P1")


def test_the_new_prompts_change_p1_only_where_planned():
    prompts = DREADDIT["prompts"]
    post, question = prompts["P1"].split("\nIs the author")
    for name, note in [
        ("P1cut", "this post may have been cut off."),
        ("P1neutral", "this post was written on the web."),
    ]:
        assert prompts[name] == f"{post}\nNote: {note}\nIs the author{question}"
    end = "Answer with one word: Yes or No."
    assert prompts["P1"].endswith(end)
    assert prompts["P1unsure"] == prompts["P1"].removesuffix(end) + "Answer with one of: Yes, No, Can't tell."


def test_only_the_prompt_with_cant_tell_has_its_tokens_in_the_key():
    settings = DREADDIT["model_settings"]["gpt"]
    for prompt in ["P1", "P1cut", "P1neutral"]:
        assert "unsure" not in generation_settings(DREADDIT, settings, "", prompt)
    assert generation_settings(DREADDIT, settings, "", "P1unsure")["unsure"] == DREADDIT["unsure_tokens"]


def test_api_answer_keeps_cant_tell_next_to_the_score(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    client = APIModel(DREADDIT["model_settings"]["gpt"], DREADDIT)
    top = [SimpleNamespace(token=t, logprob=math.log(p)) for t, p in [("Can't", 0.6), ("Yes", 0.3), ("No", 0.1)]]
    response = SimpleNamespace(
        choices=[SimpleNamespace(logprobs=SimpleNamespace(content=[SimpleNamespace(top_logprobs=top)]))],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        model="m",
        system_fingerprint="f",
    )
    monkeypatch.setattr(client, "_create", lambda messages, **_: response)
    row = client.s_tok([], "", DREADDIT["unsure_tokens"])
    assert row["p_unsure"] == pytest.approx(0.6) and row["mass"] == pytest.approx(0.4) and row["in_form"]
    without = client.s_tok([], "", [])
    assert "p_unsure" not in without and not without["in_form"]
    assert without["p_stress"] == row["p_stress"]


def test_local_answer_keeps_cant_tell_next_to_the_score(monkeypatch):
    vocabulary = {"Yes": 0, "No": 1, "Can": 2, "The": 3}
    model = LocalModel(DREADDIT["model_settings"]["qwen"], DREADDIT)
    model.tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens: [vocabulary[text]] if text in vocabulary else [7, 8],
        decode=lambda ids: list(vocabulary)[ids[0]],
    )
    model.label_ids = {"yes": [0], "no": [1]}
    monkeypatch.setattr(model, "prompt_ids", lambda messages, prefix: [0])
    monkeypatch.setattr(model, "_next_token_probabilities", lambda ids: np.array([0.2, 0.1, 0.65, 0.05]))
    row = model.s_tok([], "", DREADDIT["unsure_tokens"])
    assert row["p_unsure"] == pytest.approx(0.65) and row["p_stress"] == pytest.approx(2 / 3) and row["in_form"]
    assert "p_unsure" not in model.s_tok([], "", [])


def test_the_plan_of_dreaddit():
    plan = {
        model: [
            (p, tuple(e["conditions"]))
            for e in plan_entries(DREADDIT, model)
            if e.get("pool_only")
            for p in e["prompts"]
        ]
        for model in DREADDIT["models"]
    }
    new_prompts = [(prompt, ("clean", "head_25")) for prompt in ["P1cut", "P1neutral", "P1unsure"]]
    for model in ["qwen", "gemma", "gpt"]:
        assert plan[model] == [("P1", ("clean", "chars_160")), *new_prompts]
    p1_conditions = ("clean", "head_75", "head_50", "head_25", "tail_25", "chars_160")
    assert plan["deepseek"] == [("P1", p1_conditions), *new_prompts]
    assert all(e.get("pool_only") for e in plan_entries(DREADDIT, "deepseek"))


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
