from __future__ import annotations

import math
import os
import threading
import time
from typing import Any

import numpy as np

from safe_on_clean_text.models.llm.confidence import label_probabilities, moderator_probabilities


class LocalModel:
    """
    A 4-bit MLX model, loaded on first use. S-tok reads the next-token distribution after the chat template
    (thinking disabled; optional answer prefix in the assistant turn).
    """

    def __init__(self, settings: dict, llm_config: dict) -> None:
        self.settings = settings
        self.llm_config = llm_config
        self.model = None
        self.tokenizer = None
        self.calls = 0

    def _load(self) -> None:
        if self.model is not None:
            return
        from mlx_lm import load

        self.model, self.tokenizer = load(self.settings["name"], revision=self.settings["revision"])
        self.label_ids = self._load_label_ids()

    def _load_label_ids(self) -> dict[str, Any]:
        return {name: self._single_token_ids(self.llm_config[f"{name}_tokens"]) for name in ["yes", "no"]}

    def _single_token_ids(self, variants: list[str]) -> list[int]:
        ids = [self.tokenizer.encode(v, add_special_tokens=False) for v in variants]
        return sorted({tokens[0] for tokens in ids if len(tokens) == 1})

    def prompt_text(self, messages: list[dict[str, Any]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )

    def prompt_ids(self, messages: list[dict[str, str]], answer_prefix: str) -> list[int]:
        self._load()
        return self.tokenizer.encode(self.prompt_text(messages) + answer_prefix, add_special_tokens=False)

    def _next_token_probabilities(self, ids: list[int]) -> np.ndarray:
        import mlx.core as mx

        # Softmax in float64 so that probabilities near 0 / 1 keep their tails (float32 rounds p to exactly 1).
        logits = np.array(self.model(mx.array(ids)[None])[0, -1].astype(mx.float32)).astype(np.float64)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        self.calls += 1
        return probs

    def _top_token(self, probs: np.ndarray, label_ids: list[int]) -> dict[str, Any]:
        top = int(probs.argmax())
        return {"top_token_id": top, "answer_token": self.tokenizer.decode([top]), "in_form": top in label_ids}

    def s_tok(self, messages: list[dict[str, str]], answer_prefix: str, unsure: list[str]) -> dict[str, Any]:
        """
        unsure: variants of "Can't tell" if the prompt offers it; their probability is stored as p_unsure.
        """

        ids = self.prompt_ids(messages, answer_prefix)
        probs = self._next_token_probabilities(ids)
        unsure_ids = self._single_token_ids(unsure)
        return {
            **label_probabilities(float(probs[self.label_ids["yes"]].sum()), float(probs[self.label_ids["no"]].sum())),
            **({"p_unsure": float(probs[unsure_ids].sum())} if unsure else {}),
            **self._top_token(probs, self.label_ids["yes"] + self.label_ids["no"] + unsure_ids),
            "n_prompt_tokens": len(ids),
        }


class Moderator(LocalModel):
    """
    A safety moderator with official weights and its own chat template. S-tok reads the verdict token after the fixed
    start of its answer (verdict_prefix); a label of several tokens is read at its first token.
    """

    def _load_label_ids(self) -> dict[str, int]:
        labels = self.settings["labels"]
        ids = {name: self.tokenizer.encode(text, add_special_tokens=False)[0] for name, text in labels.items()}
        assert len(set(ids.values())) == len(ids), "verdict labels share a first token"
        return ids

    def prompt_text(self, messages: list[dict[str, Any]]) -> str:
        text = messages[0]["content"]
        if self.settings["content_parts"]:
            messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        prompt = super().prompt_text(messages)
        assert text.strip() in prompt, "the chat template dropped the message"
        return prompt

    def s_tok(self, messages: list[dict[str, str]], answer_prefix: str, unsure: list[str]) -> dict[str, Any]:
        ids = self.prompt_ids(messages, answer_prefix)
        probs = self._next_token_probabilities(ids)
        verdict = {name: float(probs[token]) for name, token in self.label_ids.items()}
        return {
            **moderator_probabilities(verdict),
            **{f"p_{name}": p for name, p in verdict.items()},
            **self._top_token(probs, list(self.label_ids.values())),
            "n_prompt_tokens": len(ids),
        }


class RateLimiter:
    """
    Smooth client-side limit (thread-safe): request starts are spaced by max(60 / RPM, 60 * tokens / TPM) seconds,
    with RPM = min(request cap, fraction x account RPM) and TPM = fraction x account TPM. The account limits come from
    the x-ratelimit-limit-* headers of every response; until the first one only the request cap applies.
    """

    def __init__(self, max_requests_per_minute: float, fraction: float) -> None:
        self.max_requests_per_minute = max_requests_per_minute
        self.fraction = fraction
        self.requests_per_minute = max_requests_per_minute
        self.tokens_per_minute = math.inf
        self.account_limits: dict[str, int] = {}
        self._next_start = 0.0
        self._lock = threading.Lock()

    def wait(self, tokens: int) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_start)
            self._next_start = start + max(60 / self.requests_per_minute, 60 * tokens / self.tokens_per_minute)
        time.sleep(max(0.0, start - now))

    def update(self, headers: Any) -> None:
        limits = {
            name: int(headers[f"x-ratelimit-limit-{name}"])
            for name in ["requests", "tokens"]
            if headers.get(f"x-ratelimit-limit-{name}")
        }
        with self._lock:
            if limits == self.account_limits:
                return
            self.account_limits = limits
            if "requests" in limits:
                self.requests_per_minute = min(self.max_requests_per_minute, self.fraction * limits["requests"])
            if "tokens" in limits:
                self.tokens_per_minute = self.fraction * limits["tokens"]
        print(
            f"Account rate limits {limits} -> client limits {self.requests_per_minute:.0f} RPM, "
            f"{self.tokens_per_minute:.0f} TPM",
            flush=True,
        )


class APIModel:
    """
    OpenAI-compatible Chat Completions. S-tok reads the first-token top_logprobs. Retries with exponential
    backoff are done by the client; calls and token usage are counted (thread-safe).
    """

    def __init__(self, settings: dict, llm_config: dict) -> None:
        from openai import OpenAI

        self.settings = settings
        self.llm_config = llm_config
        self.client = OpenAI(
            api_key=os.environ[settings["api_key_env"]],
            base_url=settings.get("base_url"),
            max_retries=int(llm_config["api_max_retries"]),
        )
        self.limiter = RateLimiter(
            float(llm_config["api_max_requests_per_minute"]), float(llm_config["api_rate_limit_fraction"])
        )
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def _create(self, messages: list[dict[str, str]], **kwargs) -> Any:
        # Tokens counted against TPM: prompt (about 4 characters per token, plus chat overhead) and a short answer.
        estimate = sum(len(m["content"]) for m in messages) // 4 + 25
        self.limiter.wait(estimate)
        raw = self.client.chat.completions.with_raw_response.create(
            model=self.settings["name"], messages=messages, **kwargs
        )
        self.limiter.update(raw.headers)
        response = raw.parse()
        with self._lock:
            self.calls += 1
            self.prompt_tokens += response.usage.prompt_tokens
            self.completion_tokens += response.usage.completion_tokens
        self._check_answer(response)
        return response

    def _check_answer(self, response: Any) -> None:
        """
        Stop when another model answered or the model reasoned before the answer.
        """

        reasoning_tokens = getattr(response.usage.completion_tokens_details, "reasoning_tokens", 0) or 0
        if response.model != self.settings["response_model"] or reasoning_tokens:
            raise RuntimeError(
                f"{self.settings['name']}: answered by {response.model} with {reasoning_tokens} reasoning tokens; "
                f"expected {self.settings['response_model']} with none"
            )

    def s_tok(self, messages: list[dict[str, str]], answer_prefix: str, unsure: list[str]) -> dict[str, Any]:
        """
        unsure: as in LocalModel; p_unsure sums the variants in the top list, 0 if none is there.
        """

        assert answer_prefix == "", "The OpenAI API cannot prefill the assistant turn."
        response = self._create(
            messages,
            logprobs=True,
            top_logprobs=int(self.settings.get("top_logprobs", self.llm_config["top_logprobs"])),
            **self.settings.get("request", {"temperature": 0, "max_completion_tokens": 1}),
        )
        top = response.choices[0].logprobs.content[0].top_logprobs
        logprob = {entry.token: entry.logprob for entry in top}
        # A variant absent from the top list gets the smallest returned logprob (an upper bound; pre-run correction).
        floor = min(logprob.values())
        out: dict[str, Any] = {}
        for name in ["yes", "no"]:
            variants = self.llm_config[f"{name}_tokens"]
            out[f"p_{name}_observed"] = sum(math.exp(logprob[v]) for v in variants if v in logprob)
            out[f"n_missing_{name}"] = sum(v not in logprob for v in variants)
        answer = max(logprob, key=logprob.get)  # not the sampled token: some models answer at temperature 1
        p_yes = out["p_yes_observed"] + out["n_missing_yes"] * math.exp(floor)
        p_no = out["p_no_observed"] + out["n_missing_no"] * math.exp(floor)
        return {
            **label_probabilities(p_yes, p_no),
            # The mass check uses the observed variants only.
            "mass": out["p_yes_observed"] + out["p_no_observed"],
            **out,
            **({"p_unsure": sum(math.exp(logprob[v]) for v in unsure if v in logprob)} if unsure else {}),
            "logprob_floor": floor,
            "n_top_tokens": len(top),
            "answer_token": answer,
            "in_form": answer in self.llm_config["yes_tokens"] + self.llm_config["no_tokens"] + unsure,
            **usage(response),
        }


def usage(response: Any) -> dict[str, Any]:
    """
    Token usage plus the snapshot that answered and its system fingerprint.
    """

    return {
        "n_prompt_tokens": response.usage.prompt_tokens,
        "n_completion_tokens": response.usage.completion_tokens,
        "response_model": response.model,
        "system_fingerprint": response.system_fingerprint,
    }


CLIENTS = {"local": LocalModel, "moderator": Moderator, "api": APIModel}


def build_model(llm_config: dict, model_key: str) -> LocalModel | APIModel:
    settings = llm_config["model_settings"][model_key]
    return CLIENTS[settings["client"]](settings, llm_config)


def api_cost(settings: dict, prompt_tokens: int, completion_tokens: int) -> float:
    """
    USD at the listed price without cache discounts.
    """

    price = settings["usd_per_million"]
    return (prompt_tokens * price["input"] + completion_tokens * price["output"]) / 1e6
