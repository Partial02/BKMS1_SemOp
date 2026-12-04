"""Thin, provider-agnostic LLM clients.

Every client takes chat messages ``[{"role": "system"|"user"|"assistant", "content": str}]``
and returns a :class:`Completion`. Caching is intentionally not implemented.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int  # includes thinking / reasoning tokens when the provider bills them as output
    stop_reason: str | None = None


class LLMClient:
    #: Model name sent to the provider.
    model: str = ""
    #: Model name used to look up the price (lets a mock be priced like a real model).
    price_model: str = ""

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:  # pragma: no cover
        raise NotImplementedError

    def describe(self) -> dict:
        return {"client": type(self).__name__, "model": self.model, "price_model": self.price_model}


class AnthropicClient(LLMClient):
    """Claude Messages API. ``effort`` is sent as ``output_config.effort``.

    Claude Haiku 5.5 does not accept temperature/top_p/top_k, so none are sent.
    ``thinking``: ``None`` sends nothing (Haiku 5.5 then thinks adaptively, billed as output),
    ``"off"`` sends ``{"type": "disabled"}`` (Haiku 5.5 accepts it at effort high or below),
    ``"adaptive"`` sends ``{"type": "adaptive"}``.
    """

    def __init__(self, model: str = "claude-haiku-5-5", effort: str | None = "low", api_key: str | None = None,
                 thinking: str | None = None):
        import anthropic

        # api_key=None lets the SDK resolve ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = anthropic.Anthropic(api_key=api_key, max_retries=0)  # retries are handled by the executor
        self.model = model
        self.price_model = model
        self.effort = effort
        self.thinking = thinking

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        chat = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        kwargs: dict = {"model": self.model, "max_tokens": max_tokens, "messages": chat}
        if system:
            kwargs["system"] = system
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.thinking == "off":
            kwargs["thinking"] = {"type": "disabled"}
        elif self.thinking == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}
        r = self.client.messages.create(**kwargs)
        text = "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")
        return Completion(text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason)

    def describe(self) -> dict:
        return {**super().describe(), "effort": self.effort, "thinking": self.thinking}


class OpenAIClient(LLMClient):
    """OpenAI Chat Completions API (e.g. ``gpt-6-luna``).

    Also used for Gemini through Google's OpenAI-compatible endpoint (``base_url``).
    """

    def __init__(self, model: str = "gpt-6-luna", reasoning_effort: str | None = "low", api_key: str | None = None,
                 base_url: str | None = None):
        import openai

        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self.model = model
        self.price_model = model
        self.reasoning_effort = reasoning_effort
        self.base_url = base_url

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:
        kwargs: dict = {"model": self.model, "messages": messages, "max_completion_tokens": max_tokens}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        r = self.client.chat.completions.create(**kwargs)
        choice = r.choices[0]
        return Completion(choice.message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens,
                          choice.finish_reason)

    def describe(self) -> dict:
        return {**super().describe(), "reasoning_effort": self.reasoning_effort, "base_url": self.base_url}


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


class MockLLM(LLMClient):
    """Offline client for tests and dry runs.

    ``responder(messages) -> str`` produces the answer. Token counts are estimated
    (characters / 4) so a dry run gives a cost estimate at ``price_model`` prices.
    """

    def __init__(self, responder: Callable[[list[dict]], str], price_model: str = "claude-haiku-5-5",
                 fail_every: int = 0):
        self.responder = responder
        self.model = "mock"
        self.price_model = price_model
        self.fail_every = fail_every  # >0: raise on every n-th call, to exercise retries
        self._n = 0

    def complete(self, messages: list[dict], max_tokens: int) -> Completion:
        self._n += 1
        if self.fail_every and self._n % self.fail_every == 0:
            raise RuntimeError("mock transient error")
        text = self.responder(messages)
        prompt = "".join(m["content"] for m in messages)
        return Completion(text, estimate_tokens(prompt) + 4 * len(messages), estimate_tokens(text), "end_turn")


#: Default model per provider (--model overrides).
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-6-luna", "gemini": "gemini-2.5-flash-lite"}
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def make_client(provider: str, model: str | None = None, effort: str | None = "low",
                thinking: str | None = None) -> LLMClient:
    """Build a client. Keys come from the environment (see semop/env.py and .env.example).

    ``effort="none"`` (or None) sends no effort / reasoning_effort parameter.
    """
    from semop.env import require_key

    if effort in ("none", ""):
        effort = None
    model = model or DEFAULT_MODELS.get(provider)
    if provider == "anthropic":
        return AnthropicClient(model, effort=effort, thinking=thinking)
    if provider == "openai":
        return OpenAIClient(model, reasoning_effort=effort, api_key=require_key("openai"))
    if provider == "gemini":
        return OpenAIClient(model, reasoning_effort=effort, api_key=require_key("gemini"),
                            base_url=GEMINI_OPENAI_BASE_URL)
    raise ValueError(f"Unknown provider: {provider}")
