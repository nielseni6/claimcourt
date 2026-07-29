"""Build a ChatOpenAI client pointed at OpenRouter."""
from __future__ import annotations

import os

from langchain_openai import ChatOpenAI


def make_llm(
    model: str,
    temperature: float,
    base_url: str,
    timeout: int,
    max_tokens: int | None = None,
    provider_sort: str | None = None,
    reasoning_effort: str | None = None,
    seed: int | None = None,
) -> ChatOpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Provide it via the environment, this "
            "project's .env, or your Hermes .env — see the 'key_env_fallback' "
            "setting in config.yaml."
        )
    extra_body: dict = {}
    if provider_sort:  # OpenRouter backend routing: "throughput" | "latency" | "price"
        extra_body["provider"] = {"sort": provider_sort}
    if reasoning_effort:  # OpenRouter unified reasoning control (per-model opt-in)
        extra_body["reasoning"] = {"effort": reasoning_effort}
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_retries=2,
        max_tokens=max_tokens,
        seed=seed,
        extra_body=extra_body or None,
        # Optional OpenRouter attribution headers.
        default_headers={"X-Title": "pcj-langgraph"},
    )
