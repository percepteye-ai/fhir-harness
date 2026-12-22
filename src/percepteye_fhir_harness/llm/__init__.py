"""Model clients. Both backends are used through the OpenAI chat interface."""

from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI

from ..config import HarnessConfig, RolloutConfig


def make_client(cfg: HarnessConfig) -> tuple[Any, str]:
    """The client for ``cfg.model`` and the model name to pass to it."""
    if cfg.model.backend == "tinker":
        from .tinker_sampling import TinkerSamplingChatClient

        client = TinkerSamplingChatClient.from_config(cfg)
        client.warm_up()  # loads in the background
        return client, cfg.model.sampler_path or cfg.model.base_model
    return AsyncOpenAI(base_url=cfg.model.base_url, api_key=cfg.model.api_key or "EMPTY"), cfg.model.model


def sampling_args(r: RolloutConfig) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if r.top_k and r.top_k > 0:
        extra["top_k"] = r.top_k
    if r.min_p > 0:
        extra["min_p"] = r.min_p
    if not r.enable_thinking:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    args: dict[str, Any] = {
        "temperature": r.temperature,
        "top_p": r.top_p,
        "presence_penalty": r.presence_penalty,
        "max_tokens": r.max_response_tokens,
    }
    return {**args, "extra_body": extra} if extra else args
