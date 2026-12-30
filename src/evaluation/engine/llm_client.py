"""The chat client behind an agent (--backend), always with the call shape the agents use:

    client.chat.completions.create(model=..., messages=..., temperature=..., timeout=..., max_tokens=...)
    -> resp.choices[0].message.content, resp.choices[0].finish_reason, resp.usage.prompt_tokens / .completion_tokens

Backends
  openai             Any OpenAI-compatible server (vLLM: every open-model run). Exactly OpenAI(base_url, api_key), as
                     before this module existed, so those requests are unchanged byte for byte.
  bedrock_openai     OpenAI models on Amazon Bedrock (bedrock-runtime's OpenAI-compatible endpoint, model ids like
                     us.openai.gpt-6.1-sol), authenticated with short-term Bedrock API keys made from the machine's
                     IAM credentials and renewed every 30 minutes.
  anthropic_bedrock  Claude on Amazon Bedrock through the Anthropic SDK (engine/backends/anthropic_bedrock.py).

Request rules of the API backends: the lowest reasoning effort an API accepts is the default (--reasoning-effort);
temperature is dropped where the API only accepts its default (GPT-6.1 Sol: 1; Claude Opus 5.5: no sampling
parameters at all).
"""
from __future__ import annotations

import os
import time
from typing import Any, Callable

BACKENDS = ("openai", "bedrock_openai", "anthropic_bedrock")
# Lowest effort each API accepts: GPT-6.1 Sol and Claude Opus 5.5 "low".
DEFAULT_EFFORT = {"bedrock_openai": "low", "anthropic_bedrock": "low"}
SDK_RETRIES = 4   # SDK-level retries (they honour retry-after on 429/503) under the agent's own retry loop


class _Chat:
    def __init__(self, completions: Any):
        self.completions = completions


class _RuledCompletions:
    """chat.completions.create with a backend's request rules, on an OpenAI client from `get_client`."""

    def __init__(self, get_client: Callable[[], Any], *, drop_temperature: bool, max_tokens_field: str,
                 reasoning_effort: str | None):
        self._get_client = get_client
        self.drop_temperature, self.max_tokens_field, self.reasoning_effort = drop_temperature, max_tokens_field, reasoning_effort

    def create(self, **kw: Any) -> Any:
        if self.drop_temperature:
            kw.pop("temperature", None)
        if "max_tokens" in kw and self.max_tokens_field != "max_tokens":
            kw[self.max_tokens_field] = kw.pop("max_tokens")
        if self.reasoning_effort:
            kw.setdefault("reasoning_effort", self.reasoning_effort)
        return self._get_client().chat.completions.create(**kw)


class ChatClient:
    """Duck-typed stand-in for openai.OpenAI exposing only `.chat.completions.create`."""

    def __init__(self, completions: Any):
        self.chat = _Chat(completions)


class _BedrockOpenAIClients:
    """OpenAI clients for bedrock-runtime's OpenAI-compatible endpoint, re-made with a fresh short-term key every
    `renew_s` seconds (keys are presigned from the IAM credentials, which themselves rotate)."""

    def __init__(self, region: str, renew_s: float = 1800.0):
        self.region, self.renew_s = region, renew_s
        self._client, self._made = None, 0.0

    def __call__(self):
        if self._client is None or time.time() - self._made > self.renew_s:
            from aws_bedrock_token_generator import provide_token
            from openai import OpenAI
            self._client = OpenAI(base_url=f"https://bedrock-runtime.{self.region}.amazonaws.com/openai/v1",
                                  api_key=provide_token(region=self.region), max_retries=SDK_RETRIES)
            self._made = time.time()
        return self._client


def make_client(cfg: Any) -> Any:
    """The client for `cfg.backend` (an AgentConfig); see the module docstring."""
    backend = getattr(cfg, "backend", "openai") or "openai"
    if backend == "openai":
        from openai import OpenAI
        return OpenAI(base_url=cfg.api_base, api_key=cfg.api_key)
    effort = getattr(cfg, "reasoning_effort", None) or DEFAULT_EFFORT[backend]
    effort = None if effort == "default" else effort   # "default": leave the API's own default in place
    region = getattr(cfg, "aws_region", None) or os.environ.get("AWS_REGION") or "us-east-1"
    if backend == "bedrock_openai":
        return ChatClient(_RuledCompletions(_BedrockOpenAIClients(region), drop_temperature=True,
                                            max_tokens_field="max_completion_tokens", reasoning_effort=effort))
    if backend == "anthropic_bedrock":
        from evaluation.engine.backends.anthropic_bedrock import AnthropicBedrockChat
        return AnthropicBedrockChat(region=region, effort=effort, max_retries=SDK_RETRIES)
    raise ValueError(f"unknown backend {backend!r}; one of {BACKENDS}")
