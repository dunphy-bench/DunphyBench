"""Claude on Amazon Bedrock (Mantle endpoint) behind the agents' chat-completions call shape.

The agents build OpenAI-format requests (a system message, then user content made of text and base64 image_url
blocks) and read OpenAI-format replies. This adapter sends the same content through the Anthropic SDK's
AnthropicBedrockMantle client and returns an object with the fields the agents read:
  resp.choices[0].message.content, resp.choices[0].finish_reason, resp.usage.prompt_tokens / .completion_tokens

Request differences, all forced by the model: Claude Opus 5.5 takes no sampling parameters (the agents' temperature
is dropped) and thinking cannot be switched off, so `effort` sets how much it thinks (None: the API default);
max_tokens counts thinking too.

Refusals: Claude Opus 5.5's safeguards sometimes stop a reply (stop_reason "refusal"); on this benchmark it is the
reasoning_extraction classifier reacting to the required "thoughts" field, and it is stochastic (a replay of the
same request usually goes through). Like a dropped API call, a refused request is sent again, to the same model, up
to REFUSAL_RETRIES more times; each refusal is printed to the session log ("[Claude refusal ...]"), and the tokens of
every attempt are counted. If every attempt is refused, the last one is passed on as finish_reason "refusal" with
whatever text came back, so the turn is logged and parsed like any other. No other model ever answers in its place.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "refusal"}
REFUSAL_RETRIES = 3


def _block(b: Any) -> dict:
    if isinstance(b, str):
        return {"type": "text", "text": b}
    t = b.get("type")
    if t == "text":
        return {"type": "text", "text": b["text"]}
    if t == "image_url":
        url = b["image_url"]["url"]
        if url.startswith("data:"):
            head, data = url.split(",", 1)
            return {"type": "image", "source": {"type": "base64", "media_type": head[5:].split(";")[0], "data": data}}
        return {"type": "image", "source": {"type": "url", "url": url}}
    raise ValueError(f"unsupported content block type {t!r} for Claude")


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """(system, messages) in Anthropic Messages format from OpenAI chat messages."""
    system: list[str] = []
    out: list[dict] = []
    for m in messages:
        content = m["content"]
        if m["role"] == "system":
            system.append(content if isinstance(content, str) else "".join(b.get("text", "") for b in content))
            continue
        blocks = [_block(content)] if isinstance(content, str) else [_block(b) for b in content]
        out.append({"role": m["role"], "content": blocks})
    return "\n\n".join(system), out


class _Completions:
    def __init__(self, client: Any, effort: str | None):
        self._client, self._effort = client, effort

    def create(self, *, model: str, messages: list[dict], max_tokens: int | None = None, timeout: float | None = None,
               temperature: float | None = None, **_: Any) -> SimpleNamespace:
        del temperature   # not accepted by Claude Opus 5.5
        system, msgs = to_anthropic(messages)
        kw: dict = {"model": model, "max_tokens": max_tokens or 4096, "messages": msgs}
        if system:
            kw["system"] = system
        if self._effort:
            kw["output_config"] = {"effort": self._effort}
        if timeout is not None:
            kw["timeout"] = timeout
        tokens_in = tokens_out = 0
        for attempt in range(REFUSAL_RETRIES + 1):
            r = self._client.messages.create(**kw)
            u = r.usage
            cached = (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0)
            tokens_in += u.input_tokens + cached
            tokens_out += u.output_tokens
            if r.stop_reason != "refusal":
                break
            category = getattr(getattr(r, "stop_details", None), "category", None)
            print(f"    [Claude refusal ({category}), attempt {attempt + 1}/{REFUSAL_RETRIES + 1}"
                  + (" — sending the same request again]" if attempt < REFUSAL_RETRIES else " — giving up, step counts as refused]"),
                  flush=True)
        text = "".join(b.text for b in r.content if b.type == "text")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=FINISH.get(r.stop_reason, r.stop_reason))],
            usage=SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out))


class AnthropicBedrockChat:
    """Duck-typed stand-in for openai.OpenAI (only `.chat.completions.create`)."""

    def __init__(self, region: str, effort: str | None = "low", max_retries: int = 4):
        from anthropic import AnthropicBedrockMantle
        self.chat = SimpleNamespace(completions=_Completions(AnthropicBedrockMantle(aws_region=region, max_retries=max_retries), effort))
