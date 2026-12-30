"""Offline checks of src/evaluation/engine/llm_client.py and the Claude adapter (no network, no API key).

1. --backend openai builds exactly OpenAI(base_url=api_base, api_key=api_key), as the agents did before.
2. Claude adapter: system messages become `system`; base64 image_url blocks become Anthropic image blocks;
   temperature is not sent; effort goes to output_config; the reply maps to OpenAI fields (finish_reason, usage);
   a refused request is sent again to the same model (up to REFUSAL_RETRIES times), tokens of all attempts counted.
3. Request rules: bedrock_openai drops temperature and sends max_completion_tokens;
   it adds the default reasoning effort, and "default" sends none.
4. Keys: redact_keys masks a real key and keeps placeholders.
    python test_llm_backends.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "src"))
from evaluation.agents.base import AgentConfig  # noqa: E402
from evaluation.engine import llm_client  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


class Recorder:
    """Stands in for an SDK client: records the kwargs of each create call."""

    def __init__(self, reply):
        self.calls, self.reply = [], reply
        self.chat = SimpleNamespace(completions=self)
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return self.reply


def main() -> None:
    # 1. default backend
    from openai import OpenAI
    c = llm_client.make_client(AgentConfig(api_base="http://127.0.0.1:8510/v1", api_key="EMPTY"))
    check("openai backend is a plain OpenAI client", type(c) is OpenAI and str(c.base_url).startswith("http://127.0.0.1:8510/v1")
          and c.api_key == "EMPTY", f"{type(c).__name__} {c.base_url}")

    # 2. Claude adapter (the SDK client replaced by a recorder)
    from evaluation.engine.backends import anthropic_bedrock as ab
    reply = SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text='{"a": 1}')],
                            stop_reason="max_tokens",
                            usage=SimpleNamespace(input_tokens=100, output_tokens=7, cache_read_input_tokens=20,
                                                  cache_creation_input_tokens=None))
    rec = Recorder(reply)
    comp = ab._Completions(rec, effort="low")
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": [{"type": "text", "text": "hi"},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]}]
    r = comp.create(model="anthropic.claude-opus-5-5", messages=msgs, temperature=0.0, max_tokens=4096, timeout=300)
    sent = rec.calls[0]
    check("Claude request: system, image block, no temperature, effort, timeout",
          sent["system"] == "SYS" and "temperature" not in sent and sent["output_config"] == {"effort": "low"}
          and sent["timeout"] == 300 and sent["max_tokens"] == 4096
          and sent["messages"] == [{"role": "user", "content": [
              {"type": "text", "text": "hi"},
              {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}}]}],
          str({k: v for k, v in sent.items() if k != "messages"}))
    check("Claude reply: text only, finish length, prompt tokens include cache reads",
          r.choices[0].message.content == '{"a": 1}' and r.choices[0].finish_reason == "length"
          and r.usage.prompt_tokens == 120 and r.usage.completion_tokens == 7)

    # 2b. refusals: the same request is sent again (same model); tokens of every attempt count
    def msg(stop, text, tin=10, tout=2):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                               stop_details=SimpleNamespace(category="reasoning_extraction") if stop == "refusal" else None,
                               usage=SimpleNamespace(input_tokens=tin, output_tokens=tout))

    class Seq(Recorder):
        def __init__(self, replies):
            super().__init__(None)
            self.replies = list(replies)

        def create(self, **kw):
            self.calls.append(kw)
            return self.replies.pop(0)

    seq = Seq([msg("refusal", ""), msg("refusal", '{"a"'), msg("end_turn", '{"ok": 1}')])
    r = ab._Completions(seq, effort=None).create(model="anthropic.claude-opus-5-5", messages=msgs, max_tokens=16384)
    check("refusal: same request re-sent, reply of the attempt that went through, tokens of all attempts",
          len(seq.calls) == 3 and seq.calls[0] == seq.calls[2] and all(c["model"] == "anthropic.claude-opus-5-5" for c in seq.calls)
          and "output_config" not in seq.calls[0] and r.choices[0].message.content == '{"ok": 1}'
          and r.choices[0].finish_reason == "stop" and r.usage.prompt_tokens == 30 and r.usage.completion_tokens == 6)
    seq = Seq([msg("refusal", "") for _ in range(ab.REFUSAL_RETRIES + 1)])
    r = ab._Completions(seq, effort=None).create(model="m", messages=msgs, max_tokens=16384)
    check(f"refusal: gives up after {ab.REFUSAL_RETRIES} retries, turn marked refusal",
          len(seq.calls) == ab.REFUSAL_RETRIES + 1 and r.choices[0].finish_reason == "refusal")

    # 3. request rules of the OpenAI-compatible API backends
    ok_reply = SimpleNamespace(choices=[], usage=None)
    for backend, field, keeps_temp, effort in [("bedrock_openai", "max_completion_tokens", False, "low")]:
        rec = Recorder(ok_reply)
        rules = llm_client._RuledCompletions(lambda rec=rec: rec, drop_temperature=not keeps_temp, max_tokens_field=field,
                                             reasoning_effort=llm_client.DEFAULT_EFFORT[backend])
        rules.create(model="m", messages=[], temperature=0.0, max_tokens=4096, timeout=300)
        kw = rec.calls[0]
        check(f"{backend}: {field}, temperature {'kept' if keeps_temp else 'dropped'}, effort {effort}",
              kw.get(field) == 4096 and ("temperature" in kw) == keeps_temp and kw.get("reasoning_effort") == effort
              and (field == "max_tokens" or "max_tokens" not in kw), str(kw))
    rec = Recorder(ok_reply)
    llm_client._RuledCompletions(lambda: rec, drop_temperature=False, max_tokens_field="max_tokens",
                                 reasoning_effort=None).create(model="m", messages=[])
    check("effort 'default' sends no reasoning_effort", "reasoning_effort" not in rec.calls[0])

    # 4. keys
    from evaluation import run_eval
    check("redact_keys masks a real key, keeps EMPTY / None",
          run_eval.redact_keys({"api_key": "sk-real"})["api_key"] == "<redacted>"
          and run_eval.redact_keys({"api_key": "EMPTY"})["api_key"] == "EMPTY"
          and run_eval.redact_keys({"api_key": None})["api_key"] is None)

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
