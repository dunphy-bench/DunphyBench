"""
Unified LLM caller supporting:
  - OpenAI GPT (via OPENAI_API_KEY)
  - Google Gemini (via GEMINI_API_KEY, through Gemini's OpenAI-compatible endpoint)
  - Local vLLM endpoint (Qwen3 or any OpenAI-compatible server)

All raw outputs are cached to {cache_dir}/{house_index}_{prompt_hash}.json (configure(cache_dir=...);
default task_generation/work/llm_cache). The cache key includes model_name and temperature so different
configs don't collide. With configure(cache_log=...), every cache entry a call reads or writes is appended to
that file, so a dataset can archive exactly the replies it was built from.
API keys come from the environment (OPENAI_API_KEY, GEMINI_API_KEY); key_from_file() reads one from a file
and Redacted keeps it out of any output.
"""

import hashlib
import json
import os
from pathlib import Path

from openai import OpenAI

_DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "work" / "llm_cache"
_CACHE_LOG: Path | None = None


def configure(cache_dir: str | Path | None = None, cache_log: str | Path | None = None) -> None:
    """Set the default cache directory and the file that records the cache entries used."""
    global _DEFAULT_CACHE_DIR, _CACHE_LOG
    if cache_dir is not None:
        _DEFAULT_CACHE_DIR = Path(cache_dir)
    if cache_log is not None:
        _CACHE_LOG = Path(cache_log)


def _log_use(path: Path) -> None:
    if _CACHE_LOG is not None:
        with open(_CACHE_LOG, "a") as fh:
            fh.write(path.name + "\n")


def key_from_file(path: str | Path) -> str:
    """The API key in a key file: its longest run of 30+ key characters (the file may hold notes too)."""
    import re
    tokens = re.findall(r"[0-9A-Za-z_\-\.]{30,}", Path(path).read_text())
    if not tokens:
        raise ValueError(f"no API key found in {path}")
    return max(tokens, key=len)


def key_env_var(model_name: str) -> str | None:
    """The environment variable the backend of model_name reads its key from."""
    name = model_name.lower()
    return "GEMINI_API_KEY" if "gemini" in name else "OPENAI_API_KEY" if "gpt" in name else None


class Redacted:
    """A text stream wrapper that replaces every occurrence of `secret` before writing."""

    def __init__(self, stream, secret: str):
        self._s, self._k = stream, secret

    def write(self, text):
        return self._s.write(text.replace(self._k, "[REDACTED]") if self._k else text)

    def flush(self):
        return self._s.flush()

    def __getattr__(self, name):
        return getattr(self._s, name)


def _cache_key(prompt: str, model_name: str, temperature: float, tag: str = "") -> str:
    blob = f"{model_name}|{temperature}|{prompt}" + (f"|{tag}" if tag else "")  # no tag: the original keys
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def generate(
    prompt: str,
    model_name: str = "gpt-5.4",
    port: int = 1206,
    temperature: float = 1.0,
    house_index: int | None = None,
    cache_dir: Path | None = None,
    cache_tag: str = "",
) -> tuple[str, str]:
    """
    Call the specified model with the given prompt.

    Returns (response_text, reasoning_text).

    Caching:
      If house_index is provided, the raw response is cached to
      {cache_dir}/{house_index}_{hash}.json and served from cache on re-runs.
      Pass house_index=None to skip caching (e.g. QC / ad-hoc calls).
      cache_tag goes into the cache key only (not the prompt), so a retry can draw a fresh reply to the
      same prompt; without one the key is unchanged.
    """
    if cache_dir is None:
        cache_dir = _DEFAULT_CACHE_DIR

    # ── cache lookup ────────────────────────────────────────────────────────────
    cache_file = None
    if house_index is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(prompt, model_name, temperature, cache_tag)
        cache_file = cache_dir / f"{house_index}_{key}.json"
        if cache_file.exists():
            try:
                entry = json.loads(cache_file.read_text())
                _log_use(cache_file)
                return entry["response"], entry.get("reasoning", "")
            except Exception:
                pass  # corrupted cache → re-generate

    # ── dispatch ────────────────────────────────────────────────────────────────
    if "gpt" in model_name.lower():
        response, reasoning = _gpt_generate(prompt, model_name, temperature)
    elif "gemini" in model_name.lower():
        response, reasoning = _gemini_generate(prompt, model_name, temperature)
    elif "qwen" in model_name.lower():
        response, reasoning = _qwen3_generate(prompt, model_name, port, temperature)
    else:
        raise ValueError(f"Unsupported model: {model_name!r}. "
                         "Use a model name containing 'gpt', 'gemini' or 'qwen'.")

    # ── cache write ─────────────────────────────────────────────────────────────
    if cache_file is not None:
        try:
            cache_file.write_text(json.dumps(
                {"response": response, "reasoning": reasoning,
                 "model": model_name, "temperature": temperature},
                ensure_ascii=False, indent=2
            ))
            _log_use(cache_file)
        except Exception:
            pass  # non-fatal

    return response, reasoning


# ── backends ─────────────────────────────────────────────────────────────────────

def _gpt_generate(prompt: str, model_name: str, temperature: float) -> tuple[str, str]:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip(), ""


def _gemini_generate(prompt: str, model_name: str, temperature: float) -> tuple[str, str]:
    client = OpenAI(api_key=os.getenv("GEMINI_API_KEY"),
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip(), ""


def _qwen3_generate(
    prompt: str,
    model_name: str,
    port: int,
    temperature: float,
) -> tuple[str, str]:
    client = OpenAI(
        api_key="EMPTY",
        base_url=f"http://localhost:{port}/v1",
    )
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    msg = resp.choices[0].message
    text = msg.content.strip()
    reasoning = ""
    if hasattr(msg, "reasoning_content") and msg.reasoning_content:
        reasoning = msg.reasoning_content.strip()
    return text, reasoning
