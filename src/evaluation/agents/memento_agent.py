"""MementoAgent: thin client for a memory service + a vLLM server with --enable-prompt-embeds.

Per turn:
  1. ask the memory service (--memento-service) for the memory of the session so far;
  2. send the system prompt (requirements, budget, action grammar) plus a user message
     [MEMORY, turn header, ego image, map image, "What is your next action?"] to the vLLM chat endpoint;
  3. report this turn (text + both frames) to the memory service so it is part of the memory from the next turn on.

The memory's form is decided by the service (it answers /reset with its memory_format):
  memento / memento_text  MeMento (memento.memento_service): per left house "Env K (n steps): r01 <t> ... r07 <t>", one soft
                          verdict token per requirement (prompt_embeds), or the same verdicts as words; + the current house's recent log
  structured              text records / summaries per left house (memento.baselines.service --memory-format structured, memento.baselines.rag)
  soft                    paper-style soft tokens: one block of learned tokens per visited house (memento.baselines.service --memory-format soft)
"""
from __future__ import annotations

import base64
import io
import json
import time
from typing import Optional

import requests
from openai import OpenAI
from PIL import Image

from evaluation.agents.base import AgentBase, AgentConfig
from evaluation.agents.in_context_memory_agent import InContextMemoryAgent, _image_block, _strip_images
from evaluation.engine.actions import first_json_object, parse_action
from evaluation.engine.errors import FatalAgentError, non_retryable

from memento.prompts import MEMORY_HEADER, env_block_label, system_prompt  # noqa: E402
from memento.memory_prompts import sr_system_prompt  # noqa: E402


def _jpeg_b64(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


class MementoAgent(AgentBase):
    def __init__(self, cfg: AgentConfig):
        super().__init__(cfg)
        extra = cfg.extra or {}
        self.service = (extra.get("memento_service") or "http://127.0.0.1:8601").rstrip("/")
        self.hints = bool(extra.get("memento_hints"))   # brace repair + per-env step counts
        self.deep = bool(extra.get("memento_deep"))     # thorough per-environment exploration guidance
        self.http = requests.Session()
        self._client: Optional[OpenAI] = None
        self._system_prompt: Optional[str] = None
        self.session_id: str = ""
        self._turn = 0
        self.last_prompt: Optional[list] = None
        self.last_memory: dict = {}
        self.skip_step_post = False   # replay harness: the caller posts the LOGGED step itself

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(base_url=self.cfg.api_base, api_key=self.cfg.api_key)
        return self._client

    # ── AgentBase ───────────────────────────────────────────────────────────────────────────────────
    def reset(self, instance: dict) -> None:
        self._system_prompt = None
        self._turn = 0
        self.last_usage, self.last_prompt, self.last_memory = {}, None, {}
        self.session_id = f"{instance['instance_id']}_{int(time.time() * 1000)}"
        self._instance = instance
        self._options = (self.cfg.extra or {}).get("memento_options")
        r = self._post("/reset", {"session_id": self.session_id, "requirements": instance["requirements"],
                                  "n_envs": 0, "options": self._options}, retries=6)
        self._format = (r or {}).get("memory_format") or "soft"

    def on_session_end(self, result: dict) -> None:
        try:
            self._post("/end", {"session_id": self.session_id}, retries=1)
        except Exception:
            pass

    def act(self, obs: dict) -> tuple[str, str | None, list | None]:
        self._turn += 1
        if self._system_prompt is None:
            fmt = getattr(self, "_format", "soft")
            if fmt == "rag":   # automatic retrieval baseline: describe the memory as what it is
                from memento.prompts import MEMENTO_NOTE
                self._system_prompt = system_prompt(obs["requirements"], obs["n_envs"], obs["max_steps_per_env"], obs["max_steps_per_session"]).replace(
                    MEMENTO_NOTE, "A MEMORY retrieved from your earlier observations is shown above the images each turn: for every requirement, the most "
                                  "relevant past observations from the houses you already left (house and step), with one image of each requirement's "
                                  "best match. Use it to recall and compare the houses.")
            elif fmt in ("memento", "memento_text"):
                self._system_prompt = sr_system_prompt(obs["requirements"], obs["n_envs"], obs["max_steps_per_env"], obs["max_steps_per_session"],
                                                       text=fmt == "memento_text")
            else:
                self._system_prompt = system_prompt(obs["requirements"], obs["n_envs"], obs["max_steps_per_env"], obs["max_steps_per_session"])
        mem = self._post("/memory", {"session_id": self.session_id}, retries=6)
        self.last_memory = {"n_blocks": len(mem.get("blocks", [])), "tokens": sum(b["n_tokens"] for b in mem.get("blocks", [])),
                            "steps_per_env": mem.get("steps_per_env", {}), "mode": mem.get("mode"), "format": mem.get("format", "soft"),
                            "n_records": len(mem.get("text_blocks", [])) + len(mem.get("sr_blocks") or []),
                            "n_soft_parts": sum(1 for b in (mem.get("sr_blocks") or []) for p in b["parts"] if "embeds" in p),
                            "record_chars": sum(len(t["text"]) for t in mem.get("text_blocks", [])) + len(mem.get("current_log") or ""),
                            "n_images": sum(1 for t in mem.get("text_blocks", []) if t.get("image_b64"))}
        self._memory_header = mem.get("memory_header") or ""     # the service may override the memory header (e.g. summary baseline)
        content = self._build_user_content(obs, mem.get("blocks", []), mem.get("text_blocks", []), mem.get("current_log") or "", mem.get("current_env"),
                                           mem.get("sr_blocks"))
        messages = [{"role": "system", "content": self._system_prompt}, {"role": "user", "content": content}]
        self.last_prompt = _strip_images([{"role": "system", "content": self._system_prompt},
                                          {"role": "user", "content": [self._loggable(c) for c in content]}])
        raw_text = self._call_with_retry(messages)
        if self.hints:
            raw_text = self._repair_json(raw_text)
        data = first_json_object(raw_text) or {}
        thoughts = data.get("thoughts") if isinstance(data.get("thoughts"), str) else None
        observation = data.get("observation") if isinstance(data.get("observation"), str) else ""
        action_text = InContextMemoryAgent._summarise_action(raw_text, obs)
        ok = True  # execution outcome is known only after the engine acts; the next turn's header reports it
        if self.skip_step_post:
            self.last_usage = {**self.last_usage, "memento": self.last_memory}
            return raw_text, thoughts, None
        try:
            self._post("/step", {"session_id": self.session_id, "env_label": obs["env_label"], "observation": observation or "",
                                 "thoughts": thoughts or "", "action": action_text, "action_ok": ok,
                                 "ego_jpeg_b64": _jpeg_b64(obs["ego_image"]), "map_jpeg_b64": _jpeg_b64(obs["map_image"])}, retries=6)
        except Exception as exc:
            print(f"    [memento service /step failed: {exc}]")
        self.last_usage = {**self.last_usage, "memento": self.last_memory}
        return raw_text, thoughts, None

    # ── prompt ──────────────────────────────────────────────────────────────────────────────────────
    def _build_user_content(self, obs: dict, blocks: list[dict], text_blocks: list[dict] | None = None, current_log: str = "",
                            current_env: str | None = None, sr_blocks: list[dict] | None = None) -> list:
        text_blocks = text_blocks or []
        notices = []
        if obs["forced_switch"]:
            notices.append("⚠ You were automatically advanced to this environment (previous env step budget exhausted).")
        if obs["forced_submit"]:
            notices.append("⚠ Session step budget almost exhausted — consider submitting your best answer.")
        header = (f"[Turn {obs['total_steps'] + 1} | {obs['env_label']} ({obs['env_index'] + 1}/{obs['n_envs']}) | "
                  f"Steps in env: {obs['steps_in_env']}/{obs['max_steps_per_env']} | Total steps: {obs['total_steps']}/{obs['max_steps_per_session']}]")
        if notices:
            header += "\n" + "\n".join(notices)
        step_history = obs.get("step_history", [])
        if step_history:
            last = step_history[-1]
            last_action = last["parsed"]["action_detail"] or last["parsed"]["action_type"]
            if not last["execution"]["success"]:
                header += f"\n⚠ Last action ({last_action}) was BLOCKED: {last['execution']['message']}. Try a different direction."
            else:
                header += f"\n✓ Last action ({last_action}) succeeded."
        if len(step_history) >= 6:
            recent = [h["parsed"].get("action_detail", "") for h in step_history[-6:] if h["parsed"].get("action_type") == "NavigateAction"]
            opp = {"MoveAhead": "MoveBack", "MoveBack": "MoveAhead", "MoveLeft": "MoveRight", "MoveRight": "MoveLeft"}
            if len(recent) >= 6 and all(recent[i] == opp.get(recent[i - 1], "") for i in range(1, len(recent))):
                header += "\n⚠ You appear STUCK — alternating opposite directions. Try RotateLeft/RotateRight to reorient, use the map, or switch environment."
        content: list = []
        if sr_blocks is not None:
            # MeMento: per visited environment, text labels interleaved with soft verdict tokens (prompt_embeds), then the
            # current environment's recent raw log and the same step-count / exploration guidance as the text records
            content.append({"type": "text", "text": getattr(self, "_memory_header", "") or "MEMORY — one compressed record per environment you already visited:"})
            for b in sr_blocks:
                for part in b["parts"]:
                    if "text" in part:
                        content.append({"type": "text", "text": part["text"]})
                    else:
                        content.append({"type": "prompt_embeds", "data": part["embeds"]})
            if not sr_blocks:
                content.append({"type": "text", "text": "\n(no other environment visited yet)"})
            if current_log:
                content.append({"type": "text", "text": f"\n\nCURRENT ENVIRONMENT {current_env or obs['env_label']} — your most recent steps here:\n{current_log}"})
            counts = self.last_memory.get("steps_per_env") or {}
            summary = ", ".join(f"{e} {n}" for e, n in counts.items())
            content.append({"type": "text", "text": "\n\nSteps spent per environment so far: " + (summary or "none") +
                            (". Records only cover what you actually checked: 'unchecked' requirements are open questions, not failures. "
                             "Before leaving an environment, check every requirement that can be verified in it — enter the relevant rooms "
                             "(kitchen, bedrooms, bathroom, living room), look around, and read the map for room counts and areas; a "
                             "thorough visit usually takes 8-12 steps. Switch only when the house is already ruled out or everything "
                             "checkable here has been checked. Visit every environment before you submit, then submit the one with the "
                             "most confirmed and no ruled-out requirements." if self.deep else
                             ". 'Unchecked' requirements still need to be looked at; an environment with only 1-2 steps is barely explored. "
                             "Explore every environment before you submit, unless the current one visibly satisfies all requirements.")})
            content.append({"type": "text", "text": "\n" + header + "\n\nImage 1 — Ego view:"})
        elif text_blocks or (current_log and blocks == []):
            # text records / summaries per left environment + the current environment's recent raw log
            content.append({"type": "text", "text": getattr(self, "_memory_header", "") or
                            "MEMORY — one record per environment you already visited, compressed from your "
                            "own observations against the requirements (confirmed / ruled out / unchecked requirement ids):"})
            for t in text_blocks:
                content.append({"type": "text", "text": "\n" + t["text"]})
                if t.get("image_b64"):   # retrieval baseline: one tiled image of the retrieved frames
                    content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + t["image_b64"]}})
            if not text_blocks:
                content.append({"type": "text", "text": "\n(no other environment visited yet)"})
            if current_log:
                content.append({"type": "text", "text": f"\n\nCURRENT ENVIRONMENT {current_env or obs['env_label']} — your most recent steps here:\n{current_log}"})
            counts = self.last_memory.get("steps_per_env") or {}
            summary = ", ".join(f"{e} {n}" for e, n in counts.items())
            if self.deep:
                content.append({"type": "text", "text": "\n\nSteps spent per environment so far: " + (summary or "none") +
                                ". Records only cover what you actually checked: 'unchecked' requirements are open questions, not failures. "
                                "Before leaving an environment, check every requirement that can be verified in it — enter the relevant rooms "
                                "(kitchen, bedrooms, bathroom, living room), look around, and read the map for room counts and areas; a "
                                "thorough visit usually takes 8-12 steps. Switch only when the house is already ruled out or everything "
                                "checkable here has been checked. Visit every environment before you submit, then submit the one with the "
                                "most confirmed and no ruled-out requirements."})
            else:
                content.append({"type": "text", "text": "\n\nSteps spent per environment so far: " + (summary or "none") +
                                ". 'Unchecked' requirements still need to be looked at; an environment with only 1-2 steps is barely explored. "
                                "Explore every environment before you submit, unless the current one visibly satisfies all requirements."})
            content.append({"type": "text", "text": "\n" + header + "\n\nImage 1 — Ego view:"})
        elif blocks:
            content.append({"type": "text", "text": MEMORY_HEADER})
            for b in blocks:
                content.append({"type": "text", "text": env_block_label(b["env_label"])})
                content.append({"type": "prompt_embeds", "data": b["data"]})
            if self.hints:
                counts = self.last_memory.get("steps_per_env") or {}
                order = [b["env_label"] for b in blocks]
                summary = ", ".join(f"{e} {counts.get(e, '?')}" for e in order if e in counts)
                content.append({"type": "text", "text": "\nSteps you have spent in each environment so far: " + summary +
                                ". An environment with only 1-2 steps is barely explored — look around (several steps) before judging it, "
                                "and explore every environment before you submit."})
            content.append({"type": "text", "text": "\n" + header + "\n\nImage 1 — Ego view:"})
        else:
            content.append({"type": "text", "text": "MEMORY: (empty — this is your first step of the session)\n\n" + header + "\n\nImage 1 — Ego view:"})
        content += [_image_block(obs["ego_image"]), {"type": "text", "text": "Image 2 — Map:"}, _image_block(obs["map_image"]),
                    {"type": "text", "text": "What is your next action?"}]
        return content

    @staticmethod
    def _repair_json(text: str) -> str:
        """The soft prefix makes the model drop the opening brace now and then ('"observation": ...'); restore it."""
        if parse_action(text)[0] is not None:
            return text
        t = (text or "").strip()
        if t.startswith('"'):
            for cand in ("{" + t, "{" + t + "}", "{" + t + "}}", "{" + t + '"}', "{" + t + '"}}', "{" + t + '"}}}'):
                if parse_action(cand)[0] is not None:
                    return cand
        return text

    @staticmethod
    def _loggable(part: dict) -> dict:
        if part.get("type") == "prompt_embeds":
            return {"type": "prompt_embeds", "data": "<memory block omitted>"}
        return part

    # ── HTTP ────────────────────────────────────────────────────────────────────────────────────────
    def _post(self, path: str, payload: dict, retries: int = 3) -> dict:
        last = None
        for attempt in range(retries):
            try:
                r = self.http.post(self.service + path, data=json.dumps(payload), headers={"Content-Type": "application/json"},
                                   timeout=self.cfg.timeout_seconds)
                if r.status_code == 404 and path != "/reset":   # the service forgot us (restart): re-register and replay nothing
                    self._post("/reset", {"session_id": self.session_id, "requirements": self._instance["requirements"], "n_envs": 0,
                                          "options": getattr(self, "_options", None)}, retries=1)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception as exc:
                last = exc
                time.sleep(min(30, 2 ** attempt))
        raise RuntimeError(f"memento service {path} failed: {last}")

    def _call_with_retry(self, messages: list) -> str:
        last_err = None
        for attempt in range(self.cfg.max_retries):
            try:
                extra = {"max_tokens": self.cfg.max_tokens} if self.cfg.max_tokens is not None else {}
                resp = self.client.chat.completions.create(model=self.cfg.model, messages=messages, temperature=self.cfg.temperature,
                                                           timeout=self.cfg.timeout_seconds, **extra)
                text = resp.choices[0].message.content or ""
                self.last_usage = {"input_tokens": getattr(resp.usage, "prompt_tokens", 0),
                                   "output_tokens": getattr(resp.usage, "completion_tokens", 0),
                                   "finish_reason": resp.choices[0].finish_reason}
                return text
            except Exception as exc:
                if non_retryable(exc):  # the server rejected the request: every retry would fail the same way
                    raise FatalAgentError(f"HTTP {exc.status_code}: {exc}") from exc
                last_err = exc
                wait = 2 ** attempt
                print(f"    [API error attempt {attempt + 1}/{self.cfg.max_retries}: {str(exc)[:200]} — retrying in {wait}s]")
                time.sleep(wait)
        print(f"    [All retries exhausted: {last_err} — falling back to MoveAhead]")
        self.last_usage = {}
        return '{"observation": "", "thoughts": "API failed, moving ahead.", "action": "navigate", "action_parameters": {"command": "MoveAhead"}}'
