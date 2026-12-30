"""
InContextMemoryAgent: VLM agent with an in-prompt memory log.

Each turn the model outputs {observation, thoughts, action, action_parameters}.
The observation is stored in a per-session memory log that is injected into
every subsequent prompt, giving the model cross-turn recall without carrying
full conversation history.  Oldest entries are dropped when the log exceeds
MAX_HISTORY_CHARS.

Tools (retriever, sketchpad) are expressed as action: "tool_call" and executed
by the engine via on_tool_call().
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from typing import Optional

from openai import OpenAI
from PIL import Image

from evaluation.agents.base import AgentBase, AgentConfig
from evaluation.engine.errors import FatalAgentError, non_retryable
from evaluation.engine.llm_client import make_client
from evaluation.engine.actions import NavigateAction, first_json_object, parse_action
from evaluation.agents.tools.sketchpad import Sketchpad
from evaluation.agents.tools.retriever import Retriever


# ── Constants ──────────────────────────────────────────────────────────────────

MAX_HISTORY_CHARS = 4_000   # soft cap; oldest entries dropped when exceeded


# ── Prompt templates ───────────────────────────────────────────────────────────

SYSTEM_TEMPLATE = """\
You are an embodied agent exploring virtual house environments to find the one \
that best satisfies a given set of requirements.

TASK
────
You will explore {n_envs} environments (labelled Env A, Env B, …) and must \
identify which single environment best satisfies ALL the requirements below.

────
{requirements_block}

BUDGET
────
• You have at most {max_steps_per_env} navigation steps inside each environment.
• You have at most {max_steps_per_session} steps total across all environments.
• When either limit is reached the session advances automatically.
• Plan your exploration accordingly — use the minimap to navigate efficiently.

INPUTS (each turn)
────
You receive two images every turn:
  1. Ego view  — your first-person camera (what the agent sees).
  2. Map       — a minimap showing rooms, your position (blue dot + FOV cone), \
and doors (amber dots).

A MEMORY LOG of your past observations is shown above the images each turn.  \
Use it to track what you have already seen across environments.

OUTPUT FORMAT
────
Return EXACTLY ONE JSON object per turn with these four fields:

  "observation"       — ≤ 20 words. What you currently perceive from the ego view, \
map, or memory log.
  "thoughts"          — Your reasoning: which requirements are confirmed or ruled out, \
what you plan to do next.
  "action"            — One of: navigate | switch_env | submit{tool_action_list}
  "action_parameters" — A dict with the parameters for your chosen action (see below).

ACTIONS
────
Navigate inside the current environment:
  {{"observation": "...", "thoughts": "...", "action": "navigate", \
"action_parameters": {{"command": "<CMD>"}}}}
  <CMD> must be one of:
    MoveAhead  MoveBack  MoveLeft  MoveRight
    RotateLeft  RotateRight  LookUp  LookDown

Switch to a different environment:
  {{"observation": "...", "thoughts": "...", "action": "switch_env", \
"action_parameters": {{"target": "next"}}}}
  {{"observation": "...", "thoughts": "...", "action": "switch_env", \
"action_parameters": {{"target": "prev"}}}}
  {{"observation": "...", "thoughts": "...", "action": "switch_env", \
"action_parameters": {{"target": <0-based-int>}}}}

Submit your final answer (ends the session):
  {{"observation": "...", "thoughts": "...", "action": "submit", \
"action_parameters": {{"chosen_env": "Env B"}}}}
{tool_sections}
STRATEGY TIPS
────
• MoveAhead / MoveBack — step forward or backward.
• MoveLeft / MoveRight — strafe left or right.
• RotateLeft / RotateRight — turn in place to change facing direction.
• LookUp / LookDown — tilt camera up or down to see high/low objects.
• Use the map to see room layout, your position, and door locations.
• Switch environments (switch_env) when you have gathered enough evidence.
• You can revisit environments before submitting.
• You MUST submit to record your answer — do not exhaust your budget \
without submitting.{tool_strategy_tip}
"""

SKETCHPAD_TOOL_ACTION = " | tool_call"

SKETCHPAD_SECTION = """
SKETCHPAD TOOL
────
PURPOSE
  A persistent notepad that survives across ALL turns and ALL environments.
  Use it as your running scorecard of verdicts — separate from the memory log
  which stores raw observations.

WHEN TO USE
  • As soon as you confirm or rule out a requirement, record your verdict.
  • After switching environments, note your overall verdict on the one you left.
  Note: calling this tool spends one step.  Content is capped at 1 500 characters;
  oldest lines are dropped automatically when the limit is reached.

WHAT TO WRITE
  Focus on verdicts, not raw observations (those go in the memory log):
    "Env A: ✓ r01 (2 beds), ✓ r03 (open kitchen), ✗ r02 (no garage)"
    "Best candidate so far: Env A (3/4 reqs confirmed)"

HOW TO CALL
  {{"observation": "...", "thoughts": "...", "action": "tool_call", \
"action_parameters": {{"tool": "sketchpad", "ops": [{{"op": "append", "content": "Env A: ✓ r01 (2 beds)"}}]}}}}

  Supported ops:
    "append"  — add a new line
    "write"   — replace entire content
    "clear"   — erase everything
"""

RETRIEVER_SECTION = """
RETRIEVER TOOL
────
PURPOSE
  Semantic search over your full memory log — including entries that have been
  trimmed from the visible window.  Results appear at the top of your next turn.

WHEN TO USE
  • Before revisiting an environment — recall what you observed there before.
  • To compare a feature across environments.
  • When the memory log is long and an early detail may have been cut off.
  Note: calling this tool spends one step.  Content is capped at 1 500 characters;
  oldest lines are dropped automatically when the limit is reached.

WHAT MAKES A GOOD QUERY
  Use concrete nouns matching your observation notes:
    Good:  "garage parking"  |  "open kitchen island"  |  "master bedroom ensuite"
    Bad:   "good place"  — too vague.

HOW TO CALL
  {{"observation": "...", "thoughts": "...", "action": "tool_call", \
"action_parameters": {{"tool": "retriever", "query": "bedroom count"}}}}
"""


# ── Image helpers ──────────────────────────────────────────────────────────────

def _img_to_b64(img: Image.Image, quality: int = 85) -> str:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def _image_block(img: Image.Image) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_img_to_b64(img)}"}}


# ── Memory log rendering ───────────────────────────────────────────────────────

def _render_history(history: list[dict], max_chars: int = MAX_HISTORY_CHARS) -> str:
    """Render accumulated observations as a memory log. Drops oldest entries when
    total text exceeds max_chars."""
    if not history:
        return ""

    lines: list[str] = []
    for e in history:
        lines.append(
            f"[Turn {e['turn']} | {e['env_label']} | step {e['step']}]\n"
            f"{e['observation']}\n"
            f"→ {e['action_text']}"
        )

    block = "\n\n".join(lines)
    while len(block) > max_chars and len(lines) > 1:
        lines.pop(0)
        block = "\n\n".join(lines)

    return block


# ── Prompt serialisation helper ───────────────────────────────────────────────

def _strip_images(messages: list) -> list:
    out = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, list):
            stripped = [
                {"type": "image_url", "image_url": {"url": "<image_omitted>"}}
                if b.get("type") == "image_url" else b
                for b in content
            ]
            out.append({**msg, "content": stripped})
        else:
            out.append(msg)
    return out


# ── Agent ──────────────────────────────────────────────────────────────────────

class InContextMemoryAgent(AgentBase):
    """
    VLM agent with in-prompt memory log.

    Design
    ──────
    • System prompt built once per session (requirements fixed).
    • Each act() injects the accumulated memory log into the user message.
    • Every response must contain observation, thoughts, action, action_parameters.
    • The observation field is stored as the memory entry for that turn.
    • Tools (retriever, sketchpad) are executed by the engine via on_tool_call().
    • API failures retry with exponential back-off; fallback to MoveAhead.
    """

    def __init__(self, cfg: AgentConfig):
        super().__init__(cfg)
        self._client: Optional[OpenAI] = None
        self._system_prompt: Optional[str] = None
        self._history: list[dict] = []
        self._turn: int = 0
        self._sketchpad:        Optional[Sketchpad] = Sketchpad() if cfg.use_sketchpad else None
        self._retriever:        Optional[Retriever] = Retriever() if cfg.use_retriever else None
        self._pending_retrieval: Optional[tuple[str, list]] = None  # (query, results)
        self.last_prompt:       Optional[list] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = make_client(self.cfg)   # --backend openai: OpenAI(base_url=api_base, api_key=api_key)
        return self._client

    def _recent_history(self) -> list[dict]:
        """History entries shown in the memory log: the cfg.max_history_turns most recent
        (all when None). The MAX_HISTORY_CHARS trim still applies on top."""
        n = self.cfg.max_history_turns
        if n is None:
            return self._history
        return self._history[-n:] if n > 0 else []

    # ── AgentBase interface ────────────────────────────────────────────────

    def reset(self, instance: dict) -> None:
        self._system_prompt    = None
        self._history          = []
        self._turn             = 0
        self.last_usage        = {}
        self.last_prompt       = None
        self._pending_retrieval = None
        if self._sketchpad:
            self._sketchpad.clear()
        if self._retriever:
            self._retriever.clear()

    def act(self, obs: dict) -> tuple[str, str | None, list | None]:
        self._turn += 1

        pending = getattr(self, "_pending_retrieval", None)   # consumed by _build_user_content; kept for a rebuilt prompt
        while True:
            self._pending_retrieval = pending
            system   = self._get_system_prompt(obs)
            content  = self._build_user_content(obs)
            messages = [
                {"role": "system", "content": system},
                {"role": "user",   "content": content},
            ]

            self.last_prompt = _strip_images(messages)
            try:
                raw_text = self._call_with_retry(messages)
                break
            except FatalAgentError as exc:
                # the history's character cap can exceed the model's context (the whole-log baseline): drop the oldest
                # entries until the prompt fits, instead of ending the session
                cap = getattr(self, "_ctx_cap", None) or self.cfg.max_history_chars or MAX_HISTORY_CHARS
                if "maximum context length" not in str(exc) or cap < 2000:
                    raise
                self._ctx_cap = int(cap * 0.85)
                print(f"    [prompt exceeds the context: history cap -> {self._ctx_cap} chars]")
        thoughts    = self._extract_field(raw_text, "thoughts")
        observation = self._extract_field(raw_text, "observation") or ""

        action_text = self._summarise_action(raw_text, obs)
        entry = {
            "turn":        self._turn,
            "env_label":   obs["env_label"],
            "step":        obs["steps_in_env"] + 1,
            "observation": observation,
            "action_text": action_text,
        }
        self._history.append(entry)

        if self._retriever:
            self._retriever.add(entry)

        return raw_text, thoughts, None

    def on_tool_call(self, action) -> dict:
        if action.tool == "retriever" and self._retriever:
            query   = action.parameters.get("query", "")
            results = self._retriever.query(query)
            self._pending_retrieval = (query, results)
            return {
                "query":   query,
                "results": [
                    {"turn": h["turn"], "env_label": h["env_label"], "observation": h["observation"]}
                    for h in results
                ],
            }
        if action.tool == "sketchpad" and self._sketchpad:
            ops = action.parameters.get("ops", [])
            self._sketchpad.apply_ops(ops)
            return {"applied_ops": len(ops)}
        return {"error": f"unknown tool: {action.tool}"}

    # ── System prompt (cached per session) ────────────────────────────────

    def _get_system_prompt(self, obs: dict) -> str:
        if self._system_prompt is not None:
            return self._system_prompt

        reqs  = obs["requirements"]
        block = "\n".join(f"  [{r['id']}] {r['text']}" for r in reqs)

        tool_sections = ""
        if self.cfg.use_sketchpad:
            tool_sections += SKETCHPAD_SECTION
        if self.cfg.use_retriever:
            tool_sections += RETRIEVER_SECTION
        tool_action_list = SKETCHPAD_TOOL_ACTION if (self.cfg.use_sketchpad or self.cfg.use_retriever) else ""

        tools_active = [n for n, on in [("sketchpad", self.cfg.use_sketchpad),
                                         ("retriever", self.cfg.use_retriever)] if on]
        if tools_active:
            tool_strategy_tip = (
                f"\n• Use tool_call to access your tools ({', '.join(tools_active)}) "
                "— each call costs one step."
            )
        else:
            tool_strategy_tip = ""

        self._system_prompt = SYSTEM_TEMPLATE.format(
            n_envs=obs["n_envs"],
            requirements_block=block,
            max_steps_per_env=obs["max_steps_per_env"],
            max_steps_per_session=obs["max_steps_per_session"],
            tool_action_list=tool_action_list,
            tool_sections=tool_sections,
            tool_strategy_tip=tool_strategy_tip,
        )
        return self._system_prompt

    # ── Per-turn user message ──────────────────────────────────────────────

    def _build_user_content(self, obs: dict) -> list:
        notices = []
        if obs["forced_switch"]:
            notices.append(
                "⚠ You were automatically advanced to this environment "
                "(previous env step budget exhausted)."
            )
        if obs["forced_submit"]:
            notices.append(
                "⚠ Session step budget almost exhausted — "
                "consider submitting your best answer."
            )

        header = (
            f"[Turn {obs['total_steps'] + 1} | "
            f"{obs['env_label']} ({obs['env_index'] + 1}/{obs['n_envs']}) | "
            f"Steps in env: {obs['steps_in_env']}/{obs['max_steps_per_env']} | "
            f"Total steps: {obs['total_steps']}/{obs['max_steps_per_session']}]"
        )
        if notices:
            header += "\n" + "\n".join(notices)

        step_history = obs.get("step_history", [])
        if step_history:
            last        = step_history[-1]
            last_action = last["parsed"]["action_detail"] or last["parsed"]["action_type"]
            last_ok     = last["execution"]["success"]
            last_msg    = last["execution"]["message"]
            if not last_ok:
                header += (
                    f"\n⚠ Last action ({last_action}) was BLOCKED: {last_msg}. "
                    "Try a different direction."
                )
            else:
                header += f"\n✓ Last action ({last_action}) succeeded."

        # Oscillation detection
        if len(step_history) >= 6:
            recent_cmds = [
                h["parsed"].get("action_detail", "")
                for h in step_history[-6:]
                if h["parsed"].get("action_type") == "NavigateAction"
            ]
            _OPPOSITES = {
                "MoveAhead": "MoveBack", "MoveBack": "MoveAhead",
                "MoveLeft": "MoveRight", "MoveRight": "MoveLeft",
            }
            if len(recent_cmds) >= 6 and all(
                recent_cmds[i] == _OPPOSITES.get(recent_cmds[i - 1], "")
                for i in range(1, len(recent_cmds))
            ):
                header += (
                    "\n⚠ You appear STUCK — alternating opposite directions. "
                    "Try RotateLeft/RotateRight to reorient, use the map, or switch environment."
                )

        # Retrieval results from previous tool_call → show, then clear
        if self._pending_retrieval:
            q, hits = self._pending_retrieval
            self._pending_retrieval = None
            if hits:
                lines = "\n".join(
                    f"[Turn {h['turn']} | {h['env_label']}] {h['observation']}"
                    for h in hits
                )
                header += f"\n\nRETRIEVAL RESULTS (query: \"{q}\")\n────\n{lines}\n────"

        # Memory log
        history_block = _render_history(self._recent_history(),
                                        getattr(self, "_ctx_cap", None) or self.cfg.max_history_chars or MAX_HISTORY_CHARS)
        if history_block:
            header += f"\n\nMEMORY LOG\n────\n{history_block}\n────"

        if self._sketchpad:
            content = self._sketchpad.read() or "(empty)"
            header += f"\n\nSKETCHPAD\n────\n{content}\n────"

        return [
            {"type": "text", "text": header + "\n\nImage 1 — Ego view:"},
            _image_block(obs["ego_image"]),
            {"type": "text", "text": "Image 2 — Map:"},
            _image_block(obs["map_image"]),
            {"type": "text", "text": "What is your next action?"},
        ]

    # ── API call ───────────────────────────────────────────────────────────

    def _call_with_retry(self, messages: list) -> str:
        last_err = None
        for attempt in range(self.cfg.max_retries):
            try:
                extra = {}
                if self.cfg.max_tokens is not None:
                    extra["max_tokens"] = self.cfg.max_tokens
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                    temperature=self.cfg.temperature,
                    timeout=self.cfg.timeout_seconds,
                    **extra,
                )
                text = resp.choices[0].message.content or ""
                self.last_usage = {
                    "input_tokens":  getattr(resp.usage, "prompt_tokens",     0),
                    "output_tokens": getattr(resp.usage, "completion_tokens", 0),
                    "finish_reason": resp.choices[0].finish_reason,
                }
                return text
            except Exception as exc:
                if non_retryable(exc):  # the server rejected the request: every retry would fail the same way
                    print(f"    [FATAL API error, not retried: HTTP {exc.status_code}: {exc}]")
                    raise FatalAgentError(f"HTTP {exc.status_code}: {exc}") from exc
                last_err = exc
                wait = 2 ** attempt
                print(f"    [API error attempt {attempt + 1}/{self.cfg.max_retries}: {exc} — "
                      f"retrying in {wait}s]")
                time.sleep(wait)

        print(f"    [All retries exhausted: {last_err} — falling back to MoveAhead]")
        self.last_usage = {}
        return (
            '{"observation": "", "thoughts": "API failed, moving ahead.", '
            '"action": "navigate", "action_parameters": {"command": "MoveAhead"}}'
        )

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_field(text: str, field: str) -> str | None:
        pattern = rf'"{re.escape(field)}"\s*:\s*"((?:[^"\\]|\\.)*)"'
        m = re.search(pattern, text, re.DOTALL)
        if m:
            try:
                return json.loads(f'"{m.group(1)}"')
            except json.JSONDecodeError:
                return m.group(1)
        return None

    @staticmethod
    def _summarise_action(raw_text: str, obs: dict) -> str:
        try:
            data = first_json_object(raw_text)  # the same object parse_action acts on
            if data is not None:
                action = data.get("action", "?")
                params = data.get("action_parameters", {})
                if not isinstance(params, dict):
                    params = {}
                if action in ("rotate", "move", "turn", "look"):  # navigate synonyms, as parse_action reads them
                    parsed, _ = parse_action(raw_text)
                    if isinstance(parsed, NavigateAction):
                        return f"navigate → {parsed.command}"
                if action == "navigate":
                    return f"navigate → {params.get('command', '?')}"
                if action == "switch_env":
                    return f"switch_env → {params.get('target', '?')}"
                if action == "submit":
                    return f"submit → {params.get('chosen_env', '?')}"
                if action == "tool_call":
                    tool = params.get("tool", "?")
                    if tool == "retriever":
                        return f"tool_call → retriever(\"{params.get('query', '')[:40]}\")"
                    return f"tool_call → {tool}"
                return action
        except (json.JSONDecodeError, AttributeError):
            pass
        history = obs.get("step_history", [])
        if history:
            last = history[-1]
            return last["parsed"].get("action_detail") or last["parsed"].get("action_type", "?")
        return "?"
