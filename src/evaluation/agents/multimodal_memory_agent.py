"""
MultimodalMemoryAgent: extends InContextMemoryAgent with visual memory.

Each history entry stores a compressed ego-image thumbnail alongside the text
observation.  The memory log shown in the prompt interleaves thumbnails with
text entries.

Thumbnail spec: 128×96 px JPEG at quality=60 (~3 KB each).
At most AgentConfig.max_history_images thumbnails (default MAX_STORED_IMAGES = 10, run_eval
--max-history-images) are retained; oldest are dropped first (independent of the text-history
MAX_HISTORY_CHARS trim).
"""
from __future__ import annotations

import base64
import io

from PIL import Image

from evaluation.agents.in_context_memory_agent import (
    InContextMemoryAgent,
    MAX_HISTORY_CHARS,
    _image_block,
)
from evaluation.agents.base import AgentConfig

_THUMB_W = 128
_THUMB_H = 96
_THUMB_QUALITY = 60
MAX_STORED_IMAGES = 10


def _make_thumbnail(img: Image.Image) -> str:
    """Return a base64-encoded JPEG thumbnail string."""
    thumb = img.convert("RGB").resize((_THUMB_W, _THUMB_H), Image.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=_THUMB_QUALITY)
    return base64.b64encode(buf.getvalue()).decode()


def _thumb_image_block(b64: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def _render_multimodal_history(
    history: list[dict], max_chars: int = MAX_HISTORY_CHARS, max_images: int = MAX_STORED_IMAGES
) -> list:
    """
    Render history as a list of content blocks (text + images interleaved).
    Text entries are trimmed oldest-first when total text exceeds max_chars.
    Images are dropped independently when count exceeds max_images (AgentConfig.max_history_images).
    """
    if not history:
        return []

    # Drop oldest images beyond the cap
    image_indices = [i for i, e in enumerate(history) if e.get("thumbnail")]
    if len(image_indices) > max_images:
        drop = set(image_indices[: len(image_indices) - max_images])
        for i in drop:
            history[i] = {**history[i], "thumbnail": None}

    entries    = list(history)
    text_lines = [
        f"[Turn {e['turn']} | {e['env_label']} | step {e['step']}]\n"
        f"{e['observation']}\n"
        f"→ {e['action_text']}"
        for e in entries
    ]

    # Trim oldest text entries when over budget
    while sum(len(t) for t in text_lines) > max_chars and len(text_lines) > 1:
        text_lines.pop(0)
        entries = entries[1:]

    blocks: list = []
    for entry, text in zip(entries, text_lines):
        if entry.get("thumbnail"):
            blocks.append(_thumb_image_block(entry["thumbnail"]))
        blocks.append({"type": "text", "text": text})

    return blocks


class MultimodalMemoryAgent(InContextMemoryAgent):
    """In-context memory agent that retains ego-image thumbnails in the memory log."""

    def __init__(self, cfg: AgentConfig):
        super().__init__(cfg)

    def act(self, obs: dict) -> tuple[str, str | None, list | None]:
        self._turn += 1

        system   = self._get_system_prompt(obs)
        content  = self._build_user_content(obs)
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": content},
        ]

        self.last_prompt = self._strip_images(messages)
        raw_text    = self._call_with_retry(messages)
        thoughts    = self._extract_field(raw_text, "thoughts")
        observation = self._extract_field(raw_text, "observation") or ""

        action_text = self._summarise_action(raw_text, obs)
        thumbnail   = _make_thumbnail(obs["ego_image"])

        entry = {
            "turn":        self._turn,
            "env_label":   obs["env_label"],
            "step":        obs["steps_in_env"] + 1,
            "observation": observation,
            "action_text": action_text,
            "thumbnail":   thumbnail,
        }
        self._history.append(entry)

        if self._retriever:
            self._retriever.add(entry)

        return raw_text, thoughts, None

    def _build_user_content(self, obs: dict) -> list:
        """Override to inject multimodal memory log blocks instead of plain text."""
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

        content: list = [{"type": "text", "text": header}]

        # Multimodal memory log
        history_blocks = _render_multimodal_history(self._recent_history(),
                                                    self.cfg.max_history_chars or MAX_HISTORY_CHARS,
                                                    self.cfg.max_history_images)
        if history_blocks:
            content.append({"type": "text", "text": "\nMEMORY LOG\n────"})
            content.extend(history_blocks)
            content.append({"type": "text", "text": "────"})

        if self._sketchpad:
            pad_content = self._sketchpad.read() or "(empty)"
            content.append({
                "type": "text",
                "text": f"\nSKETCHPAD\n────\n{pad_content}\n────",
            })

        content += [
            {"type": "text", "text": "\nImage 1 — Ego view:"},
            _image_block(obs["ego_image"]),
            {"type": "text", "text": "Image 2 — Map:"},
            _image_block(obs["map_image"]),
            {"type": "text", "text": "What is your next action?"},
        ]
        return content

    @staticmethod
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
