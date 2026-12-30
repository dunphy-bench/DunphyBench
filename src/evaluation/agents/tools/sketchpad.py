"""
Sketchpad: persistent mutable text workspace that survives across all turns in a session.

The agent writes to it via a tool_call action:
  {"observation": "...", "thoughts": "...", "action": "tool_call",
   "action_parameters": {"tool": "sketchpad", "ops": [{"op": "append", "content": "..."}]}}

Supported ops: "append", "write" (replace all), "clear".
When content exceeds max_chars, oldest lines are dropped to stay within the limit.
"""
from __future__ import annotations

MAX_SKETCHPAD_CHARS = 1_500


class Sketchpad:
    def __init__(self, max_chars: int = MAX_SKETCHPAD_CHARS) -> None:
        self._content:  str = ""
        self._max_chars: int = max_chars

    def apply_ops(self, ops: list[dict]) -> None:
        for op in ops:
            kind    = op.get("op", "")
            content = op.get("content", "")
            if kind == "write":
                self._content = content
            elif kind == "append":
                self._content = (self._content + "\n" + content).strip() if self._content else content
            elif kind == "clear":
                self._content = ""
            self._trim()

    def read(self) -> str:
        return self._content

    def is_empty(self) -> bool:
        return not self._content.strip()

    def clear(self) -> None:
        self._content = ""

    # ── Internal ───────────────────────────────────────────────────────────

    def _trim(self) -> None:
        """Drop oldest lines until content is within max_chars."""
        if not self._max_chars or len(self._content) <= self._max_chars:
            return
        lines = self._content.split("\n")
        while len("\n".join(lines)) > self._max_chars and len(lines) > 1:
            lines.pop(0)
        self._content = "\n".join(lines)
