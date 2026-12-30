"""
Action definitions and parser for the embodied eval loop.

Every model response is expected in the unified format:
  {
    "observation":       "<what the agent currently perceives>",
    "thoughts":          "<chain-of-thought reasoning>",
    "action":            "navigate | switch_env | submit | tool_call",
    "action_parameters": { ... }
  }
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from typing import Union

NAVIGATE_COMMANDS = {
    "MoveAhead", "MoveBack", "MoveLeft", "MoveRight",
    "RotateLeft", "RotateRight", "LookUp", "LookDown",
}

_CMD_NORM: dict[str, str] = {
    re.sub(r'[\s_]', '', c).lower(): c for c in NAVIGATE_COMMANDS
}

# Action names that mean "navigate" when they come with a valid command,
# e.g. {"action": "rotate", "action_parameters": {"command": "RotateRight"}}.
_NAVIGATE_VERBS = {"rotate", "move", "turn", "look"}

_DECODER = json.JSONDecoder()


def first_json_object(text: str) -> dict | None:
    """The first complete JSON object in text, ignoring anything after it (e.g. a repeated
    copy of the action, or prose with braces), or None if no object decodes."""
    for m in re.finditer(r"\{", text or ""):
        try:
            obj, _ = _DECODER.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


@dataclass
class NavigateAction:
    command: str  # must be in NAVIGATE_COMMANDS


@dataclass
class SwitchEnvAction:
    target: Union[int, str]  # "next" | "prev" | 0-based int index


@dataclass
class SubmitAction:
    chosen_env_label: str  # e.g. "Env B"


@dataclass
class ToolCallAction:
    tool: str                               # "retriever" | "sketchpad"
    parameters: dict = field(default_factory=dict)


Action = Union[NavigateAction, SwitchEnvAction, SubmitAction, ToolCallAction]


def parse_action(text: str) -> tuple[Action | None, str | None]:
    """
    Parse model output → (Action, error_msg).

    Expects the unified format with "action" and "action_parameters" fields.
    Returns (None, error_msg) on failure.
    """
    text = text.strip()

    obj = first_json_object(text)
    if obj is None:
        if "{" not in text:
            return None, f"No JSON found in: {text[:300]}"
        try:  # report why the first candidate object failed to decode
            _DECODER.raw_decode(text, text.index("{"))
        except json.JSONDecodeError as e:
            return None, f"JSON parse error ({e}): {text[:300]}"
        return None, f"No JSON object found in: {text[:300]}"

    action_type = re.sub(r'[\s_]', '', str(obj.get("action", ""))).lower()
    params = obj.get("action_parameters", {})
    if not isinstance(params, dict):
        params = {}

    # Some local VLM generations put the navigation command directly in
    # "action" instead of using action="navigate" plus action_parameters.
    if action_type in _CMD_NORM:
        return NavigateAction(command=_CMD_NORM[action_type]), None

    if action_type in _NAVIGATE_VERBS:
        cmd = _CMD_NORM.get(re.sub(r'[\s_]', '', str(params.get("command", ""))).lower())
        if cmd is not None:
            return NavigateAction(command=cmd), None

    if action_type == "navigate":
        raw_cmd = str(params.get("command", "")).strip()
        key = re.sub(r'[\s_]', '', raw_cmd).lower()
        cmd = _CMD_NORM.get(key)
        if cmd is None:
            return None, (
                f"Unknown navigate command: {raw_cmd!r}. "
                f"Valid: {sorted(NAVIGATE_COMMANDS)}"
            )
        return NavigateAction(command=cmd), None

    elif action_type == "switchenv":
        target = params.get("target", "next")
        if isinstance(target, int):
            return SwitchEnvAction(target=target), None
        if isinstance(target, str) and target.strip().lower() in ("next", "prev"):
            return SwitchEnvAction(target=target.strip().lower()), None
        try:
            return SwitchEnvAction(target=int(target)), None
        except (ValueError, TypeError):
            return None, (
                f"Invalid switch_env target: {target!r}. "
                "Use 'next', 'prev', or an integer index."
            )

    elif action_type == "submit":
        label = str(params.get("chosen_env", "")).strip()
        if not label:
            return None, "submit action missing 'chosen_env' in action_parameters."
        return SubmitAction(chosen_env_label=label), None

    elif action_type == "toolcall":
        tool = re.sub(r'[\s_]', '', str(params.get("tool", ""))).lower()
        if not tool:
            return None, "tool_call action missing 'tool' in action_parameters."
        return ToolCallAction(tool=tool, parameters=params), None

    else:
        return None, (
            f"Unknown action type: {action_type!r}. "
            "Use navigate | switch_env | submit | tool_call."
        )


def _selftest() -> None:
    cases = [
        (
            '{"observation":"x","thoughts":"y","action":"navigate","action_parameters":{"command":"RotateRight"}}',
            "RotateRight",
        ),
        (
            '{"observation":"x","thoughts":"y","action":"navigate","action_parameters":{"command":"rotate_right"}}',
            "RotateRight",
        ),
        (
            '{"observation":"x","thoughts":"y","action":"rotateright","action_parameters":{}}',
            "RotateRight",
        ),
        (
            '{"observation":"x","thoughts":"y","action":"switch_env","action_parameters":{"target":"next"}}',
            "next",
        ),
        (
            '{"observation":"x","thoughts":"y","action":"submit","action_parameters":{"chosen_env":"Env B"}}',
            "Env B",
        ),
        (
            '{"observation":"x","thoughts":"y","action":"tool_call","action_parameters":{"tool":"retriever","query":"bedroom"}}',
            "retriever",
        ),
        (
            '{"observation":"x","thoughts":"y","action":"tool_call","action_parameters":{"tool":"sketchpad","ops":[]}}',
            "sketchpad",
        ),
    ]
    cases += [
        (  # a valid action followed by a repeat of itself
            '{"action":"navigate","action_parameters":{"command":"MoveAhead"}}\n{"action":"navigate","action_parameters":{"command":"MoveAhead"}}',
            "MoveAhead",
        ),
        (
            '{"observation":"x","thoughts":"y","action":"rotate","action_parameters":{"command":"RotateRight"}}',
            "RotateRight",
        ),
        (  # prose with braces before the action
            'I think {maybe} this: {"action":"submit","action_parameters":{"chosen_env":"Env C"}}',
            "Env C",
        ),
    ]
    for text, expected in cases:
        action, err = parse_action(text)
        assert action is not None, f"FAIL {text!r}: {err}"
        got = (
            action.command          if isinstance(action, NavigateAction)  else
            action.target           if isinstance(action, SwitchEnvAction) else
            action.chosen_env_label if isinstance(action, SubmitAction)    else
            action.tool             if isinstance(action, ToolCallAction)   else "?"
        )
        assert str(got) == expected, f"FAIL {text!r}: got {got!r}, want {expected!r}"
    print(f"All {len(cases)} parser tests passed.")
