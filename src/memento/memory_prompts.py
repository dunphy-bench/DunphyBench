"""Prompt pieces of MeMento (soft verdict records), shared by training, the probe, the inference service and the agent, so the
frozen LM sees the soft tokens in exactly the layout they were trained in.

Per visited environment (text labels, soft verdict tokens):
    Env K (12 steps): r01 <t> r02 <t> ... r07 <t> [seen <t>]
"""
from __future__ import annotations

from .prompts import PLACEHOLDER_TOKEN, system_prompt as _base_system_prompt

SR_NOTE = ("A compressed MEMORY of the houses you already visited is shown above the images each turn: one record per visited "
           "environment with its label and step count, holding for every requirement id one learned memory token that encodes "
           "the verdict for that requirement in that house (confirmed / excluded / doubtful / unchecked). Read these tokens as you "
           "would read the words; use them to compare the houses.")
SR_HEADER = ("MEMORY — one record per environment you already visited, compressed from your own observations against the "
             "requirements. Each requirement id is followed by its memory token, which reads as its verdict in that house.")
SR_LEGEND = ("Legend: 'excluded' = disproved by the map or an exceeded count (reliable): that house cannot be the answer. "
             "'doubtful' = looked different or not found; perception of materials, colours and small objects is often wrong, so a "
             "doubtful requirement does NOT disqualify a house. 'unchecked' = not looked at yet. Choose the house with the most "
             "confirmed requirements and none excluded; among equals, the fewest doubtful.")
SR_WRITE_INSTRUCTION = ("Write out the memory record of {env} in words: for each requirement id its verdict (confirmed / excluded / "
                        "doubtful / unchecked) with the evidence note in parentheses, then what was seen.")
VERDICT_TEXT = {0: "unchecked", 1: "confirmed", 2: "excluded", 3: "doubtful"}   # oracle code -> verdict word (each one token with a space)


SR_NOTE_TEXT = ("A compact MEMORY of the houses you already visited is shown above the images each turn: one record per visited "
                "environment with its label and step count, giving for every requirement id its verdict in that house (confirmed / "
                "excluded / doubtful / unchecked). Use it to compare the houses.")
SR_HEADER_TEXT = ("MEMORY — one record per environment you already visited, compressed from your own observations against the "
                  "requirements. Each requirement id is followed by its verdict in that house.")


def sr_system_prompt(requirements: list[dict], n_envs: int, max_steps_per_env: int = 60, max_steps_per_session: int = 1200,
                     text: bool = False) -> str:
    base = _base_system_prompt(requirements, n_envs, max_steps_per_env, max_steps_per_session)
    from .prompts import MEMENTO_NOTE
    assert MEMENTO_NOTE in base
    return base.replace(MEMENTO_NOTE, SR_NOTE_TEXT if text else SR_NOTE)


def sr_env_label(env: str, n_steps: int) -> str:
    return f"\n{env} ({n_steps} step{'s' if n_steps != 1 else ''}): "


def sr_env_text(env: str, n_steps: int, req_ids: list[str], tokens_per_slot: int = 1, seen: bool = True) -> str:
    """Training-side rendering: placeholders stand for the soft tokens (slots in order: requirements, then 'seen')."""
    ph = PLACEHOLDER_TOKEN * tokens_per_slot
    return sr_env_label(env, n_steps) + " ".join(f"{rid} {ph}" for rid in req_ids) + (f" seen {ph}" if seen else "")


def sr_env_parts(env: str, n_steps: int, req_ids: list[str], seen: bool = True) -> list[str]:
    """Inference-side rendering: the text pieces between which the soft tokens of the slots are spliced
    (len = number of slots + 1; piece i precedes slot i).  Must tokenise like sr_env_text."""
    parts = [sr_env_label(env, n_steps) + f"{req_ids[0]} "]
    for rid in req_ids[1:]:
        parts.append(f" {rid} ")
    if seen:
        parts.append(" seen ")
    parts.append("")
    return parts


def sr_memory_text(envs: list[tuple[str, int]], req_ids: list[str], tokens_per_slot: int = 1, legend: bool = True, seen: bool = True) -> str:
    out = SR_HEADER + ("\n" + SR_LEGEND if legend else "") + "\n"
    out += "".join(sr_env_text(e, n, req_ids, tokens_per_slot, seen) for e, n in envs)
    return out + "\n"
