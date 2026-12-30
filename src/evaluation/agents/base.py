"""
AgentBase: abstract base class for all embodied eval agents.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AgentConfig:
    # Model / API
    model:    str   = "Qwen/Qwen3-VL-8B-Instruct"
    api_base: str   = "http://localhost:8001/v1"
    api_key:  str   = "EMPTY"
    backend:  str   = "openai"          # engine/llm_client.py: openai | bedrock_openai | anthropic_bedrock
    reasoning_effort: Optional[str] = None  # API backends; None = the lowest the API accepts, "default" = the API's own
    aws_region:   Optional[str] = None      # Bedrock backends

    # Behaviour
    view_mode:        str   = "RGB"
    temperature:      float = 0.0
    max_tokens:       Optional[int] = None  # None → omit from API call (model generates to EOS/context limit)
    timeout_seconds:  float = 120.0
    max_retries:      int   = 3

    # Memory type for memory-augmented agents
    memory_type: str = "text"   # "text" | "multimodal"
    max_history_turns: Optional[int] = None  # memory log keeps the N most recent turns; None = no cap, 0 = no log
    max_history_chars: Optional[int] = None  # memory log character cap; None = MAX_HISTORY_CHARS (4,000)
    max_history_images: int = 10  # multimodal memory: thumbnails of the N most recent logged turns (0 = none)

    # Tool flags
    use_sketchpad:   bool = False  # persistent cross-turn text workspace
    use_retriever:   bool = False  # embedding search over observation history

    # Extra kwargs forwarded to model wrappers
    extra: dict = field(default_factory=dict)


class AgentBase(ABC):
    """
    Subclass this to implement a new agent variant.

    Engine contract
    ───────────────
    • reset(instance)  — called once at the start of each session.
    • act(obs)         — called every step; must return (raw_text, thoughts, None).
    • last_usage       — dict with optional keys: input_tokens, output_tokens,
                         finish_reason.  The session logger merges this into each turn.
    Optional hooks
    ──────────────
    • on_tool_call(action)
    • on_env_switch(from_idx, to_idx)
    • on_session_end(result)
    """

    def __init__(self, cfg: AgentConfig):
        self.cfg        = cfg
        self.last_usage: dict = {}

    @abstractmethod
    def reset(self, instance: dict) -> None:
        """
        Initialise any per-session state (conversation history, memory store, etc.).
        `instance` is the full benchmark instance dict including requirements.
        """

    @abstractmethod
    def act(self, obs: dict) -> tuple[str, str | None, list | None]:
        """
        Decide the next action given an observation.

        Parameters
        ----------
        obs : dict
            See EvalSession._build_obs() for full schema.

        Returns
        -------
        raw_text : str
            The full text produced by the agent (should contain a JSON action).
        thoughts : str | None
            Extracted chain-of-thought text (may be None).
        _ : None
            Reserved; always None.
        """

    def on_tool_call(self, action) -> dict:
        """
        Called by the engine when the agent issues a tool_call action.
        Subclasses override this to handle retriever / sketchpad operations.
        Returns a result dict that is logged in the turn record.
        """
        return {}

    def on_env_switch(self, from_idx: int, to_idx: int) -> None:
        """Called by the engine after switching to a new environment."""

    def on_session_end(self, result: dict) -> None:
        """Called once when the session terminates."""
