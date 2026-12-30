"""Prompt pieces shared by Stage-2 training, the inference service and the MeMento agent, so the frozen LM sees
the memory in exactly the format it was aligned on."""
from __future__ import annotations

from evaluation.agents.in_context_memory_agent import SYSTEM_TEMPLATE  # noqa: E402

from .backbones import spec as _spec
# a token the chat template never produces (Qwen: the reserved FIM token <|fim_middle|>; Gemma 4: <unused0>)
PLACEHOLDER_TOKEN = _spec().placeholder
MEMORY_LOG_SENTENCE = ("A MEMORY LOG of your past observations is shown above the images each turn.  "
                       "Use it to track what you have already seen across environments.")
MEMENTO_NOTE = ("A compressed MEMORY of what you observed earlier in this session is shown above the images each turn: "
                "one block of learned memory tokens per visited environment, in visit order, each introduced by its "
                "label (e.g. \"Env A:\").  Use it to recall what you saw in each environment and to compare them.")
MEMORY_HEADER = "MEMORY (compressed, one block per visited environment, in visit order):"
QA_INSTRUCTION = "Answer with exactly one word: yes, no or unknown."


def system_prompt(requirements: list[dict], n_envs: int, max_steps_per_env: int = 60, max_steps_per_session: int = 1200) -> str:
    block = "\n".join(f"  [{r.get('id', '')}] {r.get('text', '')}" for r in requirements)
    prompt = SYSTEM_TEMPLATE.format(n_envs=n_envs, requirements_block=block, max_steps_per_env=max_steps_per_env,
                                    max_steps_per_session=max_steps_per_session, tool_action_list="", tool_sections="",
                                    tool_strategy_tip="")
    assert MEMORY_LOG_SENTENCE in prompt, "SYSTEM_TEMPLATE changed; update MEMORY_LOG_SENTENCE"
    return prompt.replace(MEMORY_LOG_SENTENCE, MEMENTO_NOTE)


def env_block_label(env_label: str) -> str:
    return f"\n{env_label}:"


def memory_text_with_placeholders(env_labels: list[str], tokens_per_env: int) -> str:
    """The memory section as text, each block being `tokens_per_env` placeholder tokens (training-side rendering)."""
    return MEMORY_HEADER + "".join(env_block_label(e) + PLACEHOLDER_TOKEN * tokens_per_env for e in env_labels) + "\n"


def qa_user_text(env_labels: list[str], tokens_per_env: int, question: str) -> str:
    return memory_text_with_placeholders(env_labels, tokens_per_env) + f"\nQUESTION\n────\n{question}\n{QA_INSTRUCTION}"


QA_SYSTEM = """You are an embodied agent that explored several candidate houses for a home buyer with these requirements:
{block}

You will be asked a question about what you observed in one of those houses, using only the memory shown in the message.
Answer with exactly one word: yes, no or unknown (unknown = you never looked at the place or object the question is about)."""


def qa_system_prompt(requirements: list[dict]) -> str:
    """Neutral question-answering system prompt (Stage-2 training uses it for half of the examples; the probing
    evaluation uses it for every memory method, so none is penalised by the agents' action-format instructions)."""
    return QA_SYSTEM.format(block="\n".join(f"  [{r.get('id', '')}] {r.get('text', '')}" for r in requirements))
