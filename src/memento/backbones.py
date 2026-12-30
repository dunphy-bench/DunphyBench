"""What the MeMento code needs to know about each frozen backbone (MEMENTO_BACKBONE, default the paper's Qwen3.8-27B).

  family     how vision features are computed and how the HF language model is called
  lm_class   transformers class of the full model (Stage-2 training, house readings)
  placeholder  a token the chat template never produces, standing for one soft token in training-side prompts
  end_token  end-of-turn token
  embed_scale  the model's input embeddings are table rows x this (Gemma: sqrt(hidden)); soft tokens live in that space
  logit_softcap  final-logit soft cap applied by the model's forward (Gemma), applied by hand where code calls lm_head directly

The paper's Qwen3.8-27B keeps the release code paths unchanged (family "qwen3_5"); the others take the generic paths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import BACKBONE


@dataclass(frozen=True)
class Spec:
    family: str
    lm_class: str
    placeholder: str
    end_token: str
    gemma_embed_scale: bool = False
    logit_softcap: float | None = None


SPECS = {
    "Qwen/Qwen3.8-27B": Spec("qwen3_5", "Qwen3_5ForConditionalGeneration", "<|fim_middle|>", "<|im_end|>"),
    "Qwen/Qwen3-VL-8B-Instruct": Spec("qwen3_vl", "Qwen3VLForConditionalGeneration", "<|fim_middle|>", "<|im_end|>"),
    "google/gemma-4-26B-A4B-it": Spec("gemma4", "Gemma4ForConditionalGeneration", "<unused0>", "<turn|>",
                                      gemma_embed_scale=True, logit_softcap=30.0),
}


def spec(name: str = BACKBONE) -> Spec:
    if name not in SPECS:
        raise KeyError(f"no MeMento backbone spec for {name!r}; known: {list(SPECS)}")
    return SPECS[name]


def embed_scale(hidden: int, name: str = BACKBONE) -> float:
    return math.sqrt(hidden) if spec(name).gemma_embed_scale else 1.0


def probe_layers(n_layers: int) -> tuple[int, ...]:
    """Hidden-state indices read by the house reading: a quarter, half, three quarters and all of the depth
    (Qwen3.8-27B, 64 layers: 16, 32, 48, 64 as in the paper; index 0 is the embedding output)."""
    return tuple(round(n_layers * k / 4) for k in (1, 2, 3, 4))


def lm_class(name: str = BACKBONE):
    import transformers
    return getattr(transformers, spec(name).lm_class)


def text_config(config):
    return getattr(config, "text_config", config)


def prepare_tokenizer(tok, name: str = BACKBONE):
    """Make the placeholder one token. Gemma's tokenizer splits "<unused0>" into pieces until it is registered as a special
    token (it keeps its id; the vocabulary does not grow). A no-op for the Qwen tokenizers."""
    ph = spec(name).placeholder
    if len(tok.encode(ph, add_special_tokens=False)) != 1:
        tok.add_special_tokens({"additional_special_tokens": [ph]})
    ids = tok.encode(ph, add_special_tokens=False)
    assert len(ids) == 1, f"placeholder {ph!r} still tokenizes to {ids}"
    return tok
