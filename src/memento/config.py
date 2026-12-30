"""Configuration dataclasses for MeMento."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
# One backbone per process. MEMENTO_BACKBONE picks it (default: the paper's Qwen3.8-27B); MEMENTO_TAG keeps a second
# backbone's caches and results apart (work/memento<TAG>, results/memento_*<TAG>; empty for the default backbone).
BACKBONE = os.environ.get("MEMENTO_BACKBONE") or "Qwen/Qwen3.8-27B"
TAG = os.environ.get("MEMENTO_TAG", "")
HF_HUB_CACHE = os.environ.get("HF_HUB_CACHE") or str(Path.home() / ".cache" / "huggingface" / "hub")
# large intermediate files (step-token caches, probe states, keyword caches): put them on fast local disk via MEMENTO_WORK
MEMENTO_WORK = Path(os.environ.get("MEMENTO_WORK") or REPO_ROOT / "work" / f"memento{TAG}")
FEATURE_ROOT = MEMENTO_WORK / "features"   # per-session step-token caches
LABEL_CLASSES = ("irrelevant", "unknown", "negative", "positive")   # index = class id; later = higher priority
ANSWERS = ("yes", "no", "unknown")


@dataclass
class EncoderConfig:
    backbone: str = BACKBONE
    hidden: int = 5120                 # backbone input-embedding width (filled from the model when loaded)
    ego_pool: tuple[int, int] = (4, 5)  # (rows, cols) adaptive pooling of the ego image's merged ViT tokens (15x20 -> 20)
    map_pool: tuple[int, int] = (3, 3)  # map image (15x15 -> 9)
    text_tokens: int = 24              # unpooled input-embedding rows per step: observation first, then action/thoughts (masked)
    image_dtype: str = "float16"       # cache dtype
    max_keywords: int = 48             # preference keyword tokens kept per instance

    @property
    def tokens_per_step(self) -> int:
        return self.ego_pool[0] * self.ego_pool[1] + self.map_pool[0] * self.map_pool[1] + self.text_tokens


@dataclass
class CompressorConfig:
    d_in: int = 5120                   # step/preference token width (backbone embedding space)
    d_model: int = 1024
    n_heads: int = 8
    n_self_layers: int = 2
    tokens_per_env: int = 128          # M learned queries = memory tokens per environment
    max_steps_per_env: int = 64        # step-index embedding table (steps beyond are clamped)
    max_envs: int = 24                 # env-index embedding table
    max_step_tokens: int = 64          # within-step token-slot embedding (ego cells, map cells, text)
    dropout: float = 0.1
    use_keywords: bool = True          # False = MeMento-P (preference from raw requirement text)
    use_images: bool = True            # False = MeMento-T (text tokens only)
    group_by_env: bool = True          # False = MeMento-U (one compression over all envs)
    n_classes: int = 4                 # relevance head (training only)
    adapter_norm_target: float | None = None  # output RMS to match (filled from the embedding table at init)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CompressorConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Stage1Config:
    epochs: int = 8
    batch_envs: int = 64               # environment groups per batch
    lr: float = 3e-4
    weight_decay: float = 0.01
    lambda_attn: float = 0.5
    class_weights: tuple[float, ...] = (2.0, 0.5, 2.0, 2.0)   # (irrelevant, unknown, negative, positive): 'unknown' dominates after the first-sighting rule
    grad_clip: float = 1.0
    seed: int = 17
    val_fraction: float = 0.1


@dataclass
class Stage2Config:
    epochs: int = 2
    batch_size: int = 8
    lr: float = 1e-4
    lr_backbone_adapter: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    seed: int = 17
    max_envs_per_example: int = 20
    max_qa_per_prefix: int = 6
    lambda_relevance: float = 0.1      # keep the Stage-1 head alive during alignment
    gradient_checkpointing: bool = True
    eval_every: int = 500
    save_every: int = 500


@dataclass
class MementoConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    compressor: CompressorConfig = field(default_factory=CompressorConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MementoConfig":
        enc, comp = EncoderConfig(**d.get("encoder", {})), CompressorConfig.from_dict(d.get("compressor", {}))
        s1 = Stage1Config(**{k: (tuple(v) if k == "class_weights" else v) for k, v in d.get("stage1", {}).items()})
        s2 = Stage2Config(**d.get("stage2", {}))
        enc.ego_pool, enc.map_pool = tuple(enc.ego_pool), tuple(enc.map_pool)
        return cls(encoder=enc, compressor=comp, stage1=s1, stage2=s2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "MementoConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
