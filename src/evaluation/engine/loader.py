"""
Benchmark data loading and environment pool construction.
"""
from __future__ import annotations
import gzip
import json
import random
from functools import cache
from pathlib import Path

# The DunphyBench eval package (instances/ + houses/), or a plain folder of {subset}_{track}.json files such as
# data/train, whose houses then come from ProcTHOR-10K through prior.
DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "eval"
if not (DATA_DIR / "instances").is_dir():
    DATA_DIR = DATA_DIR.parent / "test"


def set_data_dir(path: str | Path) -> None:
    global DATA_DIR
    DATA_DIR = Path(path)
    _package_houses.cache_clear()


def instances_dir() -> Path:
    return DATA_DIR / "instances" if (DATA_DIR / "instances").is_dir() else DATA_DIR


@cache
def _package_houses() -> dict[tuple[str, int], bytes]:
    with open(DATA_DIR / "houses" / "manifest.jsonl") as f:
        keys = [(m["split"], m["house_index"]) for m in map(json.loads, f)]
    with gzip.open(DATA_DIR / "houses" / "procthor10k_train_subset.jsonl.gz", "rb") as f:
        return dict(zip(keys, f))


@cache
def _procthor():
    import prior
    return prior.load_dataset("procthor-10k")


def get_house(split: str, house_index: int):
    if (DATA_DIR / "houses").is_dir():
        return json.loads(_package_houses()[(split, house_index)])
    return getattr(_procthor(), split)[house_index]


def load_instances(subset: str, track: str) -> list[dict]:
    path = instances_dir() / f"{subset}_{track}.json"
    with open(path) as f:
        instances = json.load(f)
    print(f"Loaded {len(instances)} instances from {path.name}")
    return instances


def build_env_pool(instance: dict, tier: str, shuffle: bool = True) -> list[dict]:
    """
    Return the env pool for one instance:
      - 1 golden environment
      - all distractors whose distractor_tier == tier

    Optionally shuffle the order (to blind the agent to position).
    """
    envs = instance["environments"]
    pool = [e for e in envs if e["is_golden"] or e.get("distractor_tier") == tier]
    if shuffle:
        random.shuffle(pool)
    return pool


def available_subsets() -> list[str]:
    return sorted({p.stem.rsplit("_", 1)[0] for p in instances_dir().glob("*_explicit.json")})
