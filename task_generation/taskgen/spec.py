"""
Task spec: the JSON file that describes one benchmark design (see configs/ and README.md).

Paths in a spec are relative to the task_generation folder unless absolute. Missing keys take DEFAULTS.

  name, description        free text; the output folder's README repeats them
  dataset                  revision, split, n_load (houses read), features (the stage-1 feature cache)
  N                        list of per-category targets (7N explicit requirements, up to 7N implicit)
  M                        distractors per tier generated (the largest pool: 1 golden + 3M houses per
                           instance, M+1 per evaluation session)
  derive_M                 smaller M, derived as nested subsets of the M pools
  tracks                   explicit and/or implicit
  instances_per_track      instances per (N, track) file
  seed                     golden order, implicit predicate draws, distractor draws, nested subsets
  golden                   min_rooms, goldens_per_mix (houses allowed per room-type mix)
  tier_fractions           floor each fraction times 7N to start medium, hard and excluded bands
  jaccard_max              predicate-set Jaccard limit between two instances of a file
  llm                      model, key_file, rounds (explicit LLM rounds per golden), cache_dir
  output_dir               where 03_generate_tasks.py writes the dataset
  runs                     per-(N, track) overrides: [{"N": 3, "track": "explicit" | "*", ...}] with
                           copy_from (use that dir's file as it is), start_from (resume from that dir's
                           file), keep_first (keep only its first k instances), golden_order_from (a
                           benchmark file whose goldens are tried first; may contain {track}), llm_rounds
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the task_generation folder

DEFAULTS = {
    "name": "unnamed",
    "description": "",
    "dataset": {"revision": "439193522244720b86d8c81cde2e51e3a4d150cf", "split": "train", "n_load": 10000,
                "features": "work/procthor-10k/feature_vectors_train.json"},
    "N": [1],
    "M": 19,
    "derive_M": [],
    "tracks": ["explicit", "implicit"],
    "instances_per_track": 25,
    "seed": 42,
    "golden": {"min_rooms": 3, "goldens_per_mix": 8},
    "tier_fractions": [0.30, 0.60, 0.90],
    "jaccard_max": 0.8,
    "llm": {"model": "gemini-4-argon", "key_file": None, "rounds": 1, "cache_dir": "work/llm_cache"},
    "output_dir": None,
    "runs": [],
}
RUN_KEYS = {"N", "track", "copy_from", "start_from", "keep_first", "golden_order_from", "llm_rounds"}


def resolve(path: str | None) -> Path | None:
    if path is None:
        return None
    p = Path(path).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_spec(path: str | Path) -> dict:
    """The spec with defaults filled in and checked; paths stay as written (resolve() them when used)."""
    spec = _merge(DEFAULTS, json.loads(Path(path).read_text()))
    unknown = set(spec) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown spec keys: {sorted(unknown)}")
    if not spec["output_dir"]:
        spec["output_dir"] = f"work/datasets/{spec['name']}"
    assert spec["N"] and all(isinstance(n, int) and n >= 1 for n in spec["N"]), "N: positive integers"
    assert isinstance(spec["M"], int) and spec["M"] >= 1, "M: a positive integer"
    assert all(0 < m < spec["M"] for m in spec["derive_M"]), "derive_M: each below M"
    assert set(spec["tracks"]) <= {"explicit", "implicit"} and spec["tracks"], "tracks: explicit / implicit"
    a, b, c = spec["tier_fractions"]
    assert 0 < a < b < c <= 1, "tier_fractions: 0 < a < b < c <= 1"
    for r in spec["runs"]:
        assert set(r) <= RUN_KEYS, f"unknown run keys {sorted(set(r) - RUN_KEYS)}"
        assert not (r.get("copy_from") and r.get("start_from")), "a run copies or resumes, not both"
    return spec


def run_settings(spec: dict, n: int, track: str) -> dict:
    """The (N, track) run's settings: the spec's, with its matching "runs" entries applied in order."""
    out = {"copy_from": None, "start_from": None, "keep_first": None, "golden_order_from": None,
           "llm_rounds": spec["llm"]["rounds"]}
    for r in spec["runs"]:
        if r.get("N", n) == n and r.get("track", "*") in ("*", track):
            out.update({k: v for k, v in r.items() if k not in ("N", "track")})
    return out
