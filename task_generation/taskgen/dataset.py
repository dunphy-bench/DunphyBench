"""
ProcTHOR-10K houses: download a pinned revision, read its houses, build the feature cache.

prior.load_dataset("procthor-10k") downloads the dataset (git + git-lfs) into ~/.prior/datasets, but it
queries the GitHub API on every call (60 requests/hour unauthenticated) and runs git-lfs each time. So
ensure_dataset() calls prior only when the pinned revision is not cached yet; afterwards the houses are
read straight from the revision's {split}.jsonl.gz files (one JSON house per line), which is exactly what
the revision's main.py (prior's LazyJsonDataset: json.loads per line) returns.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from .features import extract_features

# ProcTHOR-10K for AI2-THOR 5.0+, the revision every dataset here was built from
PINNED_REVISION = "439193522244720b86d8c81cde2e51e3a4d150cf"
PRIOR_DATASETS = Path.home() / ".prior" / "datasets"
SPLIT_SIZES = {"train": 10_000, "val": 1_000, "test": 1_000}


def revision_dir(revision: str = PINNED_REVISION, base: Path = PRIOR_DATASETS) -> Path:
    return base / "allenai" / "procthor-10k" / revision


def ensure_dataset(revision: str = PINNED_REVISION, download: bool = True) -> Path:
    """The directory holding the revision's {train,val,test}.jsonl.gz, downloading it first if needed."""
    d = revision_dir(revision)
    if all((d / f"{s}.jsonl.gz").exists() for s in SPLIT_SIZES):
        return d
    if not download:
        raise FileNotFoundError(f"ProcTHOR-10K revision {revision} is not in {d.parent}; run without --offline")
    import prior  # pip install prior; needs network access to GitHub
    print(f"Downloading ProcTHOR-10K revision {revision} with prior (git + git-lfs) …", flush=True)
    prior.load_dataset("procthor-10k", revision=revision)
    if not all((d / f"{s}.jsonl.gz").exists() for s in SPLIT_SIZES):
        raise RuntimeError(f"prior finished but {d} lacks the split files")
    return d


def iter_houses(split: str, revision: str = PINNED_REVISION, limit: int | None = None):
    """(index, house dict) for the split's houses in stored order, the first `limit` of them."""
    with gzip.open(revision_dir(revision) / f"{split}.jsonl.gz", "r") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                break
            yield i, json.loads(line)


def build_features(split: str, revision: str = PINNED_REVISION, limit: int | None = None) -> list[dict]:
    """Feature vectors of the split's first `limit` houses, in house order."""
    return [extract_features(h, i, split) for i, h in iter_houses(split, revision, limit)]


def write_features(features: list[dict], path: Path) -> None:
    """Serialize the feature cache as unindented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(features))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest(revision: str = PINNED_REVISION) -> dict:
    """Files of the revision with sizes, SHA-256s and house counts."""
    d = revision_dir(revision)
    files = {}
    for split in SPLIT_SIZES:
        p = d / f"{split}.jsonl.gz"
        with gzip.open(p, "r") as fh:
            n = sum(1 for _ in fh)
        files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p), "houses": n,
                         "expected_houses": SPLIT_SIZES[split]}
    return {"dataset": "allenai/procthor-10k", "revision": revision, "path": str(d), "files": files}
