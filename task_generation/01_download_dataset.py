#!/usr/bin/env python3
"""Stage 1 — download ProcTHOR-10K and build the house-feature cache.

1. The pinned ProcTHOR-10K revision from ~/.prior/datasets (downloaded with prior first if it is not
   there; --offline fails instead). prior needs network access to GitHub and git-lfs.
2. Checks the split files hold 10,000 / 1,000 / 1,000 houses and writes dataset_manifest.json
   (sizes, SHA-256s, counts).
3. Extracts the feature vector of each of the first --n_load houses of --split (rooms, areas,
   windows, objects, doors, materials: taskgen/features.py) → feature_vectors_<split>.json, the cache
   that stages 2 and 3 score every requirement against. --compare FILE checks the new cache against an
   existing one (e.g. a dataset's cache/feature_vectors_train.json): byte-identical, or the same features
   with lists in another order (caches written before features.py sorted its set-derived lists).

    python 01_download_dataset.py [--out work/procthor-10k] [--split train] [--n_load 10000]
                                  [--revision SHA] [--offline] [--compare FILE]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taskgen import dataset  # noqa: E402
from taskgen.spec import resolve  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="work/procthor-10k", help="output folder (relative to task_generation/)")
    p.add_argument("--split", default="train", choices=list(dataset.SPLIT_SIZES))
    p.add_argument("--n_load", type=int, default=10000, help="houses of the split to extract (first n)")
    p.add_argument("--revision", default=dataset.PINNED_REVISION)
    p.add_argument("--offline", action="store_true", help="never download; fail if the revision is not cached")
    p.add_argument("--compare", default=None, help="an existing feature cache the new one must equal")
    a = p.parse_args()
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = dataset.ensure_dataset(a.revision, download=not a.offline)
    print(f"ProcTHOR-10K revision {a.revision}: {d}")
    man = dataset.manifest(a.revision)
    for name, f in man["files"].items():
        ok = f["houses"] == f["expected_houses"]
        print(f"  {name:16s} {f['bytes'] / 1e6:6.1f} MB  {f['houses']:6d} houses  {'ok' if ok else 'UNEXPECTED COUNT'}"
              f"  sha256 {f['sha256'][:16]}…")
        if not ok:
            sys.exit(f"{name}: {f['houses']} houses, expected {f['expected_houses']}")
    (out / "dataset_manifest.json").write_text(json.dumps(man, indent=1) + "\n")

    t0 = time.time()
    feats = dataset.build_features(a.split, a.revision, a.n_load)
    path = out / f"feature_vectors_{a.split}.json"
    dataset.write_features(feats, path)
    rooms = collections.Counter(f["room_count"] for f in feats)
    mixes = {tuple(sorted(f["room_type_counts"].items())) for f in feats}
    print(f"features: {len(feats)} houses of {a.split} in {time.time() - t0:.0f} s → {path} "
          f"(sha256 {dataset.sha256(path)[:16]}…)")
    print(f"  rooms per house: {dict(sorted(rooms.items()))}; {len(mixes)} room-type mixes")
    man["features"] = {"split": a.split, "n_load": a.n_load, "path": str(path), "sha256": dataset.sha256(path)}
    (out / "dataset_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    if a.compare:  # caches written before features were sorted match only up to list order
        ref = resolve(a.compare)
        if dataset.sha256(ref) == dataset.sha256(path):
            print(f"compare with {ref}: byte-identical")
        elif canonical(json.loads(ref.read_text())) == canonical(feats):
            print(f"compare with {ref}: the same features (its set-derived lists are in another order)")
        else:
            sys.exit(f"compare with {ref}: DIFFERENT features")


def canonical(obj):
    """The value with every list sorted (by its JSON text), so that list order does not count."""
    if isinstance(obj, dict):
        return {k: canonical(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return sorted((canonical(v) for v in obj), key=lambda v: json.dumps(v, sort_keys=True))
    return obj


if __name__ == "__main__":
    main()
