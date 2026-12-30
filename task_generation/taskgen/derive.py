"""
Derive smaller-M benchmark files from an M_max file by keeping a nested subset of each tier's distractors.

For every instance and tier, a permutation of that tier's distractors seeded by
(seed, instance_id, tier) is drawn once; the first M' houses of it are kept for each M' in to_M.
Pools are therefore nested (M4 ⊂ M9 ⊂ M19), and pools of different M differ only in size.
Requirements, golden house, tier windows and satisfaction records are copied unchanged, and the
kept houses stay in their stored order (sessions run with --no-shuffle visit them in that order).
Only "M" and "stats" change. Writes N{N}M{M'}_{track}.json next to the parent file and records the
parent's SHA-256 in derivation.json; it never overwrites a file that differs unless force.

    python -m taskgen.derive --data_dir DIR --N 1,3,5 --from_M 19 --to_M 9,4
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

TIERS = ("hard", "medium", "easy")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kept_houses(inst: dict, tier: str, m: int, seed: int) -> set:
    """House indices of the first m distractors of the seeded permutation of this tier."""
    tier_houses = [e["house_index"] for e in inst["environments"] if e["distractor_tier"] == tier]
    rng = random.Random(f"{seed}:{inst['instance_id']}:{tier}")  # str seeds are stable across runs
    rng.shuffle(tier_houses)
    return set(tier_houses[:m])


def derive_instance(inst: dict, m: int, seed: int) -> dict:
    keep = set().union(*(kept_houses(inst, tier, m, seed) for tier in TIERS))
    envs = [e for e in inst["environments"] if e["is_golden"] or e["house_index"] in keep]
    out = {**inst, "M": m, "environments": envs}
    out["stats"] = {**inst["stats"], "total_environments": len(envs),
                    **{f"{tier}_distractors": m for tier in TIERS}}
    return out


def derive_nested(data_dir: Path, ns: list[int], from_m: int, to_m: list[int], tracks: list[str],
                  seed: int = 42, force: bool = False) -> list[str]:
    """Write the derived files of every (N, track); returns their names."""
    data_dir = Path(data_dir)
    to_m = sorted(to_m, reverse=True)
    assert all(0 < m < from_m for m in to_m), "every to_M must be below from_M"
    record_path = data_dir / "derivation.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    written = []
    for n in ns:
        for track in tracks:
            parent = data_dir / f"N{n}M{from_m}_{track}.json"
            instances = json.loads(parent.read_text())
            for inst in instances:
                for tier in TIERS:
                    have = sum(e["distractor_tier"] == tier for e in inst["environments"])
                    assert have == from_m, f"{parent.name} {inst['instance_id']} {tier}: {have} distractors"
            for m in to_m:
                out_path = data_dir / f"N{n}M{m}_{track}.json"
                text = json.dumps([derive_instance(inst, m, seed) for inst in instances], indent=2)
                if out_path.exists() and out_path.read_text() != text and not force:
                    raise SystemExit(f"{out_path.name} exists and differs; rerun with --force to replace it")
                out_path.write_text(text)
                record[out_path.name] = {"parent": parent.name, "parent_sha256": sha256(parent),
                                         "from_M": from_m, "M": m, "seed": seed,
                                         "method": "per (instance, tier): first M of a permutation seeded "
                                                   "by f'{seed}:{instance_id}:{tier}'; stored order kept",
                                         "sha256": sha256(out_path)}
                written.append(out_path.name)
                print(f"{parent.name} → {out_path.name}: {len(instances)} instances, "
                      f"{1 + 3 * m} houses each ({m} per tier)")
    record_path.write_text(json.dumps(dict(sorted(record.items())), indent=2) + "\n")
    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--N",        type=str, default="1,3,5")
    parser.add_argument("--from_M",   type=int, default=19)
    parser.add_argument("--to_M",     type=str, default="9,4")
    parser.add_argument("--tracks",   type=str, default="explicit,implicit")
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--force",    action="store_true", help="overwrite derived files that differ")
    args = parser.parse_args()
    derive_nested(Path(args.data_dir), [int(x) for x in args.N.split(",")], args.from_M,
                  [int(x) for x in args.to_M.split(",")], args.tracks.split(","), args.seed, args.force)


if __name__ == "__main__":
    main()
