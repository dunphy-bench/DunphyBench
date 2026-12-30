#!/usr/bin/env python3
"""Validate data/train (N1M9 MeMento training set on ProcTHOR val+test houses).

For both tracks, re-scoring every house from the generator's feature cache with the generator's
own verify_predicate, check that:
  - instance ids are texp_0001… / timp_0001… with N=1, M=9, 7 requirements;
  - exactly one house per pool meets all 7 requirements, and it is the golden;
  - stored satisfaction counts (and failed_requirements) match the re-scored ones;
  - 9 distractors per tier, each inside its tier window (easy 0–1, medium 2–3, hard 4–5 of 7);
  - env_id == f"{split}_{house_index}", every house is from the val or test split (never train),
    and every house exists in the feature cache;
  - no golden house repeats within a track, no duplicate houses in a pool;
  - the house set is disjoint from data/test (no (split, house_index) in common).
It also reports golden room-type-mix counts and split usage per track.

    python scripts/validate_train_data.py [<repo root>]      (default: this script's repo)
Exit status 1 if any check fails.
"""
import collections
import json
import sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "task_generation"))
from taskgen.predicates import verify_predicate  # noqa: E402

train_dir, test_dir = repo / "data" / "train", repo / "data" / "test"
N, M, TOTAL, ALLOWED_SPLITS = 1, 9, 7, {"val", "test"}

feats = {(f["split"], f["house_index"]): f
         for f in json.load(open(train_dir / "cache" / "feature_vectors_val+test.json"))}
mix = lambda f: "+".join(f"{v}{k[:3]}" for k, v in sorted(f["room_type_counts"].items()))

test_houses = set()
for path in sorted(test_dir.glob("N1M19_*.json")):
    for inst in json.load(open(path)):
        test_houses |= {(e["split"], e["house_index"]) for e in inst["environments"]}

problems, report, train_houses = [], {}, set()
for track in ("explicit", "implicit"):
    key = "predicate" if track == "explicit" else "implied_predicate"
    path = train_dir / f"N1M9_{track}.json"
    if not path.exists():
        problems.append(f"{track}: {path} missing")
        continue
    insts = json.load(open(path))
    ids = [i["instance_id"] for i in insts]
    if ids != [f"t{track[:3]}_{n:04d}" for n in range(1, len(insts) + 1)]:
        problems.append(f"{track}: unexpected ids {ids}")
    goldens, golden_splits, env_splits = collections.Counter(), collections.Counter(), collections.Counter()
    for inst in insts:
        iid, reqs, total = inst["instance_id"], inst["requirements"], inst["total_requirements"]
        if (inst["type"], inst["N"], inst["M"]) != (track, N, M):
            problems.append(f"{iid}: type/N/M {inst['type']}/{inst['N']}/{inst['M']}")
        if total != TOTAL or len(reqs) != TOTAL:
            problems.append(f"{iid}: {len(reqs)} requirements, total_requirements {total}")
        if [r["id"] for r in reqs] != [f"r{n:02d}" for n in range(1, TOTAL + 1)]:
            problems.append(f"{iid}: requirement ids {[r['id'] for r in reqs]}")
        if any(not r.get("text", "").strip() or not r.get(key) for r in reqs):
            problems.append(f"{iid}: empty requirement text or missing {key}")
        full, per_tier, golden_envs = [], collections.Counter(), []
        for env in inst["environments"]:
            hk = (env["split"], env["house_index"])
            env_splits[env["split"]] += 1
            if env["split"] not in ALLOWED_SPLITS:
                problems.append(f"{iid}: house {env['env_id']} is from split {env['split']!r}")
            if env["env_id"] != f"{env['split']}_{env['house_index']}":
                problems.append(f"{iid}: env_id {env['env_id']} != {env['split']}_{env['house_index']}")
            if hk not in feats:
                problems.append(f"{iid}: house {env['env_id']} not in the val+test feature cache")
                continue
            train_houses.add(hk)
            sat_ids = [r["id"] for r in reqs if verify_predicate(r[key], feats[hk])]
            sat = len(sat_ids)
            if sat != env["satisfaction_count"] or sorted(env["satisfied_requirements"]) != sorted(sat_ids):
                problems.append(f"{iid}: stored sat {env['satisfaction_count']} {env['satisfied_requirements']} "
                                f"!= recomputed {sat} {sat_ids} for {env['env_id']}")
            if sorted(env["failed_requirements"]) != sorted(set(r["id"] for r in reqs) - set(sat_ids)):
                problems.append(f"{iid}: failed_requirements inconsistent for {env['env_id']}")
            if sat == total:
                full.append(env["env_id"])
            if env["is_golden"]:
                golden_envs.append(env["env_id"])
            tier = env["distractor_tier"]
            if tier:
                per_tier[tier] += 1
                lo, hi = inst["tier_windows"][tier]["abs_low"], inst["tier_windows"][tier]["abs_high"]
                if not lo <= sat <= hi:
                    problems.append(f"{iid}: {tier} distractor {env['env_id']} has sat {sat} outside [{lo},{hi}]")
            elif not env["is_golden"]:
                problems.append(f"{iid}: non-golden house {env['env_id']} without a tier")
        if full != [inst["golden_env_id"]]:
            problems.append(f"{iid}: houses meeting all requirements {full}, golden {inst['golden_env_id']}")
        if golden_envs != [inst["golden_env_id"]]:
            problems.append(f"{iid}: is_golden flags on {golden_envs}, golden {inst['golden_env_id']}")
        if dict(per_tier) != {"easy": M, "medium": M, "hard": M}:
            problems.append(f"{iid}: tier sizes {dict(per_tier)}")
        if len({(e["split"], e["house_index"]) for e in inst["environments"]}) != len(inst["environments"]):
            problems.append(f"{iid}: duplicate houses in pool")
        if len(inst["environments"]) != 1 + 3 * M or inst["stats"]["total_environments"] != 1 + 3 * M:
            problems.append(f"{iid}: pool size {len(inst['environments'])} / stats {inst['stats']['total_environments']}")
        goldens[inst["golden_env_id"]] += 1
        golden_splits[inst["golden_env_id"].split("_")[0]] += 1
    dup = [g for g, c in goldens.items() if c > 1]
    if dup:
        problems.append(f"{track}: golden houses used twice: {dup}")
    mixes = collections.Counter(
        mix(feats[(g.split("_")[0], int(g.split("_")[1]))]) for g in goldens
        if (g.split("_")[0], int(g.split("_")[1])) in feats)
    report[track] = {"instances": len(insts),
                     "golden_splits": dict(sorted(golden_splits.items())),
                     "env_splits": dict(sorted(env_splits.items())),
                     "golden_mix_counts": dict(sorted(mixes.items()))}

shared = sorted(train_houses & test_houses)
if shared:
    problems.append(f"{len(shared)} houses shared with data/test: {shared[:10]}")
report["house_disjointness"] = {
    "train_houses": len(train_houses), "train_splits": sorted({s for s, _ in train_houses}),
    "test_houses": len(test_houses), "test_splits": sorted({s for s, _ in test_houses}),
    "shared": len(shared)}
print(json.dumps(report, indent=1))
print("PROBLEMS:" if problems else "ALL CHECKS PASS", *problems[:30], sep="\n  ")
sys.exit(1 if problems else 0)
