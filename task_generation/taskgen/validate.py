"""
Validate every benchmark file in a data directory against the generator's own rules.

    python -m taskgen.validate --data_dir DIR [--prefix_from DIR ...] [--identical_from DIR ...]
        [--expect_instances 25] [--tier_fractions 0.3,0.6,0.9] [--jaccard_max 0.8] [--min_rooms 3]

Every house is re-scored from the feature cache with the generator's verify_predicate. Per file:
  schema            N, M and track match the file name; ids exp_0001.. / imp_0001..; instance count
  requirements      explicit: 7N, N per category; implicit: 7N//2 .. 7N; total_requirements matches
  golden            exactly one golden, it is golden_env_id, it meets every requirement, >= min_rooms rooms
  pool_sizes        exactly M distractors per tier, 1 + 3M houses, stats consistent
  houses            no house twice in an instance; train split only; env_id is train_<house_index>
  rescore           stored satisfied/failed lists, counts and percentages equal the re-scored ones
  unique_golden     in every tier pool only the golden meets all requirements
  tier_windows      stored windows are those for 7N; every distractor's count lies in its tier window
  hard_diversity    no two hard distractors fail only the same single requirement
  goldens_unique    no golden house repeats within the file
  jaccard           predicate sets of any two instances have Jaccard < jaccard_max
  prefix_kept       generated (largest-M) files that a run resumed: the first k instances equal the k
                    instances of the same file in a --prefix_from dir
  identical_to_source  files copied from an --identical_from dir are byte-identical to it
  nested_in_parent  smaller-M files: everything but M, environments and stats equals the largest-M file;
                    the houses are a subset of the parent's, in the same order, M per tier
Across files: the same instances and goldens for every M of an (N, track), nested pools per (instance,
tier), derivation.json hashes current, the feature cache equal to an --identical_from dir's (if it has one).
Writes validation_report.json (per-file SHA-256s, every check); validate() returns it, the CLI exits
non-zero on any failure.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from .generator import (EXPLICIT_CATEGORIES_ORDERED, JACCARD_MAX, MIN_ROOMS, TIER_FRACTIONS, _predicate_set,
                        compute_tier_windows, jaccard)
from .implicit import CATEGORY_DISPLAY
from .predicates import verify_predicate

TIERS = ("hard", "medium", "easy")
NAME_RE = re.compile(r"N(\d+)M(\d+)_(explicit|implicit)\.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Checks:
    """Named pass/fail checks for one file, keeping up to 5 example failures each."""

    def __init__(self, names):
        self.results = {n: {"ok": True, "n_fail": 0, "examples": []} for n in names}

    def expect(self, name: str, ok: bool, detail: str = ""):
        if not ok:
            r = self.results[name]
            r["ok"], r["n_fail"] = False, r["n_fail"] + 1
            if len(r["examples"]) < 5:
                r["examples"].append(detail)

    @property
    def ok(self) -> bool:
        return all(r["ok"] for r in self.results.values())


def satisfied(reqs: list, feat: dict, key: str) -> list:
    return [r["id"] for r in reqs if verify_predicate(r[key], feat)]


def check_file(path: Path, feats: dict, args, parents: dict, m_max: int) -> tuple:
    n, m, track = NAME_RE.fullmatch(path.name).groups()
    n, m = int(n), int(m)
    key = "predicate" if track == "explicit" else "implied_predicate"
    total = 7 * n
    windows = compute_tier_windows(total, args.tier_fractions)
    names = ["schema", "requirements", "golden", "pool_sizes", "houses", "rescore", "unique_golden",
             "tier_windows", "hard_diversity", "goldens_unique", "jaccard"]
    prefix_ref = args.prefix_refs.get(path.name) if m == m_max else None  # (source file, k)
    if prefix_ref:
        names.append("prefix_kept")
    identical_ref = args.identical_refs.get(path.name)
    if identical_ref:
        names.append("identical_to_source")
    parent = parents.get((n, track)) if m != m_max else None
    if m != m_max:
        names.append("nested_in_parent")
    c = Checks(names)
    instances = json.loads(path.read_text())

    c.expect("schema", len(instances) == args.expect_instances,
             f"{len(instances)} instances, expected {args.expect_instances}")
    for k, inst in enumerate(instances):
        iid = inst.get("instance_id")
        c.expect("schema", iid == f"{track[:3]}_{k + 1:04d}", f"position {k}: id {iid}")
        c.expect("schema", (inst.get("N"), inst.get("M"), inst.get("type")) == (n, m, track),
                 f"{iid}: N/M/type {inst.get('N')}/{inst.get('M')}/{inst.get('type')}")

        # requirements
        reqs = inst["requirements"]
        ids = [r["id"] for r in reqs]
        c.expect("requirements", ids == [f"r{i + 1:02d}" for i in range(len(reqs))], f"{iid}: ids {ids[:3]}..")
        c.expect("requirements", inst["total_requirements"] == len(reqs),
                 f"{iid}: total_requirements {inst['total_requirements']} != {len(reqs)}")
        c.expect("requirements", all(r.get(key) for r in reqs), f"{iid}: a requirement lacks {key}")
        if track == "explicit":
            c.expect("requirements", len(reqs) == total, f"{iid}: {len(reqs)} requirements, expected {total}")
            cats = Counter(r["category"] for r in reqs)
            c.expect("requirements", cats == Counter({cat: n for cat in EXPLICIT_CATEGORIES_ORDERED}),
                     f"{iid}: categories {dict(cats)}")
        else:
            c.expect("requirements", total // 2 <= len(reqs) <= total,
                     f"{iid}: {len(reqs)} requirements, expected {total // 2}..{total}")
            c.expect("requirements", all(r["category"] in CATEGORY_DISPLAY.values() for r in reqs),
                     f"{iid}: unknown category")
        if not all(r.get(key) for r in reqs):
            continue

        # golden, pool sizes, houses
        envs = inst["environments"]
        goldens = [e for e in envs if e["is_golden"]]
        c.expect("golden", len(goldens) == 1, f"{iid}: {len(goldens)} goldens")
        gold = goldens[0] if goldens else None
        if gold:
            c.expect("golden", gold["env_id"] == inst["golden_env_id"] and gold["distractor_tier"] is None,
                     f"{iid}: golden {gold['env_id']} vs golden_env_id {inst['golden_env_id']}")
            gfeat = feats.get(gold["house_index"])
            c.expect("golden", gfeat is not None and gfeat["room_count"] >= args.min_rooms,
                     f"{iid}: golden house missing from the cache or below {args.min_rooms} rooms")
        per_tier = Counter(e["distractor_tier"] for e in envs if not e["is_golden"])
        c.expect("pool_sizes", per_tier == Counter({t: m for t in TIERS}) and len(envs) == 1 + 3 * m,
                 f"{iid}: per tier {dict(per_tier)}, {len(envs)} houses")
        st = inst["stats"]
        c.expect("pool_sizes", st["total_environments"] == len(envs) and st["req_count"] == len(reqs)
                 and all(st[f"{t}_distractors"] == per_tier[t] for t in TIERS)
                 and gold is not None and st["golden_house_index"] == gold["house_index"],
                 f"{iid}: stats {st}")
        houses = [e["house_index"] for e in envs]
        c.expect("houses", len(set(houses)) == len(houses), f"{iid}: a house appears twice")
        for e in envs:
            c.expect("houses", e["split"] == "train" and e["env_id"] == f"train_{e['house_index']}"
                     and e["house_index"] in feats, f"{iid}: {e['env_id']} split {e['split']}")

        # re-score every house
        for e in envs:
            feat = feats.get(e["house_index"])
            if feat is None:
                continue
            sat = satisfied(reqs, feat, key)
            failed = [r for r in ids if r not in sat]
            pct = round(len(sat) / len(reqs), 4) if reqs else 0.0
            c.expect("rescore", (e["satisfied_requirements"], e["failed_requirements"],
                                 e["satisfaction_count"]) == (sat, failed, len(sat))
                     and abs(e["satisfaction_pct"] - pct) < 1e-9,
                     f"{iid} {e['env_id']}: stored {e['satisfaction_count']}, re-scored {len(sat)}")
            if e["is_golden"]:
                c.expect("golden", len(sat) == len(reqs), f"{iid}: golden meets {len(sat)}/{len(reqs)}")
            else:
                c.expect("unique_golden", len(sat) < len(reqs),
                         f"{iid} {e['env_id']} ({e['distractor_tier']}) meets all {len(reqs)}")
                w = windows[e["distractor_tier"]]
                c.expect("tier_windows", w["abs_low"] <= len(sat) <= w["abs_high"],
                         f"{iid} {e['env_id']} {e['distractor_tier']}: {len(sat)} outside "
                         f"{w['abs_low']}-{w['abs_high']}")
        c.expect("tier_windows", inst["tier_windows"] == windows, f"{iid}: stored windows differ from 7N={total}")
        single_fails = [e["failed_requirements"][0] for e in envs
                        if e["distractor_tier"] == "hard" and len(e["failed_requirements"]) == 1]
        c.expect("hard_diversity", len(single_fails) == len(set(single_fails)),
                 f"{iid}: hard distractors share a single failed requirement")

    goldens = [inst["golden_env_id"] for inst in instances]
    c.expect("goldens_unique", len(goldens) == len(set(goldens)),
             f"repeated: {[g for g, k in Counter(goldens).items() if k > 1]}")
    for a, b in combinations(instances, 2):
        jac = jaccard(_predicate_set(a["requirements"], track), _predicate_set(b["requirements"], track))
        c.expect("jaccard", jac < args.jaccard_max, f"{a['instance_id']} vs {b['instance_id']}: {jac:.2f}")
    if prefix_ref:
        src, k = prefix_ref
        kept = json.loads(src.read_text())[:k]
        c.expect("prefix_kept", instances[:len(kept)] == kept, f"the first {len(kept)} instances differ from {src}")
    if identical_ref:
        c.expect("identical_to_source", sha256(identical_ref) == sha256(path), f"not byte-identical to {identical_ref}")
    if "nested_in_parent" in names:
        c.expect("nested_in_parent", parent is not None and len(parent) == len(instances), "parent file missing")
        for inst, par in zip(instances, parent or []):
            same = all(inst.get(k) == par.get(k) for k in set(inst) | set(par)
                       if k not in ("M", "environments", "stats"))
            it = iter(par["environments"])
            ordered_subset = all(any(e == p for p in it) for e in inst["environments"])  # subsequence
            c.expect("nested_in_parent", same and ordered_subset,
                     f"{inst['instance_id']}: fields equal {same}, ordered subset {ordered_subset}")
    return instances, c


def refs_from_dirs(dirs, data_dir: Path, full: bool = True) -> dict:
    """{file name: source} for every benchmark file of data_dir that one of `dirs` also has; with full,
    the source is (file, all its instances) for a prefix check, else the file for an identity check."""
    out = {}
    for d in map(Path, dirs):
        for p in Path(data_dir).glob("N*M*_*.json"):
            if NAME_RE.fullmatch(p.name) and (d / p.name).exists():
                out[p.name] = (d / p.name, None) if full else d / p.name
    return out


def validate(data_dir: Path, prefix_refs: dict | None = None, identical_refs: dict | None = None,
             expect_instances: int = 25, tier_fractions=TIER_FRACTIONS, jaccard_max: float = JACCARD_MAX,
             min_rooms: int = MIN_ROOMS, quiet: bool = False) -> dict:
    """Check every file of data_dir; write and return validation_report.json's content.
    prefix_refs: {file name: (source file, k)} — the first k instances (k=None: all of the source's)
    must equal the source's; identical_refs: {file name: source file} — byte-identical."""
    import argparse as _a
    args = _a.Namespace(data_dir=Path(data_dir),
                        prefix_refs={k: (Path(f), n) for k, (f, n) in (prefix_refs or {}).items()},
                        identical_refs={k: Path(f) for k, f in (identical_refs or {}).items()},
                        expect_instances=expect_instances, tier_fractions=tuple(tier_fractions),
                        jaccard_max=jaccard_max, min_rooms=min_rooms)
    say = (lambda *a: None) if quiet else print
    cache = args.data_dir / "cache" / "feature_vectors_train.json"
    feats = {f["house_index"]: f for f in json.loads(cache.read_text())}
    def order(p):  # largest-M parents first, then N, then track
        n, m, track = NAME_RE.fullmatch(p.name).groups()
        return -int(m), int(n), track
    files = sorted((p for p in args.data_dir.glob("N*M*_*.json") if NAME_RE.fullmatch(p.name)), key=order)
    m_max = max((int(NAME_RE.fullmatch(p.name).group(2)) for p in files), default=0)
    parents, loaded, report = {}, {}, {"files": {}, "cross_file": {}}
    for path in files:
        n, m, track = NAME_RE.fullmatch(path.name).groups()
        instances, c = check_file(path, feats, args, parents, m_max)
        if int(m) == m_max:
            parents[(int(n), track)] = instances
        loaded[path.name] = instances
        report["files"][path.name] = {"sha256": sha256(path), "n_instances": len(instances),
                                      "ok": c.ok, "checks": c.results}
        bad = [k for k, r in c.results.items() if not r["ok"]]
        say(f"{'OK  ' if c.ok else 'FAIL'} {path.name:22s} {len(instances)} instances"
            + (f"  failing: {bad}" if bad else ""))

    # cross-file checks
    cross = Checks(["same_instances_across_M", "nested_M", "derivation_hashes", "feature_cache"])
    by_nt: dict = {}
    for name, inst in loaded.items():
        n, m, track = NAME_RE.fullmatch(name).groups()
        by_nt.setdefault((int(n), track), {})[int(m)] = inst
    for (n, track), by_m in sorted(by_nt.items()):
        ms = sorted(by_m)
        for small, big in zip(ms, ms[1:]):
            a, b = by_m[small], by_m[big]
            cross.expect("same_instances_across_M",
                         [(i["instance_id"], i["golden_env_id"]) for i in a]
                         == [(i["instance_id"], i["golden_env_id"]) for i in b], f"N{n} {track} M{small}/M{big}")
            for ia, ib in zip(a, b):
                for t in TIERS:
                    sa = {e["house_index"] for e in ia["environments"] if e["distractor_tier"] == t}
                    sb = {e["house_index"] for e in ib["environments"] if e["distractor_tier"] == t}
                    cross.expect("nested_M", sa <= sb, f"N{n} {track} {ia['instance_id']} {t}: M{small} ⊄ M{big}")
    record = args.data_dir / "derivation.json"
    for name, rec in (json.loads(record.read_text()).items() if record.exists() else []):
        cross.expect("derivation_hashes", (args.data_dir / name).exists()
                     and sha256(args.data_dir / name) == rec["sha256"]
                     and sha256(args.data_dir / rec["parent"]) == rec["parent_sha256"],
                     f"{name} or its parent changed since derivation")
    for d in sorted({f.parent for f in args.identical_refs.values()}):
        ref_cache = d / "cache" / "feature_vectors_train.json"
        if ref_cache.exists():  # a copied file's houses were scored with that dataset's cache
            cross.expect("feature_cache", sha256(ref_cache) == sha256(cache), f"feature cache differs from {d}")
    # Report golden-house overlap across N for each track.
    overlap = {}
    for track in ("explicit", "implicit"):
        sets = {n: {i["golden_env_id"] for i in by_nt[(n, track)][m_max]} for n, t in by_nt
                if t == track and m_max in by_nt[(n, t)]}
        if sets:
            first = min(sets)
            overlap[track] = {f"N{n}": len(s & sets[first]) for n, s in sorted(sets.items())}
            overlap[track]["all_N"] = len(set.intersection(*sets.values()))
    report["cross_file"] = {"ok": cross.ok, "checks": cross.results, "golden_overlap_with_smallest_N": overlap}
    say(f"{'OK  ' if cross.ok else 'FAIL'} cross-file checks"
        + ("" if cross.ok else f"  failing: {[k for k, r in cross.results.items() if not r['ok']]}"))
    say(f"golden overlap with the smallest N (per track, out of {args.expect_instances}): {overlap}")

    report["ok"] = cross.ok and all(f["ok"] for f in report["files"].values())
    report["feature_cache"] = {"path": str(cache.relative_to(args.data_dir)), "sha256": sha256(cache)}
    report["settings"] = {"expect_instances": expect_instances, "tier_fractions": list(args.tier_fractions),
                          "jaccard_max": jaccard_max, "min_rooms": min_rooms,
                          "prefix_refs": {k: [str(f), n] for k, (f, n) in sorted(args.prefix_refs.items())},
                          "identical_refs": {k: str(f) for k, f in sorted(args.identical_refs.items())}}
    report["validated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out = args.data_dir / "validation_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    say(f"{'ALL OK' if report['ok'] else 'FAILURES'} — report: {out}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--prefix_from", type=Path, action="append", default=[],
                        help="dir whose files the generated files resumed from (their instances must be kept)")
    parser.add_argument("--identical_from", type=Path, action="append", default=[],
                        help="dir whose files were copied as they are (byte-identical; also its feature cache)")
    parser.add_argument("--expect_instances", type=int, default=25)
    parser.add_argument("--tier_fractions", type=str, default=",".join(map(str, TIER_FRACTIONS)))
    parser.add_argument("--jaccard_max", type=float, default=JACCARD_MAX)
    parser.add_argument("--min_rooms", type=int, default=MIN_ROOMS)
    a = parser.parse_args()
    report = validate(a.data_dir, refs_from_dirs(a.prefix_from, a.data_dir),
                      refs_from_dirs(a.identical_from, a.data_dir, full=False), a.expect_instances,
                      tuple(float(x) for x in a.tier_fractions.split(",")), a.jaccard_max, a.min_rooms)
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
