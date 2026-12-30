#!/usr/bin/env python3
"""Accuracy tables of finished runs (scripts/run_experiment.py roots), with the paper's metrics.

Per config and subset: Accuracy (all sessions, 95% interval from 4,000 bootstrap replicates that resample the instances
within each track and keep all tiers), accuracy per tier, Fine-Grained Decision Accuracy (hard tier only) and mean
Steps per session. With --reference CONFIG, every config is also paired against CONFIG on the same sessions
(wins / losses and the exact two-sided sign test).

  python scripts/summarize.py results/grid_qwen38_27b [more roots ...] [--pool] [--reference memento] [--md table.md]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

RUN = re.compile(r"(N\d+M\d+)_(explicit|implicit)_(easy|medium|hard)_(.+)_full$")
TIERS = ("easy", "medium", "hard")


def load(roots: list[str]) -> dict[tuple[str, str], dict]:
    """(subset, config) -> {(track, tier, instance): last result row}."""
    out: dict = defaultdict(dict)
    sources = {}
    for root in roots:
        for run in sorted(Path(root).iterdir()):
            m = RUN.match(run.name)
            if not m or not (run / "results.jsonl").exists():
                continue
            subset, track, tier, config = m.groups()
            source = sources.setdefault((subset, config), Path(root).resolve())
            if source != Path(root).resolve():
                raise ValueError(f"{subset}/{config} appears in both {source} and {root}. "
                                 "Summarize these roots separately.")
            for line in (run / "results.jsonl").read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    out[(subset, config)][(track, tier, r["instance_id"])] = r
    return out


def acc(rows) -> float:
    rows = list(rows)
    return 100 * sum(bool(r["is_correct"]) for r in rows) / len(rows) if rows else float("nan")


def bootstrap(res: dict, reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    by_inst = defaultdict(list)
    for k, r in res.items():   # key (track, tier, instance), pooled rows (config, track, tier, instance)
        track, inst = k[-3], k[-1]
        by_inst[(track, inst)].append(bool(r["is_correct"]))
    tracks = defaultdict(list)
    for (track, inst), v in by_inst.items():
        tracks[track].append(v)
    rng, stats = random.Random(seed), []
    for _ in range(reps):
        vals = [x for insts in tracks.values() for v in rng.choices(insts, k=len(insts)) for x in v]
        stats.append(100 * sum(vals) / len(vals))
    stats.sort()
    return stats[int(0.025 * reps)], stats[int(0.975 * reps) - 1]


def sign_test(a: dict, b: dict) -> str:
    keys = set(a) & set(b)
    w = sum(1 for k in keys if a[k]["is_correct"] and not b[k]["is_correct"])
    l = sum(1 for k in keys if b[k]["is_correct"] and not a[k]["is_correct"])
    n = w + l
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)
    return f"{w} / {l}, p = {p:.3f}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+")
    p.add_argument("--reference", default=None, help="config to pair every other config against")
    p.add_argument("--pool", action="store_true", help="add a row per subset pooled over all its configs (Table 2: Fine-Grained "
                   "Decision Accuracy and Steps of a model over its 12 configs)")
    p.add_argument("--md", default=None)
    a = p.parse_args()
    try:
        data = load(a.roots)
    except ValueError as exc:
        p.error(str(exc))
    if a.pool:
        for subset in {s for s, _ in data}:
            data[(subset, "ALL")] = {(c,) + k: r for (s, c), res in list(data.items()) if s == subset for k, r in res.items()}
    head = "| subset | config | sessions | Accuracy (95% CI) | Easy / Medium / Hard | Fine-Grained Acc. | Steps |"
    lines = [head + (" vs reference: W / L |" if a.reference else ""), "|---" * (head.count("|") - 1 + bool(a.reference)) + "|"]
    for (subset, config), res in sorted(data.items()):
        lo, hi = bootstrap(res)
        tiers = [acc(r for k, r in res.items() if k[-2] == t) for t in TIERS]
        steps = sum(r["total_steps"] for r in res.values()) / len(res)
        row = (f"| {subset} | {config} | {len(res)} | {acc(res.values()):.1f} ({lo:.0f}-{hi:.0f}) | "
               f"{' / '.join(f'{t:.0f}' for t in tiers)} | {tiers[2]:.1f} | {steps:.1f} |")
        if a.reference:
            ref = data.get((subset, a.reference))
            row += f" {sign_test(res, ref) if ref and config not in (a.reference, 'ALL') else '-'} |"
        lines.append(row)
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
