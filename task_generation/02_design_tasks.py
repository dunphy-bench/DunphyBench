#!/usr/bin/env python3
"""Stage 2 — design report for a task spec: what it will produce, before any LLM call.

    python 02_design_tasks.py configs/SPEC.json [--out DIR] [--extra 20]

Reads the spec and the stage-1 feature cache and writes design_report.md + design_report.json
(default: <output_dir>/design/):
  - the house pool: houses, rooms, room-type mixes, the golden candidates in the order they are tried;
  - per N: requirements (7N, explicit quotas), the tier windows in requirements satisfied;
  - per M: houses per instance (1 + 3M) and per session (M + 1), the session step budget 60·(M+1), chance;
  - implicit track, per N: the generator run simulated without the LLM. Implicit requirements are
    enumerated from the golden house's features and the LLM only words them, so acceptance (enough
    predicates, M distractors in every tier, Jaccard) is decided by the features alone: the report
    predicts which golden houses each file gets, how many candidates and LLM calls that takes, why the
    others are skipped, and how many golden houses the N values share (exact unless an LLM reply fails
    to parse, which costs one more candidate);
  - explicit track, per N: the candidates in order with the features the 7 categories draw on (windows,
    adjacencies, object types, materials) — the LLM writes these requirements, so acceptance is known
    only after generation (for data/test, 38 of 39 golden houses got a fully verified set from the
    first reply);
  - the LLM budget (calls, rough tokens) and a preview of a prompt and an implicit requirement set.
--extra: explicit candidates listed beyond the instances needed.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from taskgen import generator  # noqa: E402
from taskgen.features import format_for_prompt  # noqa: E402
from taskgen.implicit import (CATEGORY_DISPLAY, enumerate_candidate_predicates, make_category_quotas,  # noqa: E402
                              predicate_description, sample_implicit_predicates)
from taskgen.spec import load_spec, resolve, run_settings  # noqa: E402


def starting_instances(spec: dict, n: int, track: str) -> list:
    """The instances a run begins with (copy_from: all of them; start_from: the first keep_first)."""
    run = run_settings(spec, n, track)
    src = run["copy_from"] or run["start_from"]
    if not src:
        return []
    path = resolve(src) / f"N{n}M{spec['M']}_{track}.json"
    inst = json.loads(path.read_text()) if path.exists() else []
    return inst if run["copy_from"] or run["keep_first"] is None else inst[:run["keep_first"]]


def candidate_order(spec: dict, feats: list, n: int, track: str) -> list:
    pool, extras = generator.build_golden_pool(feats, spec["golden"]["min_rooms"], spec["golden"]["goldens_per_mix"],
                                               spec["seed"])
    order = generator.golden_candidate_order(pool, extras, spec["seed"])
    run = run_settings(spec, n, track)
    if run["golden_order_from"]:
        by_index = {f["house_index"]: f for f in feats}
        first = [e["house_index"] for inst in json.loads(resolve(run["golden_order_from"].format(track=track)).read_text())
                 for e in inst["environments"] if e["is_golden"]]
        order = [by_index[h] for h in first] + [f for f in order if f["house_index"] not in set(first)]
    return order


def simulate_implicit(spec: dict, feats: list, n: int) -> dict:
    """generator.generate_config's implicit run without the LLM (the same predicate draws and checks)."""
    total, m, seed = 7 * n, spec["M"], spec["seed"]
    windows = generator.compute_tier_windows(total, tuple(spec["tier_fractions"]))
    quotas = make_category_quotas(n)
    start = starting_instances(spec, n, "implicit")
    if run_settings(spec, n, "implicit")["copy_from"]:
        return {"copied": len(start), "accepted": [i["golden_env_id"] for i in start]}
    accepted = [{"requirements": i["requirements"], "golden": i["golden_env_id"]} for i in start]
    used = {int(i["golden_env_id"].split("_")[1]) for i in start}
    skips, llm_calls, tried, req_counts = collections.Counter(), 0, 0, []
    saved = random.getstate()
    for golden in candidate_order(spec, feats, n, "implicit"):
        if len(accepted) >= spec["instances_per_track"]:
            break
        hidx = golden["house_index"]
        if hidx in used:
            continue
        tried += 1
        rng = random.Random(seed + len(accepted) * 1000)
        with contextlib.redirect_stdout(io.StringIO()):
            selected = sample_implicit_predicates(enumerate_candidate_predicates(golden), quotas, rng, crossfill=True)
        if len(selected) < total // 2:
            skips[f"too few predicates (< {total // 2})"] += 1
            continue
        llm_calls += 1  # the generator asks the LLM for the statements before it scores the pool
        reqs = [{"id": f"r{i + 1:02d}", "category": CATEGORY_DISPLAY.get(c, c), "implied_predicate": p}
                for i, (c, p) in enumerate(selected)]
        scored = generator.score_pool(reqs, [f for f in feats if f["house_index"] != hidx], "implicit")
        random.seed(0)  # select_distractors shuffles; how many houses each tier gets does not depend on the order
        hard, medium, easy = generator.select_distractors(scored, reqs, m, windows)
        short = [t for t, lst in (("hard", hard), ("medium", medium), ("easy", easy)) if len(lst) < m]
        if short:
            skips[f"fewer than {m} distractors in the {'/'.join(short)} tier"] += 1
            continue
        if generator.is_too_similar(reqs, accepted, "implicit", threshold=spec["jaccard_max"]):
            skips[f"Jaccard ≥ {spec['jaccard_max']} with an accepted instance"] += 1
            continue
        accepted.append({"requirements": reqs, "golden": f"train_{hidx}"})
        used.add(hidx)
        req_counts.append(len(reqs))
    random.setstate(saved)
    return {"start": len(start), "accepted": [a["golden"] for a in accepted], "candidates_tried": tried,
            "llm_calls": llm_calls, "skips": dict(skips), "requirements_per_new_instance": req_counts,
            "reaches_target": len(accepted) >= spec["instances_per_track"]}


def explicit_candidates(spec: dict, feats: list, n: int, extra: int) -> dict:
    start = starting_instances(spec, n, "explicit")
    if run_settings(spec, n, "explicit")["copy_from"]:
        return {"copied": len(start)}
    used = {int(i["golden_env_id"].split("_")[1]) for i in start}
    need = spec["instances_per_track"] - len(start)
    rows = []
    for g in candidate_order(spec, feats, n, "explicit"):
        if g["house_index"] in used:
            continue
        rows.append({"house": f"train_{g['house_index']}", "rooms": g["room_count"], "windows": g["total_windows"],
                     "adjacent_pairs": len(g["adjacent_pairs"]), "object_types": len(g["object_counts"]),
                     "floor_materials": len(set(g["floor_materials"].values())), "wall_materials": len(g["wall_materials"]),
                     "prompt_chars": len(generator.EXPLICIT_PROMPT) + len(format_for_prompt(g))})
        if len(rows) >= need + extra:
            break
    return {"start": len(start), "new_needed": need, "candidates": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("spec")
    p.add_argument("--out", default=None, help="default: <output_dir>/design")
    p.add_argument("--extra", type=int, default=10, help="explicit candidates listed beyond those needed")
    a = p.parse_args()
    spec = load_spec(a.spec)
    out = resolve(a.out) if a.out else resolve(spec["output_dir"]) / "design"
    out.mkdir(parents=True, exist_ok=True)
    feats = json.loads(resolve(spec["dataset"]["features"]).read_text())

    rooms = collections.Counter(f["room_count"] for f in feats)
    mixes = collections.Counter(tuple(sorted(f["room_type_counts"].items())) for f in feats
                                if f["room_count"] >= spec["golden"]["min_rooms"])
    pool, extras = generator.build_golden_pool(feats, spec["golden"]["min_rooms"], spec["golden"]["goldens_per_mix"],
                                               spec["seed"])
    n_candidates = len(pool) + sum(map(len, (extras or {}).values()))
    report = {"spec": spec, "houses": len(feats), "rooms_per_house": dict(sorted(rooms.items())),
              "room_type_mixes_eligible": len(mixes), "golden_candidates": n_candidates, "per_N": {}, "per_M": {}}
    for m in [spec["M"], *spec["derive_M"]]:
        report["per_M"][m] = {"houses_per_instance": 1 + 3 * m, "houses_per_session": m + 1,
                              "session_step_budget": 60 * (m + 1), "chance": round(1 / (m + 1), 4)}
    for n in spec["N"]:
        entry = {"requirements": 7 * n, "tier_windows": generator.compute_tier_windows(7 * n, tuple(spec["tier_fractions"]))}
        if "implicit" in spec["tracks"]:
            entry["implicit"] = simulate_implicit(spec, feats, n)
        if "explicit" in spec["tracks"]:
            entry["explicit"] = explicit_candidates(spec, feats, n, a.extra)
        report["per_N"][n] = entry
        print(f"N={n}: implicit {entry.get('implicit', {}).get('accepted', []).__len__()} instances predicted", flush=True)

    # LLM budget: explicit ~1.05 calls per new instance (a retry when the JSON does not parse); implicit: simulated
    calls = tokens = 0
    for n, e in report["per_N"].items():
        if "explicit" in e and "candidates" in e["explicit"]:
            c = -(-105 * e["explicit"]["new_needed"] // 100)  # ⌈1.05 × new instances⌉
            calls += c
            tokens += c * (sum(r["prompt_chars"] for r in e["explicit"]["candidates"]) // max(len(e["explicit"]["candidates"]), 1) // 4
                           + 7 * n * 60)
        if "implicit" in e and "llm_calls" in e["implicit"]:
            calls += e["implicit"]["llm_calls"]
            tokens += e["implicit"]["llm_calls"] * (len(generator.IMPLICIT_STATEMENT_PROMPT) // 4 + 7 * n * 45)
    report["llm_budget"] = {"calls": calls, "tokens_rough": tokens, "model": spec["llm"]["model"]}

    # golden overlap across N (implicit, predicted)
    ov = {}
    imp = {n: set(e["implicit"]["accepted"]) for n, e in report["per_N"].items() if "implicit" in e}
    if len(imp) > 1:
        base = min(imp)
        ov = {f"N{n}": len(s & imp[base]) for n, s in sorted(imp.items())}
        ov["all_N"] = len(set.intersection(*imp.values()))
    report["implicit_golden_overlap_with_smallest_N"] = ov
    (out / "design_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")

    # markdown
    s = spec
    L = [f"# Design report — {s['name']}", "", s["description"] or "", "",
         "| setting | value |", "|---|---|",
         f"| target per category N | {s['N']} (7N explicit requirements, up to 7N implicit) |",
         f"| distractors per tier M | {s['M']} generated" + (f", {s['derive_M']} derived as nested subsets" if s["derive_M"] else "") + " |",
         f"| tracks | {', '.join(s['tracks'])} |", f"| instances per (N, track) | {s['instances_per_track']} |",
         f"| golden houses | ≥ {s['golden']['min_rooms']} rooms; one per room-type mix, then up to {s['golden']['goldens_per_mix']} per mix |",
         f"| medium, hard and excluded cutoffs | {', '.join(map(str, s['tier_fractions']))} times 7N, rounded down |",
         f"| instances must differ | predicate-set Jaccard < {s['jaccard_max']} |", f"| LLM | {s['llm']['model']} |", f"| seed | {s['seed']} |", "",
         "## House pool", "",
         f"{len(feats):,} houses ({s['dataset']['split']}); rooms per house {dict(sorted(rooms.items()))}. "
         f"{len(mixes)} room-type mixes have ≥ {s['golden']['min_rooms']} rooms; {n_candidates} golden candidates "
         f"({len(pool)} in the first round, one per mix).", "",
         "## Requirements and tiers", "", "| N | target requirements | easy | medium | hard | excluded |", "|---|---|---|---|---|---|"]
    for n, e in report["per_N"].items():
        w = e["tier_windows"]
        L.append(f"| {n} | {7 * n} | {w['easy']['abs_low']}–{w['easy']['abs_high']} | {w['medium']['abs_low']}–{w['medium']['abs_high']} | "
                 f"{w['hard']['abs_low']}–{w['hard']['abs_high']} | {w['excl']['abs_low']}–{w['excl']['abs_high']} |")
    L += ["", "Requirements a distractor meets, per tier (the golden meets all).", "",
          "## Pools and budgets", "", "| M | houses per instance | houses per session | step budget | chance |", "|---|---|---|---|---|"]
    for m, e in report["per_M"].items():
        L.append(f"| {m} | {e['houses_per_instance']} | {e['houses_per_session']} | {e['session_step_budget']} | {e['chance']:.0%} |")
    if "implicit" in s["tracks"]:
        L += ["", "## Implicit track — predicted (generator simulated without the LLM)", "",
              "| N | start | predicted instances | candidates tried | LLM calls | skipped | requirements per new instance |",
              "|---|---|---|---|---|---|---|"]
        for n, e in report["per_N"].items():
            i = e["implicit"]
            if "copied" in i:
                L.append(f"| {n} | copied ({i['copied']}) | — | — | — | — | — |")
                continue
            rc = i["requirements_per_new_instance"]
            L.append(f"| {n} | {i['start']} | {len(i['accepted'])}/{s['instances_per_track']}"
                     + ("" if i["reaches_target"] else " **short**") + f" | {i['candidates_tried']} | {i['llm_calls']} | "
                     + ("; ".join(f"{k}: {v}" for k, v in i["skips"].items()) or "none")
                     + f" | {f'{min(rc)}–{max(rc)}' if rc else '—'} |")
        if ov:
            L.append("")
            L.append("Golden houses shared with the smallest N (predicted): " + ", ".join(f"{k} {v}" for k, v in ov.items()) + ".")
    if "explicit" in s["tracks"]:
        L += ["", "## Explicit track — candidates (the LLM writes these requirements: acceptance is known after generation)", ""]
        for n, e in report["per_N"].items():
            x = e["explicit"]
            if "copied" in x:
                L.append(f"- N={n}: copied ({x['copied']} instances).")
                continue
            rows = x["candidates"]
            L.append(f"- N={n}: {x['start']} instances to start from, {x['new_needed']} new; next candidates "
                     f"(house: rooms / windows / adjacent room pairs / object types / floor + wall materials): "
                     + ", ".join(f"{r['house']} ({r['rooms']}/{r['windows']}/{r['adjacent_pairs']}/{r['object_types']}/"
                                 f"{r['floor_materials']}+{r['wall_materials']})" for r in rows[:x['new_needed'] + 5])
                     + (f" … ({len(rows)} listed in design_report.json)" if len(rows) > x["new_needed"] + 5 else "") + ".")
    b = report["llm_budget"]
    L += ["", "## LLM budget", "", f"About {b['calls']} calls to `{b['model']}`, roughly {b['tokens_rough'] / 1e6:.2f}M tokens "
          "(explicit: ~1.05 calls per new instance; implicit: the simulated calls)."]
    first = pool[0] if pool else None
    if first:
        n0 = min(s["N"])
        rng = random.Random(s["seed"])
        with contextlib.redirect_stdout(io.StringIO()):
            sel = sample_implicit_predicates(enumerate_candidate_predicates(first), make_category_quotas(n0), rng, crossfill=True)
        L += ["", f"## Preview — first golden candidate train_{first['house_index']}", "",
              "Feature summary the explicit prompt shows the LLM:", "", "```", format_for_prompt(first)[:1800], "```", "",
              f"Implicit requirements drawn for N={n0} (the LLM writes one lifestyle sentence for each):", ""]
        L += [f"- {CATEGORY_DISPLAY.get(c, c)}: {predicate_description(pr)}" for c, pr in sel]
    (out / "design_report.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out / 'design_report.md'} and design_report.json")


if __name__ == "__main__":
    main()
