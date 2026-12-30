"""Oracle verdict records from simulator ground truth (MeMento training targets).

For every session, environment and prefix length n (the first n steps the agent spent in that environment), one verdict
per requirement:
  confirmed   the requirement holds in the house and the agent has seen the evidence
  ruled_out   the requirement fails and the evidence is a reliable map fact (room counts / types, areas, adjacency, doors)
  doubtful    the requirement fails and the evidence is perceptual (object absent from an explored room, material, window)
  unchecked   no evidence yet
Map-readable predicates are evidenced from the first step in the house: the minimap labels every room with its type and
area and marks the doors.  Perceptual predicates follow the Stage-1 label machinery (sim_labels.label_session: first
positive / negative sighting).  Evidence phrases are templated from the house feature vector; `seen` lists the room types
visited and a few notable objects.

Written to <feature cache dir>/oracle.json:
  {"env_order": [...], "req_ids": [...], "envs": {label: {"n": N, "turns": [...], "verdict": [[code per req] per prefix],
   "evidence": {rid: phrase}, "seen": [summary per prefix], "is_golden": bool, "truth_sat": [rid...]}}}
Codes: 0 unchecked, 1 confirmed, 2 ruled_out, 3 doubtful.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .data import Session, camel_to_words, features_for_env, requirement_predicate
from .sim_labels import EnvHistory, parse_frame, label_session, matches
from .config import MEMENTO_WORK

CODES = ("unchecked", "confirmed", "ruled_out", "doubtful")
WORDS = {"confirmed": "confirmed", "ruled_out": "ruled out", "doubtful": "doubtful", "unchecked": "unchecked"}
MAP_LEVEL = {"total_room_count_gte", "num_rooms_of_type_gte", "num_rooms_of_type_eq", "room_area_gte", "max_room_area_gte",
             "total_floor_area_gte", "rooms_adjacent", "bedroom_not_adjacent_to", "room_has_n_connections_gte"}
ROOM_WORD = {"Bedroom": "bedroom", "Bathroom": "bathroom", "Kitchen": "kitchen", "LivingRoom": "living room"}
NOTABLE = ["bed", "sofa", "tv", "television", "fridge", "dining table", "desk", "toilet", "bathtub", "shower", "laptop",
           "houseplant", "painting", "armchair", "dresser", "floor lamp", "bookshelf", "piano", "fireplace", "countertop",
           "sink", "chair", "stove", "microwave", "window", "clothes dryer", "washing machine", "basketball", "dog bed", "vase"]
_TRAIL_NUM = re.compile(r"\s*\d+\s*$")


def room_word(rt: str | None) -> str:
    return ROOM_WORD.get(rt or "", camel_to_words(rt) or "room")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 or word.endswith('s') else 's'}"


def _obj_word(name: str) -> str:
    """'countertop l 4x8' -> 'countertop', 'bed meldal 2' -> 'bed meldal', 'tvstand' -> 'tv stand'."""
    words = [w for w in name.replace("_", " ").split() if len(w) > 1 and not any(ch.isdigit() for ch in w)]
    out = " ".join(words).strip() or name.strip()
    return out.replace("tvstand", "tv stand")


def _k(params: dict, default: int = 1) -> int:
    try:
        return int(params.get("k", default))
    except (TypeError, ValueError):
        return default


def map_evidence(pred: dict, sat: bool, house: dict | None) -> str:
    """Phrase for a map-readable predicate (true house facts, as the agent can read them off the minimap)."""
    t, p = pred.get("type", ""), pred.get("params", {}) or {}
    rt = p.get("room_type", "")
    h = house or {}
    counts = h.get("room_type_counts") or {}
    areas = h.get("room_areas") or {}
    if t == "total_room_count_gte":
        return f"{_plural(int(h.get('room_count', 0)), 'room')} on map"
    if t in ("num_rooms_of_type_gte", "num_rooms_of_type_eq"):
        return f"{_plural(int(counts.get(rt, 0)), room_word(rt))} on map"
    if t == "room_area_gte":
        a = areas.get(rt) or []
        return f"{room_word(rt)} {max(a):.0f} m² on map" if a else f"no {room_word(rt)} on map"
    if t == "max_room_area_gte":
        if rt and rt != "any":
            a = areas.get(rt) or []
            return f"largest {room_word(rt)} {max(a):.0f} m² on map" if a else f"no {room_word(rt)} on map"
        allv = [x for v in areas.values() for x in v]
        return f"largest room {max(allv):.0f} m² on map" if allv else "map read"
    if t == "total_floor_area_gte":
        return f"total area {float(h.get('total_floor_area', 0)):.0f} m² on map"
    if t == "rooms_adjacent":
        t1, t2 = p.get("room_type_1", p.get("type1", "")), p.get("room_type_2", p.get("type2", ""))
        return f"{room_word(t1)} {'next to' if sat else 'not next to'} {room_word(t2)} on map"
    if t == "bedroom_not_adjacent_to":
        return f"bedroom {'not next to' if sat else 'next to'} {room_word(p.get('room_type', ''))} on map"
    if t == "room_has_n_connections_gte":
        n = int((h.get("doors_per_room_type") or {}).get(rt, 0))
        return f"{room_word(rt)} has {_plural(n, 'door')} on map"
    return "map read"


def perception_evidence(pred: dict, sat: bool, hist: EnvHistory, house: dict | None) -> str:
    """Phrase for a perceptual predicate at the moment its evidence was first seen."""
    t, p = pred.get("type", ""), pred.get("params", {}) or {}
    rt, q = p.get("room_type", ""), p.get("object_type", "")
    mat = p.get("material", "")
    if t == "has_object_type":
        return f"{q} seen"
    if t == "has_object_in_room":
        return f"{q} seen in {room_word(rt)}" if sat else f"{room_word(rt)} seen, no {q}"
    if t in ("object_count_gte", "object_count_in_room_gte"):
        n = hist.count_objects(q, rt if t == "object_count_in_room_gte" and rt else None)
        return f"{_plural(n, q)} seen" + (f" in {room_word(rt)}" if t == "object_count_in_room_gte" and rt else "")
    if t in ("windows_in_room_gte", "room_has_window"):
        n = hist.windows_in_type(rt)
        return f"{_plural(n, 'window')} in {room_word(rt)}" if sat else f"{room_word(rt)} seen, no window"
    if t == "total_windows_gte":
        n = sum(len(v) for v in hist.windows_by_room.values())
        return f"{_plural(n, 'window')} seen"
    if t == "floor_material_in_room":
        return f"{room_word(rt)} floor looks like {mat}" if sat else f"{room_word(rt)} floor differs from {mat}"
    if t == "wall_material_in_room":
        return f"walls look like {mat}" if sat else f"walls differ from {mat}"
    if t == "ceiling_material":
        return f"ceiling looks like {mat}" if sat else f"ceiling differs from {mat}"
    if t == "light_count_gte":
        return f"{_plural(len(hist.lights_seen), 'light')} seen"
    return "seen"


def seen_summary(hist: EnvHistory, req_objects: list[str]) -> str:
    rooms = []
    for rt in ("Kitchen", "LivingRoom", "Bedroom", "Bathroom"):
        n = len(hist.rooms_by_type.get(rt, ()))
        if n:
            rooms.append(_plural(n, room_word(rt)) if n > 1 else room_word(rt))
    for rt, ids in hist.rooms_by_type.items():
        if rt not in ROOM_WORD and ids:
            rooms.append(room_word(rt))
    names: dict[str, int] = {}
    for oid, ns in hist.objects_seen.items():
        for n in ns:
            names[n] = names.get(n, 0) + 1
    picked: list[str] = []
    for q in req_objects + NOTABLE:
        for n in names:
            w = _obj_word(n)
            if matches(q, {n}) and w not in picked:
                picked.append(w)
                break
        if len(picked) >= 5:
            break
    out = ", ".join(rooms) if rooms else "no room identified"
    if picked:
        out += "; " + ", ".join(picked[:5])
    return out


def render_record(req_ids: list[str], verdict: list[int], evidence: dict[str, str], seen: str) -> str:
    """Per-requirement record text, the reconstruction target: `r01 confirmed (…); r02 unchecked; …; seen: …`."""
    parts = []
    for rid, c in zip(req_ids, verdict):
        word = WORDS[CODES[c]]
        ev = evidence.get(rid, "") if c else ""
        parts.append(f"{rid} {word} ({ev})" if ev else f"{rid} {word}")
    return "; ".join(parts) + f"; seen: {seen}"


def render_record_grouped(req_ids: list[str], verdict: list[int], evidence: dict[str, str], seen: str) -> str:
    """v3-style grouped rendering (confirmed …; ruled out …; doubtful …; unchecked …; seen: …)."""
    groups = {c: [] for c in (1, 2, 3, 0)}
    for rid, c in zip(req_ids, verdict):
        groups[c].append(rid)
    parts = []
    for c, label in ((1, "confirmed"), (2, "ruled out"), (3, "doubtful")):
        ids = groups[c]
        parts.append(f"{label} " + ", ".join(f"{r} ({evidence[r]})" if evidence.get(r) else r for r in ids) if ids else f"{label} none")
    parts.append("unchecked " + " ".join(groups[0]) if groups[0] else "unchecked none")
    return "; ".join(parts) + f"; seen: {seen}"


def build_oracle(session: Session, features: dict[tuple[str, int], dict]) -> dict:
    assert session.instance is not None
    reqs = session.instance["requirements"]
    req_ids = [r["id"] for r in reqs]
    preds = {r["id"]: requirement_predicate(r) for r in reqs}
    req_objects = [p.get("params", {}).get("object_type") for p in preds.values()]
    req_objects = [q for q in req_objects if q]
    labels = label_session(session, features)
    hists: dict[str, EnvHistory] = {}
    verdict_now: dict[str, list[int]] = {}
    evidence: dict[str, dict[str, str]] = {}
    out_envs: dict[str, dict] = {}
    for st, lab in zip(session.steps, labels):
        e = st.env_label
        if e not in out_envs:
            truth = session.truth(st.env_id)
            house = features_for_env(features, st.env_id)
            hists[e] = EnvHistory()
            verdict_now[e] = [0] * len(req_ids)
            evidence[e] = {}
            out_envs[e] = {"n": 0, "turns": [], "verdict": [], "seen": [], "is_golden": bool(st.is_golden),
                           "truth_sat": sorted(truth["satisfied"]), "env_id": st.env_id, "_truth": truth, "_house": house}
            # map-readable facts are visible from the first step in the house
            for j, rid in enumerate(req_ids):
                pred = preds[rid]
                if pred.get("type") in MAP_LEVEL:
                    sat = rid in truth["satisfied"]
                    verdict_now[e][j] = 1 if sat else 2
                    evidence[e][rid] = map_evidence(pred, sat, house)
        rec = out_envs[e]
        truth, house = rec["_truth"], rec["_house"]
        f = parse_frame(st.sim)
        if f is not None:
            hists[e].update(f)
        for j, rid in enumerate(req_ids):
            if verdict_now[e][j] or preds[rid].get("type") in MAP_LEVEL:
                continue
            cls = lab.per_req.get(rid, "irrelevant")
            if cls == "positive":
                verdict_now[e][j] = 1
                evidence[e][rid] = perception_evidence(preds[rid], True, hists[e], house)
            elif cls == "negative":
                verdict_now[e][j] = 3
                evidence[e][rid] = perception_evidence(preds[rid], False, hists[e], house)
        rec["n"] += 1
        rec["turns"].append(st.turn)
        rec["verdict"].append(list(verdict_now[e]))
        rec["seen"].append(seen_summary(hists[e], req_objects))
    for e, rec in out_envs.items():
        rec.pop("_truth"); rec.pop("_house")
        rec["evidence"] = evidence[e]
    return {"session_dir": str(session.session_dir), "instance_id": session.instance_id, "env_order": session.env_order(),
            "req_ids": req_ids, "envs": out_envs}


def oracle_record(oracle: dict, env: str, n: int | None = None, grouped: bool = False) -> tuple[str, list[int]]:
    """Record text (and verdict codes) of environment `env` after its first n steps (default: all)."""
    rec = oracle["envs"][env]
    n = rec["n"] if n is None else max(1, min(n, rec["n"]))
    v = rec["verdict"][n - 1]
    fn = render_record_grouped if grouped else render_record
    return fn(oracle["req_ids"], v, rec["evidence"], rec["seen"][n - 1]), v


def best_env(oracle: dict, envs: list[str] | None = None) -> tuple[str | None, list[str]]:
    """Oracle decision rule over full visits: most confirmed, no ruled out; ties -> (None, tied labels)."""
    envs = envs or oracle["env_order"]
    scored = []
    for e in envs:
        rec = oracle["envs"][e]
        v = rec["verdict"][-1]
        scored.append((-(v.count(1)), v.count(2) > 0, v.count(3), e))
    ok = [s for s in scored if not s[1]]
    if not ok:
        return None, []
    ok.sort()
    top = [s for s in ok if s[0] == ok[0][0] and s[2] == ok[0][2]]
    return (top[0][3], [s[3] for s in top]) if len(top) == 1 else (None, [s[3] for s in top])


def main() -> None:
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from memento.config import REPO_ROOT
    from memento.data import load_features, load_instances, load_session
    from memento.train_selector import read_index

    p = argparse.ArgumentParser()
    p.add_argument("--features", default=str(MEMENTO_WORK / "features"))
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "train"))
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    instances = load_instances(a.data_dir)
    houses = load_features(a.data_dir)
    rows = read_index(Path(a.features))[: a.limit]
    stats = {"sessions": 0, "envs": 0, "codes": [0, 0, 0, 0], "map_level": 0, "decided": 0, "golden_best": 0}
    for r in rows:
        s = load_session(r["session_dir"], instances)
        o = build_oracle(s, houses)
        (Path(r["cache_dir"]) / "oracle.json").write_text(json.dumps(o))
        stats["sessions"] += 1
        for e, rec in o["envs"].items():
            stats["envs"] += 1
            for c in rec["verdict"][-1]:
                stats["codes"][c] += 1
        best, tied = best_env(o)
        if best:
            stats["decided"] += 1
            stats["golden_best"] += int(o["envs"][best]["is_golden"])
    print(json.dumps(stats))
    o_last = o
    e0 = o_last["env_order"][0]
    print("example:", oracle_record(o_last, e0)[0])
    print("grouped:", oracle_record(o_last, e0, grouped=True)[0])


if __name__ == "__main__":
    main()
