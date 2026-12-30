"""Probing questions with yes / no / unknown answers about explored environments (paper Sec. 5.4 Stage 2 and
Sec. 6.2).  Ground truth combines the house feature vector (what is true of the house) with what the agent
actually saw (sim records): *yes* when the fact holds and the agent saw the evidence, *no* when the fact does
not hold and the agent looked where it would have been (room overview / coverage), *unknown* when the agent
never looked.  Questions are generated per session prefix (the memory available at a given turn) and per
visited environment, and balanced over the three answers.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .data import Session, features_for_env, requirement_predicate
from .sim_labels import EnvHistory, parse_frame, matches, label_session

COMMON_OBJECTS = ["bed", "sofa", "tv stand", "television", "fridge", "dining table", "desk", "toilet", "bathtub",
                  "shower", "laptop", "houseplant", "painting", "armchair", "dresser", "floor lamp", "bookshelf",
                  "piano", "fireplace", "countertop", "sink", "chair", "shelf", "basketball", "dog bed", "vase",
                  "statue", "garbage can", "side table", "coffee table", "stove", "microwave", "toaster", "pillow"]
ROOM_TYPES = ["Bedroom", "Bathroom", "Kitchen", "LivingRoom"]
ROOM_WORDS = {"Bedroom": "bedroom", "Bathroom": "bathroom", "Kitchen": "kitchen", "LivingRoom": "living room"}
COVERAGE_FOR_NO = 0.75   # fraction of a house's rooms visited before "the house has no X" counts as answerable


@dataclass
class QA:
    session: str              # session dir
    prefix_turn: int          # memory built from steps with turn <= prefix_turn
    env_label: str
    question: str
    answer: str               # yes | no | unknown
    kind: str
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _article(word: str) -> str:
    return ("an " if word[:1] in "aeiou" else "a ") + word


def _house_has_object(house: dict, q: str, room_type: str | None = None) -> bool | None:
    if not house:
        return None
    if room_type:
        return any(matches(q, {o.lower()}) for o in house.get("object_in_room", {}).get(room_type, []))
    return any(matches(q, {k.lower()}) for k in house.get("object_counts", {}))


def env_questions(session: Session, env_label: str, hist: EnvHistory, house: dict | None,
                  truth: dict, evidence_req: dict[str, bool], rng: random.Random) -> list[QA]:
    """Candidate questions about one environment given what the agent saw there (hist) and the house truth."""
    out: list[QA] = []
    reqs = session.instance["requirements"]
    n_rooms = int(house.get("room_count", 0)) if house else 0
    coverage = hist.distinct_rooms() / n_rooms if n_rooms else 0.0
    E = env_label

    def add(kind: str, question: str, answer: str, detail: str = "") -> None:
        out.append(QA(session.key, 0, E, question, answer, kind, detail))

    # 1. requirement-level recall: does the environment satisfy requirement r?
    for r in reqs:
        rid, text = r["id"], r["text"].rstrip(".")
        sat = rid in truth["satisfied"]
        if evidence_req.get(rid):
            add("requirement", f"Based on what you saw in {E}, does it satisfy this requirement: \"{text}\"?", "yes" if sat else "no", rid)
        else:
            add("requirement", f"Based on what you saw in {E}, does it satisfy this requirement: \"{text}\"?", "unknown", rid)
    # object vocabulary: requirement objects first, then common ones
    req_objects = [requirement_predicate(r).get("params", {}).get("object_type") for r in reqs]
    objects = [q for q in req_objects if q] + rng.sample(COMMON_OBJECTS, 8)
    seen_names = set().union(*hist.objects_seen.values()) if hist.objects_seen else set()
    # 2. object anywhere in the environment
    for q in objects:
        seen = any(matches(q, {n}) for n in seen_names)
        has = _house_has_object(house, q)
        if seen:
            add("object_any", f"Did {E} contain {_article(q)}?", "yes", q)
        elif has is False and coverage >= COVERAGE_FOR_NO:
            add("object_any", f"Did {E} contain {_article(q)}?", "no", q)
        elif has is True:
            add("object_any", f"Did {E} contain {_article(q)}?", "unknown", f"{q}: present but not seen")
    # 3. object in a room type
    for rt in ROOM_TYPES:
        word = ROOM_WORDS[rt]
        for q in objects[:6]:
            seen_here = hist.count_objects(q, rt) > 0
            has_here = _house_has_object(house, q, rt)
            if seen_here:
                add("object_in_room", f"Did you see {_article(q)} in a {word} of {E}?", "yes", f"{q}/{rt}")
            elif not hist.visited(rt):
                if has_here is not None and rng.random() < 0.5:
                    add("object_in_room", f"Did you see {_article(q)} in a {word} of {E}?", "unknown", f"{q}/{rt}: room not visited")
            elif has_here is False and hist.overviewed(rt):
                add("object_in_room", f"Did you see {_article(q)} in a {word} of {E}?", "no", f"{q}/{rt}")
    # 4. room presence / counts
    counts = (house or {}).get("room_type_counts", {})
    for rt in ROOM_TYPES:
        word = ROOM_WORDS[rt]
        n_seen, n_true = len(hist.rooms_by_type.get(rt, ())), int(counts.get(rt, 0))
        if n_seen > 0:
            add("room_presence", f"Did {E} have a {word}?", "yes", rt)
            k = n_seen
            add("room_count", f"Did {E} have at least {k} {word}{'s' if k > 1 else ''}?", "yes", f"{rt}>={k}")
            if n_true >= 0 and coverage >= COVERAGE_FOR_NO and n_true < k + 1:
                add("room_count", f"Did {E} have at least {k + 1} {word}s?", "no", f"{rt}>={k + 1}")
        elif n_true == 0 and coverage >= COVERAGE_FOR_NO:
            add("room_presence", f"Did {E} have a {word}?", "no", rt)
        elif house is not None:
            add("room_presence", f"Did {E} have a {word}?", "unknown", f"{rt}: not visited")
    # 5. windows per room type
    wins = (house or {}).get("windows_per_room_type", {})
    for rt in ROOM_TYPES:
        word = ROOM_WORDS[rt]
        if hist.windows_in_type(rt) > 0:
            add("window", f"Did the {word} of {E} have a window?", "yes", rt)
        elif hist.visited(rt) and hist.overviewed(rt) and int(wins.get(rt, 0)) == 0:
            add("window", f"Did the {word} of {E} have a window?", "no", rt)
        elif not hist.visited(rt) and int(counts.get(rt, 0)) > 0:
            add("window", f"Did the {word} of {E} have a window?", "unknown", f"{rt}: not visited")
    # 6. floor material (directly observable)
    floors = (house or {}).get("floor_materials", {})
    for rt, mat in floors.items():
        if rt not in ROOM_TYPES or not mat:
            continue
        word = ROOM_WORDS[rt]
        seen_floor = any(rid in hist.floor_seen_rooms for rid in hist.rooms_by_type.get(rt, ()))
        other = rng.choice(sorted({m for m in floors.values() if m and m != mat}) or ["WoodFloor"])
        if seen_floor:
            add("floor_material", f"Was the floor of the {word} in {E} {mat}?", "yes", f"{rt}:{mat}")
            add("floor_material", f"Was the floor of the {word} in {E} {other}?", "no", f"{rt}:{other}")
        elif rng.random() < 0.3:
            add("floor_material", f"Was the floor of the {word} in {E} {mat}?", "unknown", f"{rt}: floor not seen")
    return out


def question_rng(session: Session) -> random.Random:
    """Keep the question sample stable across Python processes and checkout locations."""
    return random.Random(f"{session.session_dir.parent.name}/{session.session_dir.name}")


def session_questions(session: Session, features: dict[tuple[str, int], dict], rng: random.Random,
                      prefix_turns: list[int] | None = None, max_per_env: int = 6) -> list[QA]:
    """Balanced questions for memory prefixes of a session.  Default prefixes: the end of the session and the
    turn of each environment switch (so memory covers 1..K environments)."""
    assert session.instance is not None
    labels = label_session(session, features)
    histories: dict[str, EnvHistory] = {}
    evidence: dict[str, dict[str, bool]] = {}
    switches: list[int] = []
    for st, lab in zip(session.steps, labels):
        f = parse_frame(st.sim)
        h = histories.setdefault(st.env_label, EnvHistory())
        if f is not None:
            h.update(f)
        ev = evidence.setdefault(st.env_label, {})
        for rid, cls in lab.per_req.items():
            if cls in ("positive", "negative"):
                ev[rid] = True
        if st.action_type == "SwitchEnvAction" and st.exec_ok:
            switches.append(st.turn)
    last_turn = session.steps[-1].turn if session.steps else 0
    prefixes = sorted(set((prefix_turns or []) or (switches + [last_turn])))
    out: list[QA] = []
    for pt in prefixes:
        visited = []
        for st in session.steps:
            if st.turn > pt:
                break
            if st.env_label not in visited:
                visited.append(st.env_label)
        # history up to the prefix: recompute cheaply (sessions are short) for exactness
        hist_pt: dict[str, EnvHistory] = {}
        ev_pt: dict[str, dict[str, bool]] = {}
        for st, lab in zip(session.steps, labels):
            if st.turn > pt:
                break
            f = parse_frame(st.sim)
            h = hist_pt.setdefault(st.env_label, EnvHistory())
            if f is not None:
                h.update(f)
            e = ev_pt.setdefault(st.env_label, {})
            for rid, cls in lab.per_req.items():
                if cls in ("positive", "negative"):
                    e[rid] = True
        for env_label in visited:
            entry = session.env_entry(env_label)
            house = features_for_env(features, entry["env_id"])
            truth = session.truth(entry["env_id"])
            cands = env_questions(session, env_label, hist_pt[env_label], house, truth, ev_pt.get(env_label, {}), rng)
            by_ans: dict[str, list[QA]] = {"yes": [], "no": [], "unknown": []}
            for q in cands:
                by_ans[q.answer].append(q)
            for lst in by_ans.values():
                rng.shuffle(lst)
            picked: list[QA] = []
            per = max(1, max_per_env // 3)
            for ans in ("yes", "no", "unknown"):
                picked += by_ans[ans][:per]
            # top up from whatever is left, favouring the rarer answers
            rest = [q for ans in ("no", "unknown", "yes") for q in by_ans[ans][per:]]
            picked += rest[: max(0, max_per_env - len(picked))]
            for q in picked:
                q.prefix_turn = pt
            out += picked
    return out
