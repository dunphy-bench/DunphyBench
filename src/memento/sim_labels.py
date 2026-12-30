"""Four-class step relevance labels from simulator ground truth (paper Sec. 5.4, Stage 1).

For every step of a session and every requirement r of its instance, the step is
  positive    the frame shows evidence that r IS satisfied in the current environment
  negative    the frame shows evidence that r is NOT satisfied
  unknown     the frame is about r (right room / object class in view) but inconclusive
  irrelevant  nothing in the frame bears on r
The step's label is the highest-priority class over the requirements (positive > negative > unknown >
irrelevant).  Evidence comes from the engine's `sim` record (room the agent stands in, objects in frame with
their pixel coverage and AI2-THOR's `visible` flag) plus the environment's ground truth (the instance lists
which requirements each house satisfies) and cumulative per-environment history (rooms visited, distinct
objects / windows / doorways seen), so count predicates become positive once the count is reached.

Object names follow the task generator's normalisation (asset id -> 'tv stand 222') and are matched like
verify_predicate._obj_count (substring either way), with the camel-case AI2-THOR type ('TVStand' -> 'tv
stand') as a second name.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import LABEL_CLASSES
from .data import Session, camel_to_words, requirement_predicate

CLASS_ID = {c: i for i, c in enumerate(LABEL_CLASSES)}
EVIDENCE_PX = 0.002        # an object is "in frame" if it covers >= 0.2% of the image or AI2-THOR flags it visible
FLOOR_SEEN_PX = 0.05       # floor material readable
OVERVIEW_FLOOR_PX = 0.12   # a frame with this much of the current room's floor counts as a room overview
WALL_SEEN_PX = 0.15
CEILING_SEEN_PX = 0.03
LIGHT_WORDS = ("lamp", "light", "chandelier", "sconce")
STRUCTURAL = {"Wall", "Floor", "Ceiling", "Doorway", "Doorframe", "Window", None}


def obj_names(o: dict) -> set[str]:
    names = set()
    if o.get("name"):
        names.add(o["name"].lower())
    if o.get("type"):
        names.add(camel_to_words(o["type"]))
    return names


def matches(query: str, names: set[str]) -> bool:
    q = (query or "").lower().strip()
    if not q:
        return False
    return any(q in n or n in q for n in names)


@dataclass
class Frame:
    """What one sim record says about the frame."""
    room_id: str | None
    room_type: str | None
    objects: list[dict]                       # in-frame objects (px >= EVIDENCE_PX or visible), non-structural
    floor_px: float                           # floor of the current room
    wall_px: float
    ceiling_px: float
    windows: list[dict]
    doorways: list[dict]
    lights: list[dict]

    @property
    def overview(self) -> bool:
        return self.floor_px >= OVERVIEW_FLOOR_PX

    def objects_matching(self, query: str) -> list[dict]:
        return [o for o in self.objects if matches(query, obj_names(o))]


def parse_frame(sim: dict | None) -> Frame | None:
    if not sim or "objects" not in sim:
        return None
    room = sim.get("room") or {}
    room_id, room_type = room.get("id"), room.get("type")
    objects, windows, doorways, lights = [], [], [], []
    floor_px = wall_px = ceiling_px = 0.0
    for o in sim["objects"]:
        t, px = o.get("type"), float(o.get("px") or 0.0)
        in_frame = px >= EVIDENCE_PX or bool(o.get("vis"))
        if t == "Floor":
            if o.get("id") == room_id:
                floor_px += px
            continue
        if t == "Wall":
            wall_px += px
            continue
        if t == "Ceiling":
            ceiling_px += px
            continue
        if not in_frame:
            continue
        if t == "Window":
            windows.append(o)
        elif t in ("Doorway", "Doorframe"):
            doorways.append(o)
        else:
            objects.append(o)
            if any(w in n for n in obj_names(o) for w in LIGHT_WORDS):
                lights.append(o)
    return Frame(room_id, room_type, objects, floor_px, wall_px, ceiling_px, windows, doorways, lights)


@dataclass
class EnvHistory:
    """Cumulative evidence inside one environment (reset when the agent enters another one)."""
    rooms_by_type: dict[str, set[str]] = field(default_factory=dict)     # room type -> room ids visited
    overview_rooms: dict[str, set[str]] = field(default_factory=dict)    # room type -> room ids seen in overview
    objects_seen: dict[str, set[str]] = field(default_factory=dict)      # object id -> names (distinct ids)
    objects_in_room_type: dict[str, set[str]] = field(default_factory=dict)  # room type -> object ids seen while inside
    windows_by_room: dict[str, set[str]] = field(default_factory=dict)   # room id -> window ids
    doorways_by_room: dict[str, set[str]] = field(default_factory=dict)  # room id -> doorway ids
    lights_seen: set[str] = field(default_factory=set)
    room_sequence: list[tuple[str, str]] = field(default_factory=list)   # (room id, type) per step
    floor_seen_rooms: set[str] = field(default_factory=set)

    def update(self, f: Frame) -> None:
        if f.room_id and f.room_type:
            self.rooms_by_type.setdefault(f.room_type, set()).add(f.room_id)
            if f.overview:
                self.overview_rooms.setdefault(f.room_type, set()).add(f.room_id)
            if f.floor_px >= FLOOR_SEEN_PX:
                self.floor_seen_rooms.add(f.room_id)
            self.room_sequence.append((f.room_id, f.room_type))
            for w in f.windows:
                self.windows_by_room.setdefault(f.room_id, set()).add(w["id"])
            for d in f.doorways:
                self.doorways_by_room.setdefault(f.room_id, set()).add(d["id"])
        for o in f.objects:
            self.objects_seen.setdefault(o["id"], set()).update(obj_names(o))
            if f.room_type:
                self.objects_in_room_type.setdefault(f.room_type, set()).add(o["id"])
        for l in f.lights:
            self.lights_seen.add(l["id"])

    def count_objects(self, query: str, room_type: str | None = None) -> int:
        ids = self.objects_in_room_type.get(room_type, set()) if room_type else set(self.objects_seen)
        return sum(1 for oid in ids if matches(query, self.objects_seen.get(oid, set())))

    def windows_in_type(self, room_type: str) -> int:
        return sum(len(self.windows_by_room.get(rid, ())) for rid in self.rooms_by_type.get(room_type, ()))

    def distinct_rooms(self) -> int:
        return sum(len(v) for v in self.rooms_by_type.values())

    def visited(self, room_type: str) -> bool:
        return bool(self.rooms_by_type.get(room_type))

    def overviewed(self, room_type: str) -> bool:
        return bool(self.overview_rooms.get(room_type))


def _k(params: dict, default: int = 1) -> int:
    try:
        return int(params.get("k", default))
    except (TypeError, ValueError):
        return default


def label_requirement(pred: dict, sat: bool, f: Frame, h: EnvHistory, prev_room: tuple[str, str] | None,
                      house: dict | None) -> tuple[str, str, object]:
    """Class, a short reason and an evidence key for one requirement at one step (h already includes this frame).
    The key names the piece of evidence (room id, object id, ...); label_session turns repeated evidence into 'unknown'
    so that positive / negative marks the step where a fact was first established."""
    t, p = pred.get("type", ""), pred.get("params", {}) or {}
    rt = p.get("room_type", "")
    in_room = f.room_type is not None and f.room_type == rt

    def conclude(evidence_positive: bool, key: object = None) -> tuple[str, str, object]:
        if evidence_positive and sat:
            return "positive", "supports", key
        if not evidence_positive and not sat:
            return "negative", "contradicts", key
        return "unknown", "conflict", None

    def direct(key: object) -> tuple[str, str, object]:
        """The frame shows the fact itself (material, window...): it supports r iff r holds."""
        return ("positive", "observed", key) if sat else ("negative", "observed", key)

    # room counts
    if t in ("num_rooms_of_type_gte", "num_rooms_of_type_eq"):
        if not in_room:
            return "irrelevant", "", None
        cnt, k = len(h.rooms_by_type.get(rt, ())), _k(p)
        if t == "num_rooms_of_type_gte":
            return (conclude(True, ("rooms", cnt)) if cnt >= k else ("unknown", f"{cnt}/{k} {rt}s seen", None))
        if cnt > k:
            return ("negative", f"{cnt} > {k} {rt}s", ("rooms", cnt)) if not sat else ("unknown", "conflict", None)
        return "unknown", f"{cnt}/{k} {rt}s seen", None
    if t == "total_room_count_gte":
        new_room = bool(f.room_id) and sum(1 for r in h.room_sequence if r[0] == f.room_id) == 1
        if not new_room:
            return "irrelevant", "", None
        return conclude(True, ("rooms", h.distinct_rooms())) if h.distinct_rooms() >= _k(p) else ("unknown", f"{h.distinct_rooms()} rooms seen", None)
    # dimensions
    if t in ("room_area_gte", "max_room_area_gte"):
        any_type = t == "max_room_area_gte" and p.get("room_type", "any") == "any"
        if not (any_type or in_room) or not f.overview:
            return "irrelevant", "", None
        n_rooms = len((house or {}).get("room_areas", {}).get(rt, [])) if house and not any_type else 0
        if sat and (any_type or n_rooms == 1):
            return "positive", "room overview", f.room_id
        return ("negative", "room overview", f.room_id) if not sat else ("unknown", "several rooms of that type", None)
    if t in ("total_floor_area_gte", "bbox_width_gte"):
        return "irrelevant", "map-level", None
    # windows
    if t in ("windows_in_room_gte", "room_has_window"):
        k = _k(p) if t == "windows_in_room_gte" else 1
        if not in_room:
            return "irrelevant", "", None
        n = h.windows_in_type(rt)
        if n >= k:
            return conclude(True, ("win", f.room_id, n))
        if f.windows:
            return "unknown", f"{n}/{k} windows", None
        if f.overview and not sat:
            return "negative", "overview, no window", ("win", f.room_id)
        return "unknown", "in room, no window in frame", None
    if t == "total_windows_gte":
        if not f.windows:
            return "irrelevant", "", None
        n = sum(len(v) for v in h.windows_by_room.values())
        return conclude(True, ("win", n)) if n >= _k(p) else ("unknown", f"{n} windows seen", None)
    # objects
    q = p.get("object_type", "")
    if t == "has_object_type":
        here = f.objects_matching(q)
        return conclude(True, tuple(sorted(o["id"] for o in here))) if here else ("irrelevant", "", None)
    if t == "has_object_in_room":
        here = f.objects_matching(q)
        if in_room and here:
            return conclude(True, tuple(sorted(o["id"] for o in here)))
        if in_room and f.overview and not sat:
            return "negative", "overview without object", ("noobj", f.room_id)
        if here:
            return "unknown", "object seen outside the named room type", None
        return "irrelevant", "", None
    if t in ("object_count_gte", "object_count_in_room_gte"):
        if not f.objects_matching(q):
            return "irrelevant", "", None
        n = h.count_objects(q, rt if t == "object_count_in_room_gte" and rt else None)
        return conclude(True, ("count", n)) if n >= _k(p) else ("unknown", f"{n}/{_k(p)} seen", None)
    # connectivity
    if t == "rooms_adjacent":
        t1, t2 = p.get("room_type_1", p.get("type1", "")), p.get("room_type_2", p.get("type2", ""))
        if f.room_type in (t1, t2) and prev_room and prev_room[0] != f.room_id and {prev_room[1], f.room_type} == {t1, t2}:
            return conclude(True, (prev_room[0], f.room_id))   # walked from one into the other
        if f.room_type in (t1, t2) and f.doorways:
            return "unknown", "doorway in view", None
        return "irrelevant", "", None
    if t == "bedroom_not_adjacent_to":
        other = p.get("room_type", "")
        if f.room_type in ("Bedroom", other) and prev_room and prev_room[0] != f.room_id and {prev_room[1], f.room_type} == {"Bedroom", other}:
            return ("negative", "walked between them", (prev_room[0], f.room_id)) if not sat else ("unknown", "conflict", None)
        if f.room_type == "Bedroom" and f.doorways:
            return "unknown", "doorway in view", None
        return "irrelevant", "", None
    if t == "room_has_n_connections_gte":
        if not in_room:
            return "irrelevant", "", None
        n = len(h.doorways_by_room.get(f.room_id or "", ()))
        if n >= _k(p):
            return conclude(True, ("doors", f.room_id, n))
        return ("unknown", f"{n} doorways", None) if f.doorways else ("irrelevant", "", None)
    # materials
    if t == "floor_material_in_room":
        return direct(("floor", f.room_id)) if in_room and f.floor_px >= FLOOR_SEEN_PX else ("irrelevant", "", None)
    if t == "wall_material_in_room":
        if f.wall_px < WALL_SEEN_PX:
            return "irrelevant", "", None
        return ("positive", "walls in view", "walls") if sat else ("unknown", "walls in view", None)
    if t == "ceiling_material":
        return direct("ceiling") if f.ceiling_px >= CEILING_SEEN_PX else ("irrelevant", "", None)
    if t == "light_count_gte":
        if not f.lights:
            return "irrelevant", "", None
        return conclude(True, ("lights", len(h.lights_seen))) if len(h.lights_seen) >= _k(p) else ("unknown", f"{len(h.lights_seen)} lights", None)
    return "irrelevant", "unhandled predicate", None


@dataclass
class StepLabel:
    cls: str
    per_req: dict[str, str]
    reasons: dict[str, str]

    @property
    def cls_id(self) -> int:
        return CLASS_ID[self.cls]

    @property
    def is_evidence(self) -> bool:
        return self.cls in ("positive", "negative")


def label_session(session: Session, features: dict[tuple[str, int], dict] | None = None) -> list[StepLabel]:
    """One StepLabel per step (irrelevant when the step has no sim record)."""
    assert session.instance is not None
    reqs = session.instance["requirements"]
    preds = {r["id"]: requirement_predicate(r) for r in reqs}
    histories: dict[str, EnvHistory] = {}
    prev_room: dict[str, tuple[str, str] | None] = {}
    truths: dict[str, dict] = {}
    seen_evidence: dict[str, set] = {}   # env label -> {(req id, evidence key)}
    labels: list[StepLabel] = []
    for st in session.steps:
        f = parse_frame(st.sim)
        if f is None:
            labels.append(StepLabel("irrelevant", {}, {}))
            continue
        h = histories.setdefault(st.env_label, EnvHistory())
        h.update(f)
        if st.env_id not in truths:
            truths[st.env_id] = session.truth(st.env_id)
        truth = truths[st.env_id]
        house = None
        if features is not None:
            split, idx = st.env_id.rsplit("_", 1)
            house = features.get((split, int(idx)))
        per_req, reasons = {}, {}
        seen = seen_evidence.setdefault(st.env_label, set())
        for rid, pred in preds.items():
            cls, why, key = label_requirement(pred, rid in truth["satisfied"], f, h, prev_room.get(st.env_label), house)
            if cls in ("positive", "negative"):
                if (rid, key) in seen:
                    cls, why = "unknown", why + " (repeat)"
                else:
                    seen.add((rid, key))
            per_req[rid] = cls
            if why:
                reasons[rid] = why
        best = max(per_req.values(), key=lambda c: CLASS_ID[c]) if per_req else "irrelevant"
        labels.append(StepLabel(best, per_req, reasons))
        if f.room_id and f.room_type:
            prev_room[st.env_label] = (f.room_id, f.room_type)
    return labels


def label_counts(labels: list[StepLabel]) -> dict[str, int]:
    out = {c: 0 for c in LABEL_CLASSES}
    for l in labels:
        out[l.cls] += 1
    return out
