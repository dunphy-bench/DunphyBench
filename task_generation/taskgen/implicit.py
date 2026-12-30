"""
Enumerate candidate implicit predicates from a house feature vector.
All returned predicates are satisfied by the house (derived directly from features).

Usage:
    pool = enumerate_candidate_predicates(features)    # dict: category -> [pred, ...]
    quotas = make_category_quotas(N=5)                 # dict: category -> N
    selected = sample_implicit_predicates(pool, quotas, rng)  # [(cat, pred), ...]
"""

import json
import re
import random
from collections import defaultdict


# ── category registry ──────────────────────────────────────────────────────────

CATEGORY_DISPLAY = {
    "hobbies":   "Hobbies & passions",
    "family":    "Family composition",
    "work":      "Work & productivity",
    "social":    "Social & hosting",
    "health":    "Health & wellness",
    "lifestyle": "Personal lifestyle & aesthetic",
    "safety":    "Safety & accessibility",
}


def make_category_quotas(N: int = 5) -> dict:
    """Return a quota dict mapping each category key to N."""
    return {cat: N for cat in CATEGORY_DISPLAY}


# Backward-compatible default (N=5)
CATEGORY_QUOTAS = make_category_quotas(5)


# ── Object keyword → implicit category ────────────────────────────────────────
# Each entry: (keyword, category). Matched with fuzzy word-boundary logic.
_OBJ_CATEGORY = [
    # hobbies
    ("piano",           "hobbies"),
    ("guitar",          "hobbies"),
    ("violin",          "hobbies"),
    ("harp",            "hobbies"),
    ("drum",            "hobbies"),
    ("keyboard",        "hobbies"),
    ("bookshelf",       "hobbies"),
    ("book shelf",      "hobbies"),
    ("television",      "hobbies"),
    ("tv stand",        "hobbies"),
    ("fireplace",       "hobbies"),
    ("canvas",          "hobbies"),
    ("easel",           "hobbies"),
    ("pool table",      "hobbies"),
    ("ping pong",       "hobbies"),
    ("aquarium",        "hobbies"),
    ("fish tank",       "hobbies"),
    ("record player",   "hobbies"),
    ("vinyl",           "hobbies"),
    ("sewing machine",  "hobbies"),
    # work/productivity
    ("desk",            "work"),
    ("office chair",    "work"),
    ("computer",        "work"),
    ("monitor",         "work"),
    ("laptop",          "work"),
    ("printer",         "work"),
    ("whiteboard",      "work"),
    ("filing cabinet",  "work"),
    # health/wellness
    ("bathtub",         "health"),
    ("bath tub",        "health"),
    ("shower",          "health"),
    ("sauna",           "health"),
    ("treadmill",       "health"),
    ("exercise bike",   "health"),
    ("stationary bike", "health"),
    ("dumbbell",        "health"),
    ("yoga mat",        "health"),
    ("medicine cabinet","health"),
    # social/hosting
    ("dining table",    "social"),
    ("bar stool",       "social"),
    ("wine rack",       "social"),
    ("wine glass",      "social"),
    ("bar cabinet",     "social"),
    # personal lifestyle
    ("armchair",        "lifestyle"),
    ("plant",           "lifestyle"),
    ("vase",            "lifestyle"),
    ("rug",             "lifestyle"),
    ("curtain",         "lifestyle"),
    ("picture frame",   "lifestyle"),
    ("mirror",          "lifestyle"),
    ("couch",           "lifestyle"),
    ("sofa",            "lifestyle"),
    ("lamp",            "lifestyle"),
]


def _fuzzy_match(query: str, obj_type: str) -> bool:
    """Word-boundary match: every word in query must appear as a whole word in obj_type."""
    o = obj_type.lower()
    for word in query.lower().split():
        if not re.search(r'\b' + re.escape(word) + r'\b', o):
            return False
    return True


def _pred_key(pred: dict) -> str:
    return json.dumps(pred, sort_keys=True)


def predicate_description(pred: dict) -> str:
    """Return a human-readable description of a predicate."""
    t = pred["type"]
    p = pred.get("params", {})
    if t == "num_rooms_of_type_gte":
        return f"The house has at least {p['k']} {p['room_type']}(s)."
    if t == "num_rooms_of_type_eq":
        return f"The house has exactly {p['k']} {p['room_type']}(s)."
    if t == "total_room_count_gte":
        return f"The house has at least {p['k']} rooms total."
    if t == "room_area_gte":
        return f"The {p['room_type']} has at least {p['threshold_m2']} m² of floor area."
    if t == "total_floor_area_gte":
        return f"The house has at least {p['threshold_m2']} m² of total floor area."
    if t == "windows_in_room_gte":
        return f"The {p['room_type']} has at least {p['k']} window(s)."
    if t == "room_has_window":
        return f"The {p['room_type']} has at least one window."
    if t == "total_windows_gte":
        return f"The house has at least {p['k']} windows in total."
    if t == "has_object_type":
        return f"The house contains a {p['object_type']}."
    if t == "has_object_in_room":
        return f"The {p['room_type']} contains a {p['object_type']}."
    if t == "object_count_gte":
        return f"The house has at least {p['k']} {p['object_type']}(s)."
    if t == "rooms_adjacent":
        r1 = p.get("room_type_1", p.get("type1", ""))
        r2 = p.get("room_type_2", p.get("type2", ""))
        return f"The {r1} is directly connected (via door) to the {r2}."
    if t == "bedroom_not_adjacent_to":
        return f"The Bedroom is NOT directly adjacent to the {p['room_type']}."
    if t == "room_has_n_connections_gte":
        return f"The {p['room_type']} has at least {p['k']} doorway connection(s)."
    if t == "floor_material_in_room":
        return f"The {p['room_type']} has {p['material']} flooring."
    if t == "wall_material_in_room":
        return f"The house has {p['material']} wall surfaces."
    if t == "ceiling_material":
        return f"The house has {p['material']} ceiling."
    return f"{t} {json.dumps(p)}"


def enumerate_candidate_predicates(features: dict) -> dict:
    """
    Derive all candidate implicit predicates from a feature vector.
    Returns dict: category -> list of distinct predicate dicts (all satisfied by the house).
    """
    f = features
    pool = defaultdict(list)
    seen = defaultdict(set)  # category -> set of JSON keys (dedup)

    def add(cat: str, pred: dict):
        key = _pred_key(pred)
        if key not in seen[cat]:
            seen[cat].add(key)
            pool[cat].append(pred)

    # ── Family composition ────────────────────────────────────────────────────
    for rt in ["Bedroom", "Bathroom"]:
        cnt = f["room_type_counts"].get(rt, 0)
        for k in range(2, cnt + 1):
            add("family", {"type": "num_rooms_of_type_gte",
                           "params": {"room_type": rt, "k": k}})
    bed_cnt = f["room_type_counts"].get("Bedroom", 0)
    if 1 <= bed_cnt <= 6:
        add("family", {"type": "num_rooms_of_type_eq",
                       "params": {"room_type": "Bedroom", "k": bed_cnt}})

    # ── Work / productivity ───────────────────────────────────────────────────
    for rt in ["Office", "Study", "HomeOffice"]:
        if f["room_type_counts"].get(rt, 0) >= 1:
            add("work", {"type": "num_rooms_of_type_gte",
                         "params": {"room_type": rt, "k": 1}})
    for obj_type in f["object_counts"]:
        for kw, cat in _OBJ_CATEGORY:
            if cat == "work" and _fuzzy_match(kw, obj_type):
                add("work", {"type": "has_object_type",
                             "params": {"object_type": kw}})
                break
    # desk/bookshelf in a bedroom (WFH corner)
    for obj_type in f["object_in_room"].get("Bedroom", []):
        for kw in ["desk", "bookshelf", "computer", "monitor"]:
            if _fuzzy_match(kw, obj_type):
                add("work", {"type": "has_object_in_room",
                             "params": {"room_type": "Bedroom", "object_type": kw}})
                break

    # ── Hobbies & passions ────────────────────────────────────────────────────
    for obj_type in f["object_counts"]:
        for kw, cat in _OBJ_CATEGORY:
            if cat == "hobbies" and _fuzzy_match(kw, obj_type):
                add("hobbies", {"type": "has_object_type",
                                "params": {"object_type": kw}})
                break
    # cooking as hobby: recognisable kitchen objects
    for obj_type in f["object_in_room"].get("Kitchen", []):
        for kw in ["stove", "oven", "mixer", "blender", "refrigerator", "fridge",
                   "microwave", "pot", "pan", "cutting board"]:
            if _fuzzy_match(kw, obj_type):
                add("hobbies", {"type": "has_object_in_room",
                                "params": {"room_type": "Kitchen", "object_type": kw}})
                break
    # structural hobbies: extra rooms imply home gym / theater / studio
    extra_rooms = (
        f["room_count"]
        - f["room_type_counts"].get("Bedroom", 0)
        - f["room_type_counts"].get("Bathroom", 0)
        - f["room_type_counts"].get("Kitchen", 0)
        - f["room_type_counts"].get("LivingRoom", 0)
    )
    if extra_rooms >= 1:
        add("hobbies", {"type": "total_room_count_gte",
                        "params": {"k": f["room_count"]}})
    # large kitchen → cooking/baking hobby
    kitchen_areas = f["room_areas"].get("Kitchen", [])
    if kitchen_areas and max(kitchen_areas) >= 12:
        add("hobbies", {"type": "room_area_gte",
                        "params": {"room_type": "Kitchen",
                                   "threshold_m2": round(max(kitchen_areas) * 0.75, 1)}})
    # many windows → indoor gardening / natural-light hobbies
    if f["total_windows"] >= 6:
        add("hobbies", {"type": "total_windows_gte",
                        "params": {"k": f["total_windows"] - 2}})

    # ── Social & hosting ──────────────────────────────────────────────────────
    for pair in f["adjacent_pairs"]:
        ps = sorted(pair)
        if ps == sorted(["Kitchen", "LivingRoom"]):
            add("social", {"type": "rooms_adjacent",
                           "params": {"room_type_1": "Kitchen", "room_type_2": "LivingRoom"}})
        if len(pair) == 2 and ("Dining" in pair[0] or "Dining" in pair[1]):
            add("social", {"type": "rooms_adjacent",
                           "params": {"room_type_1": pair[0], "room_type_2": pair[1]}})
    # extra bedrooms → overnight guests
    for k in range(2, f["room_type_counts"].get("Bedroom", 0) + 1):
        add("social", {"type": "num_rooms_of_type_gte",
                       "params": {"room_type": "Bedroom", "k": k}})
    # large living room → hosting parties
    lr_areas = f["room_areas"].get("LivingRoom", [])
    if lr_areas and max(lr_areas) >= 18:
        add("social", {"type": "room_area_gte",
                       "params": {"room_type": "LivingRoom",
                                  "threshold_m2": round(max(lr_areas) * 0.75, 1)}})
    # high-connectivity room → open-plan entertaining
    for rt, doors in f["doors_per_room_type"].items():
        if doors >= 3:
            add("social", {"type": "room_has_n_connections_gte",
                           "params": {"room_type": rt, "k": 3}})
    for obj_type in f["object_counts"]:
        for kw, cat in _OBJ_CATEGORY:
            if cat == "social" and _fuzzy_match(kw, obj_type):
                add("social", {"type": "has_object_type",
                               "params": {"object_type": kw}})
                break

    # ── Health & wellness ─────────────────────────────────────────────────────
    for obj_type in f["object_counts"]:
        for kw, cat in _OBJ_CATEGORY:
            if cat == "health" and _fuzzy_match(kw, obj_type):
                add("health", {"type": "has_object_type",
                               "params": {"object_type": kw}})
                break
    # windows in bedroom (sleep quality / light therapy)
    bed_wins = f["windows_per_room_type"].get("Bedroom", 0)
    for k in range(1, min(bed_wins + 1, 4)):
        add("health", {"type": "windows_in_room_gte",
                       "params": {"room_type": "Bedroom", "k": k}})
    # multiple bathrooms
    bath_cnt = f["room_type_counts"].get("Bathroom", 0)
    if bath_cnt >= 2:
        add("health", {"type": "num_rooms_of_type_gte",
                       "params": {"room_type": "Bathroom", "k": 2}})
    # bedroom adjacent to bathroom (en-suite convenience)
    for pair in f["adjacent_pairs"]:
        if sorted(pair) == sorted(["Bedroom", "Bathroom"]):
            add("health", {"type": "rooms_adjacent",
                           "params": {"room_type_1": "Bedroom", "room_type_2": "Bathroom"}})

    # ── Safety & accessibility ────────────────────────────────────────────────
    # Kitchen supervision: kitchen adjacent to living room
    for pair in f["adjacent_pairs"]:
        ps = sorted(pair)
        if ps == sorted(["Kitchen", "LivingRoom"]):
            add("safety", {"type": "rooms_adjacent",
                           "params": {"room_type_1": "Kitchen", "room_type_2": "LivingRoom"}})
    # Sleeping areas away from kitchen hazards
    if sorted(["Bedroom", "Kitchen"]) not in [sorted(p) for p in f["adjacent_pairs"]]:
        add("safety", {"type": "bedroom_not_adjacent_to",
                       "params": {"room_type": "Kitchen"}})
    # Open living room (multiple sightlines / egress)
    for rt, doors in f["doors_per_room_type"].items():
        if rt == "LivingRoom" and doors >= 3:
            add("safety", {"type": "room_has_n_connections_gte",
                           "params": {"room_type": "LivingRoom", "k": 3}})
    # Multiple bathrooms for emergency access
    bath_cnt = f["room_type_counts"].get("Bathroom", 0)
    if bath_cnt >= 2:
        add("safety", {"type": "num_rooms_of_type_gte",
                       "params": {"room_type": "Bathroom", "k": 2}})
    # Extra room for hazardous hobby/tool storage
    if f["room_count"] >= 5:
        add("safety", {"type": "total_room_count_gte",
                       "params": {"k": 5}})

    # ── Personal lifestyle & aesthetic ────────────────────────────────────────
    for rt, mat in f["floor_materials"].items():
        if mat:
            add("lifestyle", {"type": "floor_material_in_room",
                              "params": {"room_type": rt, "material": mat}})
    for mat in f["wall_materials"][:4]:
        add("lifestyle", {"type": "wall_material_in_room",
                          "params": {"material": mat}})
    if f["total_floor_area"] >= 80:
        add("lifestyle", {"type": "total_floor_area_gte",
                          "params": {"threshold_m2": round(f["total_floor_area"] * 0.78, 1)}})
    for rt, doors in f["doors_per_room_type"].items():
        if doors >= 2:
            add("lifestyle", {"type": "room_has_n_connections_gte",
                              "params": {"room_type": rt, "k": 2}})
    for obj_type in f["object_counts"]:
        for kw, cat in _OBJ_CATEGORY:
            if cat == "lifestyle" and _fuzzy_match(kw, obj_type):
                add("lifestyle", {"type": "has_object_type",
                                  "params": {"object_type": kw}})
                break

    return dict(pool)


def sample_implicit_predicates(
    pool: dict,
    quotas: dict,
    rng: random.Random,
    crossfill: bool = False,
) -> list:
    """
    Sample up to quota predicates per category, with global deduplication.
    Returns list of (category, predicate) tuples.

    If crossfill=True, any deficit from under-quota categories is filled by
    drawing surplus predicates from categories that have more than their quota
    available, until the total reaches sum(quotas.values()) or the pool is
    exhausted. Cross-filled predicates are labelled with their original source
    category (not the deficit category).
    """
    selected = []
    used_globally: set = set()

    for cat, quota in quotas.items():
        candidates = [p for p in pool.get(cat, []) if _pred_key(p) not in used_globally]
        n = min(quota, len(candidates))
        if n < quota:
            print(f"    [WARN] category '{cat}': only {n}/{quota} candidates available")
        chosen = rng.sample(candidates, n) if n > 0 else []
        for pred in chosen:
            selected.append((cat, pred))
            used_globally.add(_pred_key(pred))

    if crossfill:
        target = sum(quotas.values())
        deficit = target - len(selected)
        if deficit > 0:
            # Collect all unused predicates from every category
            surplus = []
            for cat in quotas:
                for pred in pool.get(cat, []):
                    if _pred_key(pred) not in used_globally:
                        surplus.append((cat, pred))
            rng.shuffle(surplus)
            fills = surplus[:deficit]
            for cat, pred in fills:
                selected.append((cat, pred))
                used_globally.add(_pred_key(pred))
            if fills:
                print(f"    [crossfill] added {len(fills)} predicates to reach {len(selected)}/{target}")

    return selected
