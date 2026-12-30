"""
Deterministic predicate verifier.
Each predicate is a dict with 'type' and 'params' fields (from the LLM output or the implicit enumeration).
Returns True/False given a house feature dict from features.extract_features.
"""


def _obj_count(obj_counts: dict, obj_type: str) -> int:
    """Sum counts of all object types that fuzzy-match obj_type."""
    query = obj_type.lower().strip()
    total = 0
    for k, v in obj_counts.items():
        kl = k.lower()
        if query in kl or kl in query:
            total += v
    return total


def _obj_in_room(obj_in_room: dict, room_type: str, obj_type: str) -> bool:
    query = obj_type.lower().strip()
    for obj in obj_in_room.get(room_type, []):
        if query in obj.lower() or obj.lower() in query:
            return True
    return False


def verify_predicate(predicate: dict, features: dict) -> bool:
    ptype  = predicate.get("type", "")
    params = predicate.get("params", {})

    try:
        # ── room counts ─────────────────────────────────────────────────────────
        if ptype == "num_rooms_of_type_gte":
            return features["room_type_counts"].get(params["room_type"], 0) >= params["k"]

        if ptype == "num_rooms_of_type_eq":
            return features["room_type_counts"].get(params["room_type"], 0) == params["k"]

        if ptype == "total_room_count_gte":
            return features["room_count"] >= params["k"]

        # ── dimensions ──────────────────────────────────────────────────────────
        if ptype == "room_area_gte":
            areas = features["room_areas"].get(params["room_type"], [])
            thr   = params.get("threshold_m2", params.get("threshold", 0))
            return any(a >= thr for a in areas)

        if ptype == "max_room_area_gte":
            rt = params.get("room_type", "any")
            if rt == "any":
                areas = [a for alist in features["room_areas"].values() for a in alist]
            else:
                areas = features["room_areas"].get(rt, [])
            thr = params.get("threshold_m2", params.get("threshold", 0))
            return bool(areas) and max(areas) >= thr

        if ptype == "total_floor_area_gte":
            thr = params.get("threshold_m2", params.get("threshold", 0))
            return features["total_floor_area"] >= thr

        if ptype == "bbox_width_gte":
            thr = params.get("threshold_m", params.get("threshold", 0))
            return features["bbox"]["width"] >= thr

        # ── windows ─────────────────────────────────────────────────────────────
        if ptype == "windows_in_room_gte":
            return features["windows_per_room_type"].get(params["room_type"], 0) >= params["k"]

        if ptype == "total_windows_gte":
            return features["total_windows"] >= params["k"]

        if ptype == "room_has_window":
            return features["windows_per_room_type"].get(params["room_type"], 0) >= 1

        # ── objects ─────────────────────────────────────────────────────────────
        if ptype == "has_object_type":
            obj = params.get("object_type", "")
            return _obj_count(features["object_counts"], obj) > 0

        if ptype == "has_object_in_room":
            return _obj_in_room(
                features["object_in_room"],
                params.get("room_type", ""),
                params.get("object_type", ""),
            )

        if ptype == "object_count_gte":
            obj = params.get("object_type", "")
            return _obj_count(features["object_counts"], obj) >= params["k"]

        if ptype == "object_count_in_room_gte":
            # fall back to global count (per-room counts not always available)
            obj = params.get("object_type", "")
            return _obj_count(features["object_counts"], obj) >= params["k"]

        # ── connectivity ────────────────────────────────────────────────────────
        if ptype == "rooms_adjacent":
            t1 = params.get("room_type_1", params.get("type1", ""))
            t2 = params.get("room_type_2", params.get("type2", ""))
            return sorted([t1, t2]) in features["adjacent_pairs"]

        if ptype == "bedroom_not_adjacent_to":
            other = params.get("room_type", "")
            return sorted(["Bedroom", other]) not in features["adjacent_pairs"]

        if ptype == "room_has_n_connections_gte":
            rt = params.get("room_type", "")
            return features["doors_per_room_type"].get(rt, 0) >= params["k"]

        # ── materials ────────────────────────────────────────────────────────────
        if ptype == "floor_material_in_room":
            rt  = params.get("room_type", "")
            mat = params.get("material", "").lower()
            actual = features["floor_materials"].get(rt, "").lower()
            return bool(mat) and (mat in actual or actual in mat)

        if ptype == "wall_material_in_room":
            mat = params.get("material", "").lower()
            return any(mat in m.lower() or m.lower() in mat for m in features["wall_materials"])

        if ptype == "ceiling_material":
            mat    = params.get("material", "").lower()
            actual = features["ceiling_material"].lower()
            return bool(mat) and (mat in actual or actual in mat)

        # ── lighting ─────────────────────────────────────────────────────────────
        if ptype == "light_count_gte":
            return features["light_count"] >= params["k"]

    except (KeyError, TypeError, ValueError):
        return False

    # unknown predicate type → conservative False
    return False
