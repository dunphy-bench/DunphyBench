"""
Per-house feature extraction from ProcTHOR JSON.
Produces the structured dict that predicates.verify_predicate checks and the generator scores against.
adjacent_pairs, object_in_room and light_types are sorted, so a cache is the same bytes every time. The order
reaches the explicit prompt (light types) and the implicit predicate draws, so a dataset is extended with its own
cache.
"""

import re
from collections import defaultdict


# ── geometry helpers ────────────────────────────────────────────────────────────

def polygon_area(polygon):
    """Shoelace formula on x-z plane."""
    pts = [(p["x"], p["z"]) for p in polygon]
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, z1 = pts[i]
        x2, z2 = pts[(i + 1) % n]
        area += x1 * z2 - x2 * z1
    return abs(area) / 2.0


def point_in_polygon(px, pz, polygon):
    """Ray casting point-in-polygon on x-z plane."""
    pts = [(p["x"], p["z"]) for p in polygon]
    n = len(pts)
    inside = False
    j = n - 1
    for i in range(n):
        xi, zi = pts[i]
        xj, zj = pts[j]
        if ((zi > pz) != (zj > pz)):
            denom = zj - zi
            if abs(denom) > 1e-10:
                if px < (xj - xi) * (pz - zi) / denom + xi:
                    inside = not inside
        j = i
    return inside


def assign_room(px, pz, rooms_with_polygon):
    """Return room_id of the room containing (px, pz), or None."""
    for room_id, polygon in rooms_with_polygon:
        if point_in_polygon(px, pz, polygon):
            return room_id
    return None


# ── object helpers ───────────────────────────────────────────────────────────────

def extract_object_type(asset_id: str) -> str:
    name = re.sub(r"_\d+$", "", asset_id)
    name = re.sub(r"^RoboTHOR_", "", name, flags=re.IGNORECASE)
    return name.replace("_", " ").strip().lower()


def flatten_objects(obj_list):
    result = []
    for obj in obj_list:
        result.append(obj)
        result.extend(flatten_objects(obj.get("children", [])))
    return result


# ── main extractor ───────────────────────────────────────────────────────────────

def extract_features(house, house_idx: int, split: str = "train") -> dict:
    rooms    = house.get("rooms", [])
    objects  = house.get("objects", [])
    doors    = house.get("doors", [])
    windows  = house.get("windows", [])
    walls    = house.get("walls", [])
    proc     = house.get("proceduralParameters", {})

    # ── room index ──────────────────────────────────────────────────────────────
    room_by_id = {r["id"]: r for r in rooms}
    rooms_with_polygon = [(r["id"], r.get("floorPolygon", [])) for r in rooms]

    room_type_counts   = defaultdict(int)
    room_areas         = defaultdict(list)   # room_type -> [area, ...]
    room_floor_mats    = defaultdict(list)   # room_type -> [material_name, ...]

    for room in rooms:
        rt   = room.get("roomType", "Unknown")
        area = polygon_area(room.get("floorPolygon", []))
        room_type_counts[rt] += 1
        room_areas[rt].append(round(area, 2))
        fm = room.get("floorMaterial", {})
        if fm and fm.get("name"):
            room_floor_mats[rt].append(fm["name"])

    total_floor_area = round(sum(a for alist in room_areas.values() for a in alist), 2)

    # bounding box
    all_pts = [p for r in rooms for p in r.get("floorPolygon", [])]
    if all_pts:
        xs = [p["x"] for p in all_pts]
        zs = [p["z"] for p in all_pts]
        bbox_w = round(max(xs) - min(xs), 2)
        bbox_d = round(max(zs) - min(zs), 2)
    else:
        bbox_w = bbox_d = 0.0

    # ── windows ─────────────────────────────────────────────────────────────────
    # room0 is always the interior room; room1 may equal room0 (exterior window)
    windows_per_room_type = defaultdict(int)
    for w in windows:
        rid = w.get("room0", "")
        if rid in room_by_id:
            rt = room_by_id[rid]["roomType"]
            windows_per_room_type[rt] += 1

    # ── doors / adjacency ────────────────────────────────────────────────────────
    adjacent_pairs       = set()   # frozenset of {type1, type2}
    doors_per_room_type  = defaultdict(int)

    for door in doors:
        r0 = door.get("room0", "")
        r1 = door.get("room1", "")
        # skip exterior doors (room0 == room1 or one not in room_by_id)
        if r0 == r1 or r0 not in room_by_id or r1 not in room_by_id:
            continue
        t0 = room_by_id[r0]["roomType"]
        t1 = room_by_id[r1]["roomType"]
        if t0 != t1:
            adjacent_pairs.add(frozenset([t0, t1]))
        doors_per_room_type[r0] += 1
        doors_per_room_type[r1] += 1

    # convert door counts to per-room-type (max across instances of that type)
    doors_per_type = defaultdict(int)
    for rid, cnt in doors_per_room_type.items():
        rt = room_by_id[rid]["roomType"]
        doors_per_type[rt] = max(doors_per_type[rt], cnt)

    # ── objects ──────────────────────────────────────────────────────────────────
    # global inventory (full hierarchy)
    all_objs    = flatten_objects(objects)
    obj_counts  = defaultdict(int)
    for obj in all_objs:
        otype = extract_object_type(obj.get("assetId", ""))
        if otype:
            obj_counts[otype] += 1

    # per-room inventory (top-level objects only, via PIP)
    obj_in_room = defaultdict(set)   # room_type -> set of object types
    for obj in objects:
        pos = obj.get("position", {})
        px, pz = pos.get("x"), pos.get("z")
        if px is None or pz is None:
            continue
        rid = assign_room(px, pz, rooms_with_polygon)
        if rid and rid in room_by_id:
            rt = room_by_id[rid]["roomType"]
            otype = extract_object_type(obj.get("assetId", ""))
            if otype:
                obj_in_room[rt].add(otype)

    # ── materials ────────────────────────────────────────────────────────────────
    wall_mats = []
    for wall in walls:
        mat = wall.get("material", {})
        if mat and mat.get("name"):
            wall_mats.append(mat["name"])
    wall_mats = list(dict.fromkeys(wall_mats))  # deduplicate, preserve order

    cm = proc.get("ceilingMaterial", {})
    ceiling_mat = cm.get("name", "") if isinstance(cm, dict) else ""

    # ── lights ───────────────────────────────────────────────────────────────────
    lights = proc.get("lights", [])

    return {
        "house_index":           house_idx,
        "split":                 split,
        "room_count":            len(rooms),
        "room_type_counts":      dict(room_type_counts),
        "room_areas":            {k: v for k, v in room_areas.items()},
        "total_floor_area":      total_floor_area,
        "bbox":                  {"width": bbox_w, "depth": bbox_d},
        "total_windows":         len(windows),
        "windows_per_room_type": dict(windows_per_room_type),
        "total_doors":           len(doors),
        "adjacent_pairs":        sorted(sorted(p) for p in adjacent_pairs),
        "doors_per_room_type":   dict(doors_per_type),
        "object_counts":         dict(obj_counts),
        "object_in_room":        {k: sorted(v) for k, v in obj_in_room.items()},
        "floor_materials":       {k: v[0] if v else "" for k, v in room_floor_mats.items()},
        "wall_materials":        wall_mats,
        "ceiling_material":      ceiling_mat,
        "light_count":           len(lights),
        "light_types":           sorted({lt.get("type", "") for lt in lights if lt.get("type")}),
    }


def format_for_prompt(f: dict) -> str:
    """Human-readable feature summary for LLM prompts."""
    lines = []
    lines.append(f"Total rooms: {f['room_count']}")
    for rt, cnt in sorted(f["room_type_counts"].items()):
        areas   = f["room_areas"].get(rt, [])
        area_s  = f", areas: {[round(a,1) for a in areas]} m²"
        wins    = f["windows_per_room_type"].get(rt, 0)
        doors   = f["doors_per_room_type"].get(rt, 0)
        lines.append(f"  {rt}: {cnt}  |  {area_s}  |  windows: {wins}  |  doorways: {doors}")

    lines.append(f"Total floor area: {f['total_floor_area']} m²")
    lines.append(f"Bounding box: {f['bbox']['width']} m × {f['bbox']['depth']} m")
    lines.append(f"Total windows: {f['total_windows']}")
    lines.append(f"Total interior doors: {f['total_doors']}")

    if f["adjacent_pairs"]:
        lines.append("Room adjacency (interior doors):")
        for pair in sorted(f["adjacent_pairs"]):
            if len(pair) == 2:
                lines.append(f"  {pair[0]} ↔ {pair[1]}")
            elif len(pair) == 1:
                lines.append(f"  {pair[0]} ↔ {pair[0]} (self-loop, skip)")

    top_obj = sorted(f["object_counts"].items(), key=lambda x: -x[1])[:40]
    lines.append("Objects (top 40 by count):")
    for obj, cnt in top_obj:
        lines.append(f"  {obj}: {cnt}")

    if f["object_in_room"]:
        lines.append("Objects by room (top-level placement, selected types):")
        for rt, objs in sorted(f["object_in_room"].items()):
            lines.append(f"  {rt}: {', '.join(sorted(objs)[:15])}")

    lines.append("Floor materials by room:")
    for rt, mat in sorted(f["floor_materials"].items()):
        if mat:
            lines.append(f"  {rt}: {mat}")

    if f["wall_materials"]:
        lines.append(f"Wall materials (unique): {', '.join(f['wall_materials'][:8])}")
    if f["ceiling_material"]:
        lines.append(f"Ceiling material: {f['ceiling_material']}")
    lines.append(f"Light fixtures: {f['light_count']}  |  types: {', '.join(f['light_types']) or 'none'}")

    return "\n".join(lines)
