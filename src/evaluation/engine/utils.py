"""
Utility functions for the ProcTHOR-10K.
"""

import copy
import math
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon as MplPolygon
from PIL import Image


# ── Floor area ────────────────────────────────────────────────────────────────

def polygon_area(polygon: list) -> float:
    pts = [(p["x"], p["z"]) for p in polygon]
    n = len(pts)
    if n < 3:
        return 0.0
    area = sum(pts[i][0] * pts[(i+1)%n][1] - pts[(i+1)%n][0] * pts[i][1]
               for i in range(n))
    return abs(area) / 2.0


# ── Point-in-polygon (ray casting) ───────────────────────────────────────────

def point_in_polygon(x: float, z: float, polygon: list) -> bool:
    pts = [(p["x"], p["z"]) for p in polygon]
    n, inside, j = len(pts), False, len(pts) - 1
    for i in range(n):
        xi, zi = pts[i]
        xj, zj = pts[j]
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / (zj - zi) + xi):
            inside = not inside
        j = i
    return inside


def get_current_room(house: dict, agent_pos: dict) -> dict | None:
    ax, az = agent_pos["x"], agent_pos["z"]
    for room in house.get("rooms", []):
        if point_in_polygon(ax, az, room.get("floorPolygon", [])):
            return room
    # Fallback: closest room by centroid
    best, best_d = None, float("inf")
    for room in house.get("rooms", []):
        poly = room.get("floorPolygon", [])
        if not poly:
            continue
        cx = sum(p["x"] for p in poly) / len(poly)
        cz = sum(p["z"] for p in poly) / len(poly)
        d  = math.sqrt((ax - cx) ** 2 + (az - cz) ** 2)
        if d < best_d:
            best_d, best = d, room
    return best


# ── House stats ───────────────────────────────────────────────────────────────

ROOM_COLORS = {
    "Bedroom":    "#4A90D9",
    "Bathroom":   "#50C878",
    "Kitchen":    "#E8734A",
    "LivingRoom": "#F5C242",
    "Unknown":    "#AAAAAA",
}


def extract_stats(house: dict) -> dict:
    rooms   = house.get("rooms", [])
    objects = house.get("objects", [])
    doors   = house.get("doors", [])
    windows = house.get("windows", [])
    proc    = house.get("proceduralParameters", {})

    room_info, total_area = [], 0.0
    for r in rooms:
        area = polygon_area(r.get("floorPolygon", []))
        total_area += area
        room_info.append({
            "type":           r.get("roomType", "Unknown"),
            "area_m2":        round(area, 1),
            "floor_material": r.get("floorMaterial", {}).get("name", "—"),
        })

    def flatten(obj_list):
        out = []
        for o in obj_list:
            out.append(o)
            out.extend(flatten(o.get("children", [])))
        return out

    all_objs    = flatten(objects)
    obj_counter = Counter()
    for o in all_objs:
        aid  = o.get("assetId", "")
        name = re.sub(r"_\d+$", "", aid).replace("_", " ").strip()
        name = re.sub(r"^RoboTHOR ", "", name, flags=re.IGNORECASE)
        obj_counter[name] += 1

    wall_mats = Counter(w.get("material", {}).get("name", "—")
                        for w in house.get("walls", []))
    skybox    = proc.get("skyboxId", "—")
    n_point   = sum(1 for lt in proc.get("lights", []) if lt.get("type") == "point")

    return {
        "spec_id":            house.get("metadata", {}).get("roomSpecId", "—"),
        "n_rooms":            len(rooms),
        "total_area_m2":      round(total_area, 1),
        "rooms":              room_info,
        "n_objects_total":    len(all_objs),
        "n_objects_toplevel": len(objects),
        "top_objects":        obj_counter.most_common(10),
        "top_wall_materials": wall_mats.most_common(5),
        "n_doors":            len(doors),
        "n_windows":          len(windows),
        "skybox":             skybox,
        "n_point_lights":     n_point,
    }


def stats_to_markdown(s: dict) -> str:
    lines = [
        f"## `{s['spec_id']}`",
        f"**{s['n_rooms']} rooms · {s['total_area_m2']} m² · "
        f"{s['n_doors']} doors · {s['n_windows']} windows**", "",
        "| Type | m² | Floor |",
        "|------|----|-------|",
    ]
    icons = {"Bedroom": "🟦", "Bathroom": "🟩", "Kitchen": "🟧", "LivingRoom": "🟨"}
    for r in s["rooms"]:
        lines.append(f"| {icons.get(r['type'],'⬜')} {r['type']} | {r['area_m2']} | {r['floor_material']} |")
    lines += [
        "", "| Object | # |", "|--------|---|",
    ]
    for name, cnt in s["top_objects"]:
        lines.append(f"| {name} | {cnt} |")
    lines += [
        "", "| Wall Material | # |", "|---------------|---|",
    ]
    for mat, cnt in s["top_wall_materials"]:
        lines.append(f"| {mat} | {cnt} |")
    lines.append(f"\n☀ **{s['skybox']}** · 💡 {s['n_point_lights']} point lights")
    return "\n".join(lines)


# ── Mini-map drawing ──────────────────────────────────────────────────────────

def draw_minimap(house: dict, agent_pos: dict, agent_rot_y: float,
                 size: int = 480) -> Image.Image:
    """
    Draw a 2D top-down mini-map of the full house:
    - Light background with solid pastel room fills and dark wall outlines
    - Doors as white gap segments on the wall edge
    - Objects as small dots (top-level only)
    - Agent as a filled circle + direction arrow + FOV cone
    Returns a PIL Image of `size × size` pixels.
    """
    rooms   = house.get("rooms", [])
    doors   = house.get("doors", [])
    objects = house.get("objects", [])

    if not rooms:
        img = Image.new("RGB", (size, size), "#f8f9fa")
        return img

    # World bounds
    all_pts = [p for r in rooms for p in r.get("floorPolygon", [])]
    xs = [p["x"] for p in all_pts]
    zs = [p["z"] for p in all_pts]
    xmin, xmax = min(xs), max(xs)
    zmin, zmax = min(zs), max(zs)
    pad = 0.5
    xmin -= pad; xmax += pad
    zmin -= pad; zmax += pad

    span = max(xmax - xmin, zmax - zmin)
    dpi  = 96
    fig_size = size / dpi
    fig, ax  = plt.subplots(figsize=(fig_size, fig_size), dpi=dpi)
    fig.patch.set_facecolor("#f0f2f5")
    ax.set_facecolor("#f0f2f5")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(zmin, zmax)
    ax.set_aspect("equal")
    ax.axis("off")

    # Current room
    cur_room = get_current_room(house, agent_pos)
    cur_id   = cur_room.get("id") if cur_room else None

    # Count how many rooms of each type (to decide whether to number them)
    type_counts: Counter = Counter(r.get("roomType", "Unknown") for r in rooms)
    type_index: Counter  = Counter()

    DISPLAY_NAMES = {"LivingRoom": "Living"}

    # Pastel fills: vivid for current, muted for others
    ROOM_PASTEL = {
        "Bedroom":    "#bfdbfe",   # soft blue
        "Bathroom":   "#bbf7d0",   # soft green
        "Kitchen":    "#fed7aa",   # soft orange
        "LivingRoom": "#fef08a",   # soft yellow
        "Unknown":    "#e2e8f0",
    }
    ROOM_VIVID = {
        "Bedroom":    "#93c5fd",
        "Bathroom":   "#6ee7b7",
        "Kitchen":    "#fb923c",
        "LivingRoom": "#fde047",
        "Unknown":    "#cbd5e1",
    }

    # Draw rooms
    for room in rooms:
        poly = room.get("floorPolygon", [])
        if not poly:
            continue
        pts    = [(p["x"], p["z"]) for p in poly]
        rtype  = room.get("roomType", "Unknown")
        is_cur = room.get("id") == cur_id

        fill = ROOM_VIVID.get(rtype, "#cbd5e1") if is_cur else ROOM_PASTEL.get(rtype, "#e2e8f0")
        edge = "#1e293b" if is_cur else "#475569"
        lw   = 1.8 if is_cur else 1.2

        patch = MplPolygon(
            pts, closed=True,
            facecolor=fill,
            edgecolor=edge,
            linewidth=lw,
            zorder=1,
        )
        ax.add_patch(patch)

        # Adaptive font size based on room area relative to span
        area  = _polygon_area(pts)
        fsize = max(8.0, min(14.0, 11.0 * math.sqrt(area) / span * 4))

        cx = sum(p[0] for p in pts) / len(pts)
        cz = sum(p[1] for p in pts) / len(pts)
        display = DISPLAY_NAMES.get(rtype, rtype)
        if type_counts[rtype] > 1:
            type_index[rtype] += 1
            name_label = f"{display} #{type_index[rtype]}"
        else:
            name_label = display

        # Room name — bold, dark
        ax.text(cx, cz, name_label,
                ha="center", va="bottom",
                fontsize=fsize,
                color="#0f172a" if is_cur else "#1e293b",
                fontweight="bold",
                zorder=3,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          edgecolor="none", alpha=0.72))

        # Area — slightly smaller, below name, also with pill bg
        ax.text(cx, cz, f"{area:.0f} m²",
                ha="center", va="top",
                fontsize=max(7.0, fsize * 0.82),
                color="#0f172a" if is_cur else "#334155",
                fontweight="semibold",
                zorder=3,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.60))

    # Draw doors as white gap segments on the wall
    for door in doors:
        try:
            parts = door.get("wall0", "").split("|")
            x0, z0, x1, z1 = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
            # Wall direction unit vector
            wdx, wdz = x1 - x0, z1 - z0
            wlen = math.sqrt(wdx**2 + wdz**2) or 1.0
            wdx /= wlen; wdz /= wlen
            gap = 0.5  # door width in world units
            # White gap (paints over wall edge)
            ax.plot([mx - wdx * gap, mx + wdx * gap],
                    [mz - wdz * gap, mz + wdz * gap],
                    color="#f0f2f5", linewidth=3.5, solid_capstyle="butt", zorder=2)
            # Gold accent dot at center
            ax.plot([mx], [mz], "o", color="#f59e0b", markersize=3.5, zorder=3)
        except Exception:
            pass

    # Draw objects as tiny dots
    obj_pos = []
    for o in objects:
        pos = o.get("position")
        if pos:
            obj_pos.append((pos["x"], pos["z"]))
    if obj_pos:
        ox, oz = zip(*obj_pos)
        ax.scatter(ox, oz, s=3, c="#ff9944", alpha=0.6, zorder=4)

    # Draw agent
    ax = _draw_agent(ax, agent_pos["x"], agent_pos["z"], agent_rot_y, span)

    plt.tight_layout(pad=0)
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), buf).convert("RGB")
    plt.close(fig)
    return img


def _polygon_area(pts) -> float:
    """Shoelace formula — returns area in world units² (≈ m²)."""
    n = len(pts)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1]
        area -= pts[j][0] * pts[i][1]
    return abs(area) / 2.0


def _darken(hex_color: str, factor: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"#{int(r*factor):02x}{int(g*factor):02x}{int(b*factor):02x}"


def _draw_agent(ax, ax_pos, az_pos, rot_y, span):
    """Draw agent FOV cone + circle + facing arrow on ax."""
    r   = span * 0.018
    arr = span * 0.055
    yaw = math.radians(rot_y)
    dx  = math.sin(yaw)
    dz  = math.cos(yaw)

    # FOV cone (90°, reach ~3m)
    fov_half  = math.radians(45)
    cone_len  = span * 0.22
    n_pts     = 20
    cone_pts  = [(ax_pos, az_pos)]
    for i in range(n_pts + 1):
        angle = yaw - fov_half + (2 * fov_half) * i / n_pts
        cone_pts.append((
            ax_pos + math.sin(angle) * cone_len,
            az_pos + math.cos(angle) * cone_len,
        ))
    cone_patch = MplPolygon(cone_pts, closed=True,
                            facecolor="#3b82f6", alpha=0.15,
                            edgecolor="none", zorder=4)
    ax.add_patch(cone_patch)

    # Agent dot (blue, matches app theme)
    dot = plt.Circle((ax_pos, az_pos), r, color="#2563eb", zorder=6)
    ax.add_patch(dot)
    # White border ring
    ring = plt.Circle((ax_pos, az_pos), r * 1.5, color="#ffffff",
                      fill=False, linewidth=1.2, zorder=5)
    ax.add_patch(ring)
    # Direction arrow
    ax.annotate(
        "", xy=(ax_pos + dx * arr, az_pos + dz * arr), xytext=(ax_pos, az_pos),
        arrowprops=dict(arrowstyle="-|>", color="#1d4ed8", lw=2.0),
        zorder=7,
    )
    return ax


# ── AI2-THOR camera helpers ───────────────────────────────────────────────────

def get_top_down_frame(controller) -> Image.Image:
    event = controller.step(action="GetMapViewCameraProperties", raise_for_failure=True)
    pose  = copy.deepcopy(event.metadata["actionReturn"])
    bounds    = event.metadata["sceneBounds"]["size"]
    max_bound = max(bounds["x"], bounds["z"])
    pose["fieldOfView"]      = 50
    pose["position"]["y"]   += 1.1 * max_bound
    pose["orthographic"]     = False
    pose["farClippingPlane"] = 50
    pose.pop("orthographicSize", None)
    event = controller.step(
        action="AddThirdPartyCamera", **pose,
        skyboxColor="white", raise_for_failure=True,
    )
    return Image.fromarray(event.third_party_camera_frames[-1])


def get_egocentric_frame(controller) -> Image.Image:
    return Image.fromarray(controller.last_event.frame)


def get_depth_frame(controller) -> Image.Image:
    depth = controller.last_event.depth_frame
    if depth is None:
        return get_egocentric_frame(controller)
    d_min, d_max = depth.min(), depth.max()
    norm = ((depth - d_min) / (d_max - d_min) * 255).astype(np.uint8) if d_max > d_min \
           else np.zeros_like(depth, dtype=np.uint8)
    return Image.fromarray(norm, mode="L").convert("RGB")


def get_segmentation_frame(controller) -> Image.Image:
    seg = controller.last_event.instance_segmentation_frame
    if seg is None:
        return get_egocentric_frame(controller)
    return Image.fromarray(seg)


def random_teleport(controller) -> Image.Image:
    import random
    event     = controller.step(action="GetReachablePositions")
    positions = event.metadata["actionReturn"]
    if not positions:
        return get_egocentric_frame(controller)
    position = random.choice(positions)
    rotation = {"x": 0, "y": random.choice([0, 90, 180, 270]), "z": 0}
    event = controller.step(action="Teleport", position=position, rotation=rotation)
    return Image.fromarray(event.frame)


def go_through_door(controller) -> tuple[Image.Image, str]:
    MAX_DIST = 10.0
    FOV_DEG  = 70

    meta      = controller.last_event.metadata
    agent     = meta["agent"]
    agent_pos = agent["position"]
    agent_rot = agent["rotation"]["y"]
    yaw_rad   = math.radians(agent_rot)
    fwd_x, fwd_z = math.sin(yaw_rad), math.cos(yaw_rad)

    doors = [o for o in meta.get("objects", []) if o.get("objectType") == "Doorway"]

    candidates = []
    for d in doors:
        dp  = d["position"]
        dx  = dp["x"] - agent_pos["x"]
        dz  = dp["z"] - agent_pos["z"]
        dist = math.sqrt(dx * dx + dz * dz)
        if dist < 0.01 or dist > MAX_DIST:
            continue
        dot   = (fwd_x * dx + fwd_z * dz) / dist
        angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
        if angle <= FOV_DEG:
            candidates.append((dist, d))

    if not candidates:
        return get_egocentric_frame(controller), (
            "⚠ No doorway in front of you. Face a door and try again."
        )

    candidates.sort(key=lambda t: t[0])
    dist, door = candidates[0]
    dp = door["position"]
    nx = (dp["x"] - agent_pos["x"]) / dist
    nz = (dp["z"] - agent_pos["z"]) / dist
    target_x = dp["x"] + nx * 1.5
    target_z = dp["z"] + nz * 1.5

    ev        = controller.step(action="GetReachablePositions")
    positions = ev.metadata["actionReturn"]
    if not positions:
        return get_egocentric_frame(controller), "✗ No reachable positions."

    def score(p):
        d_to_target = math.sqrt((p["x"] - target_x) ** 2 + (p["z"] - target_z) ** 2)
        cx, cz = p["x"] - dp["x"], p["z"] - dp["z"]
        same_side_penalty = 8.0 if (cx * nx + cz * nz) < 0 else 0.0
        return d_to_target + same_side_penalty

    best = min(positions, key=score)

    ev = controller.step(
        action="Teleport", position=best,
        rotation={"x": 0, "y": agent_rot, "z": 0},
    )
    if ev.metadata["lastActionSuccess"]:
        return get_egocentric_frame(controller), \
               f"✓ Through `{door.get('objectId','?')}` → adjacent room."
    return get_egocentric_frame(controller), \
           f"✗ {ev.metadata.get('errorMessage','Teleport failed')}"


# ── Object interaction helpers ────────────────────────────────────────────────

def _visible_objects(controller):
    objs = controller.last_event.metadata.get("objects", [])
    return sorted([o for o in objs if o.get("visible", False)],
                  key=lambda o: o.get("distance", 99))


def nearest_of_type(controller, flag: str):
    for obj in _visible_objects(controller):
        if obj.get(flag):
            return obj["objectId"]
    return None


def visible_objects_text(controller) -> str:
    objs = _visible_objects(controller)
    if not objs:
        return "_Nothing visible._"
    lines = ["| Object | m | ✋ | 🚪 | 🔌 |",
             "|--------|---|---|----|----|"]
    for o in objs[:15]:
        name  = o.get("objectType", "?")
        dist  = f"{o.get('distance', 0):.1f}"
        pick  = "✓" if o.get("pickupable")  else "·"
        opn   = "✓" if o.get("openable")    else "·"
        tog   = "✓" if o.get("toggleable")  else "·"
        lines.append(f"| {name} | {dist} | {pick} | {opn} | {tog} |")
    return "\n".join(lines)
