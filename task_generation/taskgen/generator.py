"""
Task generator: golden houses, requirements, distractor pools and benchmark instances.

One call of generate_config() builds the instances of one (N, M, track): it walks the golden candidates
(build_golden_pool, golden_candidate_order), writes requirements for each golden house (explicit: an LLM
writes requirement text + a structured predicate, kept only if every predicate holds for the golden;
implicit: predicates are enumerated from the house's features and the LLM writes a lifestyle statement
for each), scores every other house against them, fills the easy / medium / hard tiers with M
distractors each, and saves after every accepted instance (so a run resumes from its output file).

The command line is 03_generate_tasks.py. Design knobs: the tier fractions (TIER_FRACTIONS), the minimum rooms of a
golden house (MIN_ROOMS) and the Jaccard limit between instances (JACCARD_MAX).
"""

import json, re, math, random, time
from collections import Counter
from pathlib import Path

from .llm import generate
from .features import format_for_prompt
from .predicates import verify_predicate
from .implicit import (
    enumerate_candidate_predicates, sample_implicit_predicates,
    make_category_quotas, predicate_description, CATEGORY_DISPLAY,
)

# ── Config ────────────────────────────────────────────────────────────────────

MIN_ROOMS = 3   # golden houses must have at least this many rooms
TIER_FRACTIONS = (0.30, 0.60, 0.90)  # Floor each fraction times 7N to start the medium, hard and excluded bands.
JACCARD_MAX = 0.8  # predicate-set Jaccard between two instances of a file must stay below this

# ── Explicit track categories (7 × N) ────────────────────────────────────────

EXPLICIT_CATEGORIES_ORDERED = [
    "Room counts & types",
    "Room dimensions & area",
    "Windows",
    "Object presence",
    "Object counts",
    "Spatial connectivity",
    "Materials & finishes",
]


def make_explicit_quotas(N: int) -> dict:
    return {cat: N for cat in EXPLICIT_CATEGORIES_ORDERED}


# ── Prompts ───────────────────────────────────────────────────────────────────

EXPLICIT_PROMPT = """\
You are a real estate data generation expert. Given a house feature summary, generate exactly {total_k} explicit housing requirements that this specific house satisfies.

## House Feature Summary
{feature_summary}

## Category Distribution (must be followed exactly — each category gets exactly {N}, total {total_k})
1. Room counts & types: {N} requirements
   How many bedrooms, bathrooms, kitchens, living rooms, or total rooms exist.
   Mix "at least", "exactly", and "no more than" forms.

2. Room dimensions & area: {N} requirements
   Floor area of a specific room or total house. Calibrate thresholds just below the actual value.

3. Windows: {N} requirements
   Number of windows per room or total house-wide. State as window counts (e.g. "at least 3 windows in the bedroom"). Do NOT say "natural light".

4. Object presence: {N} requirements
   Whether a specific object or object type is present (has_object_type / has_object_in_room).
   Examples: "has a fireplace", "a bathtub is present in the bathroom", "a stove is present in the kitchen".

5. Object counts: {N} requirements
   How many of a given object type exist (object_count_gte).
   Examples: "at least 4 chairs", "2 or more sofas", "3 or more beds".
   Set count thresholds at or below the real counts.

6. Spatial connectivity: {N} requirements
   Room adjacency, direct door connections, room separation.
   Use the adjacency list above. Examples: two rooms connected, a room NOT adjacent to another, a room has 2+ doorways.

7. Materials & finishes: {N} requirements
   Floor, wall, or ceiling material. Use only materials listed in the summary.

## Hard Constraints
- Every requirement MUST be satisfied by this house (verify against the feature summary).
- No trivial requirements like "has at least 1 room" or "has walls".
- Be discriminative — a requirement most other houses would NOT satisfy.
- Use precise numbers. Vary phrasing: formal, casual ("I want..."), neutral ("There are...").
- No duplicate predicates. No ProcTHOR asset IDs.
- Focus only on the house interior. Do NOT mention neighbors or anything outside the house.

## Predicate Types Available
Category 1: num_rooms_of_type_gte, num_rooms_of_type_eq, total_room_count_gte
Category 2: room_area_gte, max_room_area_gte, total_floor_area_gte, bbox_width_gte
Category 3: windows_in_room_gte, total_windows_gte, room_has_window
Category 4: has_object_type, has_object_in_room
Category 5: object_count_gte
Category 6: rooms_adjacent, bedroom_not_adjacent_to, room_has_n_connections_gte
Category 7: floor_material_in_room, wall_material_in_room, ceiling_material

## Output Format
Return ONLY a valid JSON array of exactly {total_k} objects (r01–r{total_k_padded}), no other text:
[
  {{
    "id": "r01",
    "text": "...",
    "category": "...",
    "predicate": {{
      "type": "...",
      "params": {{...}}
    }}
  }},
  ...
]

Param field names by predicate type:
- num_rooms_of_type_gte/eq: {{"room_type": "Bedroom", "k": 3}}
- total_room_count_gte:     {{"k": 5}}
- room_area_gte:            {{"room_type": "Kitchen", "threshold_m2": 18.0}}
- max_room_area_gte:        {{"room_type": "Bedroom", "threshold_m2": 15.0}}
- total_floor_area_gte:     {{"threshold_m2": 120.0}}
- bbox_width_gte:           {{"threshold_m": 10.0}}
- windows_in_room_gte:      {{"room_type": "Bedroom", "k": 2}}
- total_windows_gte:        {{"k": 8}}
- room_has_window:          {{"room_type": "Kitchen"}}
- has_object_type:          {{"object_type": "bathtub"}}
- has_object_in_room:       {{"object_type": "stove", "room_type": "Kitchen"}}
- object_count_gte:         {{"object_type": "chair", "k": 4}}
- rooms_adjacent:           {{"room_type_1": "Kitchen", "room_type_2": "LivingRoom"}}
- bedroom_not_adjacent_to:  {{"room_type": "Kitchen"}}
- room_has_n_connections_gte:{{"room_type": "LivingRoom", "k": 2}}
- floor_material_in_room:   {{"room_type": "LivingRoom", "material": "hardwood"}}
- wall_material_in_room:    {{"material": "tile"}}
- ceiling_material:         {{"material": "plaster"}}
"""

IMPLICIT_STATEMENT_PROMPT = """\
You are a real estate benchmark data expert. For each structural predicate below, write exactly one first-person lifestyle statement (1 sentence, ≤20 words) that IMPLIES the requirement without directly naming the structural feature.

Rules:
- NEVER name the structural feature directly.
  BAD: "I need 3 bedrooms." / "I want a large kitchen."
  GOOD: "We are a family of five with three kids." / "I host elaborate dinner parties monthly."
- Use natural, colloquial first-person language a real person would say.
- Each statement must be clearly distinct from all others.
- Do NOT mention neighbors, street noise, or anything outside the house.
- Do NOT use "natural light" or "sunlight" as the implied feature.

{predicate_list}
Return ONLY a JSON array of {n} strings, one per predicate in the same order:
["statement for r01", "statement for r02", ...]
"""


# ── Tier window helpers ───────────────────────────────────────────────────────

def compute_tier_windows(total_reqs: int, fractions: tuple = TIER_FRACTIONS) -> dict:
    """
    Compute absolute tier windows for a given total requirement count; with fractions (a, b, c),
    by default (0.30, 0.60, 0.90):
      easy:   0             ≤ sat ≤ floor(a × t) - 1
      medium: floor(a × t)  ≤ sat ≤ floor(b × t) - 1
      hard:   floor(b × t)  ≤ sat ≤ floor(c × t) - 1
      excl:   floor(c × t)  ≤ sat < total   (excluded)
    """
    a, b, c = fractions
    t = total_reqs
    easy_high   = math.floor(a * t) - 1
    medium_low  = math.floor(a * t)
    medium_high = math.floor(b * t) - 1
    hard_low    = math.floor(b * t)
    hard_high   = math.floor(c * t) - 1
    excl_low    = math.floor(c * t)

    return {
        "easy":   {"abs_low": 0,          "abs_high": easy_high,
                   "pct_low": 0.0,        "pct_high": a},
        "medium": {"abs_low": medium_low,  "abs_high": medium_high,
                   "pct_low": a,          "pct_high": b},
        "hard":   {"abs_low": hard_low,    "abs_high": hard_high,
                   "pct_low": b,          "pct_high": c},
        "excl":   {"abs_low": excl_low,    "abs_high": t - 1,
                   "pct_low": c,          "pct_high": 1.0},
    }


# ── Scoring & distractor selection ────────────────────────────────────────────

def score_pool(requirements: list, pool: list, track: str) -> list:
    """Score each house in pool against the requirements. Return sorted descending."""
    results = []
    for feat in pool:
        satisfied = []
        for req in requirements:
            pred = req.get("predicate") if track == "explicit" else req.get("implied_predicate")
            if pred and verify_predicate(pred, feat):
                satisfied.append(req["id"])
        results.append({
            "house_index":            feat["house_index"],
            "satisfaction_count":     len(satisfied),
            "satisfied_requirements": satisfied,
        })
    return sorted(results, key=lambda x: -x["satisfaction_count"])


def select_distractors(
    scored: list,
    requirements: list,
    M: int,
    windows: dict,
) -> tuple:
    """
    Partition scored houses into hard / medium / easy tiers using percentage windows.

    Hard-tier diversity constraint: if a distractor fails on exactly one requirement,
    no two hard distractors in the same instance may fail on the same single requirement.

    Returns (hard[:M], medium[:M], easy[:M]).
    """
    all_req_ids = {r["id"] for r in requirements}
    total = len(requirements)

    easy_lo,   easy_hi   = windows["easy"]["abs_low"],   windows["easy"]["abs_high"]
    medium_lo, medium_hi = windows["medium"]["abs_low"],  windows["medium"]["abs_high"]
    hard_lo,   hard_hi   = windows["hard"]["abs_low"],    windows["hard"]["abs_high"]

    easy_candidates   = [x for x in scored if easy_lo   <= x["satisfaction_count"] <= easy_hi]
    medium_candidates = [x for x in scored if medium_lo <= x["satisfaction_count"] <= medium_hi]
    hard_candidates   = [x for x in scored if hard_lo   <= x["satisfaction_count"] <= hard_hi]

    # Final guard: no distractor satisfies all requirements (would be a spurious golden)
    for bucket in [easy_candidates, medium_candidates, hard_candidates]:
        bucket[:] = [x for x in bucket if x["satisfaction_count"] < total]

    # Diversity filter for hard tier
    random.shuffle(hard_candidates)
    seen_single_fail: set = set()
    diverse_hard: list = []
    for d in hard_candidates:
        failed = all_req_ids - set(d["satisfied_requirements"])
        if len(failed) == 1:
            fail_id = next(iter(failed))
            if fail_id in seen_single_fail:
                continue
            seen_single_fail.add(fail_id)
        diverse_hard.append(d)
        if len(diverse_hard) >= M:
            break

    random.shuffle(medium_candidates)
    random.shuffle(easy_candidates)

    return diverse_hard[:M], medium_candidates[:M], easy_candidates[:M]


# ── QC helpers ────────────────────────────────────────────────────────────────

def parse_json(text: str):
    """Extract JSON array from LLM response."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    return None


def validate_category_quotas(requirements: list, quotas: dict) -> list:
    """Return list of (category, actual, expected) for quota violations."""
    counts = Counter(r.get("category", "") for r in requirements)
    return [(cat, counts.get(cat, 0), exp)
            for cat, exp in quotas.items()
            if counts.get(cat, 0) != exp]


def _predicate_set(requirements: list, track: str) -> set:
    result = set()
    for r in requirements:
        pred = r.get("predicate") if track == "explicit" else r.get("implied_predicate")
        if pred:
            result.add(json.dumps(pred, sort_keys=True))
    return result


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def is_too_similar(new_reqs: list, accepted: list, track: str, threshold: float = 0.8) -> bool:
    new_sig = _predicate_set(new_reqs, track)
    for inst in accepted:
        if jaccard(new_sig, _predicate_set(inst["requirements"], track)) >= threshold:
            return True
    return False


def trim_to_words(text: str, max_words: int = 20) -> str:
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words])


def format_predicate_list(selected: list) -> str:
    """Format [(category, predicate)] as a numbered block for the LLM prompt."""
    lines = []
    for i, (cat, pred) in enumerate(selected):
        rid = f"r{i+1:02d}"
        display = CATEGORY_DISPLAY.get(cat, cat)
        desc = predicate_description(pred)
        lines.append(f"[{rid}] Category: {display}")
        lines.append(f"     Predicate: {pred['type']}  params: {json.dumps(pred['params'])}")
        lines.append(f"     Meaning: {desc}")
        lines.append("")
    return "\n".join(lines)


# ── Instance builder ──────────────────────────────────────────────────────────

def build_instance(
    instance_id: str,
    track: str,
    golden_feat: dict,
    requirements: list,
    hard: list,
    medium: list,
    easy: list,
    N: int,
    M: int,
    windows: dict,
) -> dict:
    all_req_ids = [r["id"] for r in requirements]
    total_reqs  = len(requirements)

    envs = [{
        "env_id":                 f"{golden_feat['split']}_{golden_feat['house_index']}",
        "house_index":            golden_feat["house_index"],
        "split":                  golden_feat["split"],
        "is_golden":              True,
        "satisfaction_count":     total_reqs,
        "satisfaction_pct":       1.0,
        "satisfied_requirements": all_req_ids,
        "failed_requirements":    [],
        "distractor_tier":        None,
        "synthetic":              False,
    }]

    for tier_name, tier_list in [("hard", hard), ("medium", medium), ("easy", easy)]:
        for d in tier_list:
            failed = [r for r in all_req_ids if r not in d["satisfied_requirements"]]
            pct = round(d["satisfaction_count"] / total_reqs, 4) if total_reqs else 0.0
            envs.append({
                "env_id":                 f"train_{d['house_index']}",
                "house_index":            d["house_index"],
                "split":                  "train",
                "is_golden":              False,
                "satisfaction_count":     d["satisfaction_count"],
                "satisfaction_pct":       pct,
                "satisfied_requirements": d["satisfied_requirements"],
                "failed_requirements":    failed,
                "distractor_tier":        tier_name,
                "synthetic":              False,
            })

    random.shuffle(envs)

    return {
        "instance_id":        instance_id,
        "type":               track,
        "N":                  N,
        "M":                  M,
        "total_requirements": total_reqs,
        "golden_env_id":      f"{golden_feat['split']}_{golden_feat['house_index']}",
        "requirements":       requirements,
        "environments":       envs,
        "tier_windows":       windows,
        "stats": {
            "total_environments": len(envs),
            "hard_distractors":   len(hard),
            "medium_distractors": len(medium),
            "easy_distractors":   len(easy),
            "req_count":          total_reqs,
            "golden_house_index": golden_feat["house_index"],
        },
    }


# ── Per-config generation ─────────────────────────────────────────────────────

def golden_candidate_order(golden_pool: list, golden_extras: dict | None, seed: int) -> list:
    """Order in which golden houses are tried: the seeded shuffle of the one-per-mix pool, then
    (with --goldens_per_mix > 1) further rounds cycling through the mixes in that same order, one
    more house per mix per round, so golden houses stay spread evenly across mixes."""
    rng = random.Random(seed)
    order = list(golden_pool)
    rng.shuffle(order)
    if golden_extras:
        sig = lambda f: tuple(sorted(f["room_type_counts"].items()))
        first_round = list(order)
        for r in range(max(len(v) for v in golden_extras.values())):
            order += [golden_extras[sig(f)][r] for f in first_round
                      if r < len(golden_extras.get(sig(f), []))]
    return order


def generate_config(
    N: int,
    M: int,
    track: str,
    n_instances: int,
    all_features: list,
    golden_pool: list,
    used_golden: set,
    model: str,
    seed: int,
    out_path: Path,
    golden_extras: dict | None = None,
    golden_order: list | None = None,
    llm_rounds: int = 1,
    tier_fractions: tuple = TIER_FRACTIONS,
    jaccard_max: float = JACCARD_MAX,
) -> list:
    """
    Generate `n_instances` instances for one (N, M, track) configuration.
    Saves incrementally to out_path and returns the list of instances. golden_order: house indices
    to try first, in order (then the usual order); llm_rounds: explicit-track LLM rounds per golden
    house (rounds after the first draw a fresh reply under their own cache key).
    """
    total_reqs   = 7 * N
    tier_windows = compute_tier_windows(total_reqs, tier_fractions)
    exp_quotas   = make_explicit_quotas(N)
    imp_quotas   = make_category_quotas(N)

    # Resume from partial file
    instances: list = []
    if out_path.exists():
        try:
            instances = json.loads(out_path.read_text())
            print(f"  Resumed {len(instances)} existing instances.")
        except Exception:
            pass

    # Collect already-used golden indices from resumed data
    local_used = set(used_golden)
    for inst in instances:
        for env in inst["environments"]:
            if env["is_golden"]:
                local_used.add(env["house_index"])

    order = golden_candidate_order(golden_pool, golden_extras, seed)
    if golden_order:  # these houses first, in the given order, then the usual order
        by_index = {f["house_index"]: f for f in all_features}
        order = [by_index[h] for h in golden_order] + [f for f in order if f["house_index"] not in set(golden_order)]
    candidates = iter(order)

    attempts = 0
    max_attempts = n_instances * 30

    while len(instances) < n_instances and attempts < max_attempts:
        attempts += 1

        try:
            golden_feat = next(candidates)
        except StopIteration:
            print("  WARNING: ran out of golden candidates.")
            break

        hidx = golden_feat["house_index"]
        if hidx in local_used:
            continue

        inst_num    = len(instances)
        instance_id = f"{track[:3]}_{inst_num+1:04d}"
        print(f"  [{instance_id}] house #{hidx} ({golden_feat['room_count']} rooms)")

        feature_summary = format_for_prompt(golden_feat)

        # ── Explicit ──────────────────────────────────────────────────────────
        if track == "explicit":
            prompt = EXPLICIT_PROMPT.format(
                N=N,
                total_k=total_reqs,
                total_k_padded=f"{total_reqs:02d}",
                feature_summary=feature_summary,
            )
            skip = None
            for llm_round in range(llm_rounds):  # --llm_rounds 1: one round, as before
                if llm_round:
                    print(f"    Retry: LLM round {llm_round + 1}/{llm_rounds} after: {skip}")
                tag = f"round{llm_round + 1}" if llm_round else ""  # round 1 keeps the original cache key
                requirements = None
                for attempt_llm in range(3):
                    temp = 1.0 if attempt_llm < 2 else 0.3
                    try:
                        print(f"    LLM call (attempt {attempt_llm+1}, temp={temp}) …")
                        response, _ = generate(prompt, model_name=model, temperature=temp,
                                               house_index=hidx, cache_tag=tag)
                        requirements = parse_json(response)
                        if requirements:
                            break
                        time.sleep(2)
                    except Exception as e:
                        print(f"    Error: {e}")
                        time.sleep(5)

                if not requirements:
                    skip = "LLM parse failed."
                    continue

                valid_reqs = []
                for req in requirements:
                    pred = req.get("predicate")
                    ok = verify_predicate(pred, golden_feat) if pred else False
                    req["_verified"] = ok
                    if ok:
                        valid_reqs.append(req)

                print(f"    Verified: {len(valid_reqs)}/{len(requirements)}")

                if len(valid_reqs) < total_reqs:
                    skip = f"{len(valid_reqs)}/{total_reqs} (hard 7N enforcement)."
                    continue

                violations = validate_category_quotas(valid_reqs, exp_quotas)
                if violations:
                    for cat, actual, expected in violations:
                        print(f"    [WARN] quota miss '{cat}': {actual}/{expected}")
                    skip = "category quotas not met."
                    continue
                skip = None
                break
            if skip:
                print(f"    SKIP: {skip}")
                continue

            requirements = valid_reqs[:total_reqs]

        # ── Implicit ──────────────────────────────────────────────────────────
        else:
            inst_rng  = random.Random(seed + inst_num * 1000)
            pred_pool = enumerate_candidate_predicates(golden_feat)
            selected  = sample_implicit_predicates(pred_pool, imp_quotas, inst_rng,
                                                   crossfill=True)
            print(f"    Sampled {len(selected)} predicates.")

            if len(selected) < total_reqs // 2:
                print(f"    SKIP: too few predicates ({len(selected)}/{total_reqs}).")
                continue

            prompt = IMPLICIT_STATEMENT_PROMPT.format(
                predicate_list=format_predicate_list(selected),
                n=len(selected),
            )
            texts = None
            for attempt_llm in range(3):
                temp = 1.0 if attempt_llm < 2 else 0.3
                try:
                    print(f"    LLM call (attempt {attempt_llm+1}, temp={temp}) …")
                    response, _ = generate(prompt, model_name=model,
                                           temperature=temp, house_index=hidx)
                    texts = parse_json(response)
                    if isinstance(texts, list) and texts:
                        break
                    time.sleep(2)
                except Exception as e:
                    print(f"    Error: {e}")
                    time.sleep(5)

            if not texts:
                print("    SKIP: LLM parse failed.")
                continue

            requirements = []
            for i, (cat, pred) in enumerate(selected):
                text = texts[i] if i < len(texts) else ""
                if len(text.split()) > 20:
                    text = trim_to_words(text, 20)
                requirements.append({
                    "id":                f"r{i+1:02d}",
                    "text":              text,
                    "category":          CATEGORY_DISPLAY.get(cat, cat),
                    "implied_predicate": pred,
                    "_verified":         True,
                })

        # ── Score & select distractors ─────────────────────────────────────────
        pool   = [f for f in all_features if f["house_index"] != hidx]
        scored = score_pool(requirements, pool, track)
        hard, medium, easy = select_distractors(scored, requirements, M, tier_windows)
        print(f"    Distractors — hard: {len(hard)}  medium: {len(medium)}  easy: {len(easy)}")
        if min(len(hard), len(medium), len(easy)) < M:
            # A short tier would give that tier's sessions a smaller pool than every other instance.
            print(f"    SKIP: fewer than {M} distractors in a tier.")
            continue

        if is_too_similar(requirements, instances, track, threshold=jaccard_max):
            print(f"    SKIP: Jaccard ≥ {jaccard_max} with existing instance.")
            continue

        inst = build_instance(
            instance_id, track, golden_feat,
            requirements, hard, medium, easy,
            N, M, tier_windows,
        )
        instances.append(inst)
        local_used.add(hidx)
        used_golden.add(hidx)

        # Incremental save
        out_path.write_text(json.dumps(instances, indent=2))
        print(f"    Saved. Total: {len(instances)}/{n_instances}")

    print(f"  Done: {len(instances)}/{n_instances} instances → {out_path.name}")
    return instances


# ── Main ──────────────────────────────────────────────────────────────────────

def build_golden_pool(all_features: list, min_rooms: int = MIN_ROOMS, goldens_per_mix: int = 1,
                      seed: int = 42) -> tuple[list, dict | None]:
    """(golden_pool, golden_extras): one house per room-type mix (the one with the most rooms, at least
    min_rooms), and with goldens_per_mix > 1 up to goldens_per_mix - 1 further houses per mix, drawn
    with random.Random(seed + 1) (golden_candidate_order cycles through them after the first round)."""
    rich = [f for f in all_features if f["room_count"] >= min_rooms]
    seen_sigs, golden_pool = set(), []
    for f in sorted(rich, key=lambda x: -x["room_count"]):
        sig = tuple(sorted(f["room_type_counts"].items()))
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            golden_pool.append(f)

    golden_extras = None
    if goldens_per_mix > 1:
        # Up to goldens_per_mix - 1 further houses per mix, drawn at random within the mix.
        by_sig: dict = {}
        chosen = {f["house_index"] for f in golden_pool}
        for f in rich:
            if f["house_index"] not in chosen:
                by_sig.setdefault(tuple(sorted(f["room_type_counts"].items())), []).append(f)
        extra_rng = random.Random(seed + 1)
        golden_extras = {k: extra_rng.sample(v, min(len(v), goldens_per_mix - 1))
                         for k, v in sorted(by_sig.items())}
    return golden_pool, golden_extras
