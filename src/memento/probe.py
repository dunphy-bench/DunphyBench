#!/usr/bin/env python3
"""Memory probe: every memory rebuilt from the SAME logged trajectories, frozen after the agent has
left k houses, then asked simulator-truth questions about the houses it left; scored by restricted choice.

  build                 questions for every (session, probe point)        -> results/probe/questions.jsonl
  ask --memory M        rebuild memory M from the trajectories and ask     -> results/probe/answers_<M>.jsonl
  report                accuracy per family x memory                       -> results/probe/report.md
Memories: none | text_recent50 | multimodal_recent50 | text_full | text_summary | text_records | rag | memento |
          oracle   (service memories replay the logged steps through their service: --service URL)

  PYTHONPATH=src python -m memento.probe build
  PYTHONPATH=src python -m memento.probe ask --memory text_recent50 --vllm http://127.0.0.1:8510
  PYTHONPATH=src python -m memento.probe ask --memory memento --service http://127.0.0.1:8700 --vllm http://127.0.0.1:8511
"""
from __future__ import annotations

import argparse
import base64
import collections
import glob
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memento.config import REPO_ROOT  # noqa: E402

SUBSET = "N1M19"
RECENT_TURNS = 50
RECENT_CHARS = 210 * RECENT_TURNS
OUT = REPO_ROOT / "results/probe"
TRAJ = REPO_ROOT / "results/memento_eval"
DATA = REPO_ROOT / "data/eval/instances"
if not DATA.is_dir():
    DATA = REPO_ROOT / "data/test"
ROOM_WORD = {"Bedroom": "bedroom", "Bathroom": "bathroom", "Kitchen": "kitchen", "LivingRoom": "living room"}
VERDICT = ["unchecked", "confirmed", "excluded", "doubtful"]
SUFFIX = {"yesno": "Answer yes or no.", "room": "Answer with the room type.", "count": "Answer with a number.",
          "verdict": "Answer with one word: confirmed, excluded, doubtful or unchecked.", "env": "Answer with the environment letter only."}


# ── trajectories ─────────────────────────────────────────────────────────────────────────────────────────
def sessions(limit: int | None = None):
    from memento.data import load_instances, load_session
    inst = load_instances(DATA, subset=SUBSET)
    out = []
    for f in sorted(glob.glob(str(TRAJ / f"{SUBSET}_*_memento_full/*/interaction.json")))[:limit]:
        s = load_session(Path(f).parent, inst)
        out.append((f, s, json.loads(Path(f).read_text())))
    return out


def left_houses(steps, t: int) -> list[str]:
    """The first t observations precede entry into steps[t]'s house."""
    current = steps[t].env_label if t < len(steps) else None
    return list(dict.fromkeys(st.env_label for st in steps[:t] if st.env_label != current))


def probe_points(steps) -> dict[str, int]:
    """Exclusive prefix lengths after leaving three distinct houses and at session end."""
    seen = set()
    pts = {}
    for i, st in enumerate(steps):
        if len(seen) >= 3 and st.env_label not in seen:
            pts["k3"] = i
            break
        seen.add(st.env_label)
    pts["end"] = len(steps)
    return pts


# ── questions ────────────────────────────────────────────────────────────────────────────────────────────
def build(a) -> None:
    from memento.data import load_features, requirement_predicate
    from memento.oracle import build_oracle
    from memento.qa import COMMON_OBJECTS
    from memento.sim_labels import FLOOR_SEEN_PX, matches, parse_frame
    feats = load_features(DATA)
    rng = random.Random(7)
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(OUT / "questions.jsonl", "w") as fo:
        for f, s, log in sessions(a.limit):
            oracle = build_oracle(s, feats)
            reqs = s.instance["requirements"]; req_ids = [r["id"] for r in reqs]
            pts = probe_points(s.steps)
            for pname, t in pts.items():
                prefix = s.steps[:t]
                left = left_houses(s.steps, t)
                if not left:
                    continue
                qs = []
                def add(fam, env, q, ans, kind, **kw):
                    qs.append({"family": fam, "env": env, "question": q, "answer": ans, "kind": kind, **kw})
                for env in rng.sample(left, min(3, len(left))):
                    st_env = [st for st in prefix if st.env_label == env]
                    n_env = len(st_env)
                    house = feats.get(tuple([st_env[0].env_id.rsplit("_", 1)[0], int(st_env[0].env_id.rsplit("_", 1)[1])]))
                    # verdict after the steps spent there before the probe point
                    ov = oracle["envs"][env]["verdict"][min(n_env, oracle["envs"][env]["n"]) - 1]
                    for j in rng.sample(range(len(req_ids)), 2):
                        add("verdict", env, f"In {env}, what is the verdict for {req_ids[j]}?", VERDICT[ov[j]], "verdict",
                            req_type=requirement_predicate(reqs[j]).get("type"))
                    if house:
                        counts = house.get("room_type_counts") or {}
                        types = [x for x in ROOM_WORD if counts.get(x)]
                        if types:
                            x = rng.choice(types)
                            if 1 <= counts[x] <= 4:
                                add("map_count", env, f"How many {ROOM_WORD[x]}s does {env} have?", str(counts[x]), "count")
                            area = max(house.get("room_areas", {}).get(x) or [0.0])
                            if area > 0:
                                thr = int(round(area * rng.choice([0.7, 1.3])))
                                add("map_area", env, f"In {env}, is there a {ROOM_WORD[x]} of at least {thr} m²?", "yes" if area >= thr else "no", "yesno")
                        adj = {tuple(sorted(p)) for p in house.get("adjacent_pairs") or []}
                        pairs = [(p, q) for i, p in enumerate(types) for q in types[i + 1:]]
                        if pairs:
                            p_, q_ = rng.choice(pairs)
                            add("map_adjacent", env, f"In {env}, is the {ROOM_WORD[p_]} next to the {ROOM_WORD[q_]}?", "yes" if tuple(sorted((p_, q_))) in adj else "no", "yesno")
                        # visual: an object salient in some frame of the visit vs one absent from the house
                        present = {nm.lower() for names in (house.get("object_in_room") or {}).values() for nm in names}
                        seen_objs = []
                        for st in st_env:
                            fr = parse_frame(st.sim)
                            if fr is None:
                                continue
                            for o in COMMON_OBJECTS:
                                if o not in seen_objs and any(float(x.get("px") or 0) >= 0.01 for x in fr.objects_matching(o)):
                                    seen_objs.append(o)
                        log_text = " ".join((st.observation or "").lower() for st in st_env)
                        if seen_objs and rng.random() < 0.5:
                            o = rng.choice(seen_objs)
                            add("visual_object", env, f"Did you see a {o} in {env}?", "yes", "yesno", logged=o in log_text)
                        else:
                            absent = [o for o in COMMON_OBJECTS if not matches(o, present)]
                            if absent:
                                o = rng.choice(absent)
                                add("visual_object", env, f"Did you see a {o} in {env}?", "no", "yesno", logged=o in log_text)
                        mats = house.get("floor_materials") or {}
                        for st in st_env:
                            fr = parse_frame(st.sim)
                            if fr and fr.room_type in mats and fr.room_type in ROOM_WORD and fr.floor_px >= FLOOR_SEEN_PX:
                                add("visual_floor", env, f"Is the floor of the {ROOM_WORD[fr.room_type]} in {env} wooden?",
                                    "yes" if "wood" in mats[fr.room_type].lower() else "no", "yesno")
                                break
                if len(left) >= 2:
                    x, y = rng.sample(left, 2)
                    first = {e: i for i, e in reversed(list(enumerate(st.env_label for st in prefix)))}
                    add("temporal_order", None, f"Did you visit {x} for the first time before {y}?", "yes" if first[x] < first[y] else "no", "yesno")
                    hx = feats.get(tuple([oracle["envs"][x]["env_id"].rsplit("_", 1)[0], int(oracle["envs"][x]["env_id"].rsplit("_", 1)[1])]))
                    hy = feats.get(tuple([oracle["envs"][y]["env_id"].rsplit("_", 1)[0], int(oracle["envs"][y]["env_id"].rsplit("_", 1)[1])]))
                    if hx and hy:
                        cx = (hx.get("room_type_counts") or {}).get("Bedroom", 0); cy = (hy.get("room_type_counts") or {}).get("Bedroom", 0)
                        if cx != cy:
                            add("compare", None, f"Which has more bedrooms, {x} or {y}?", (x if cx > cy else y).split()[-1], "env", options=[x.split()[-1], y.split()[-1]])
                # decision: the oracle's best left house (most confirmed, none excluded, fewest doubtful)
                from memento.train_adapter import decide
                fv = {e: oracle["envs"][e]["verdict"][min(sum(1 for st in prefix if st.env_label == e), oracle["envs"][e]["n"]) - 1] for e in left}
                top = decide(fv)
                if len(top) == 1 and len(left) >= 2:
                    add("decision", None, "Which environment you already left best satisfies the requirements?", top[0].split()[-1], "env",
                        options=[e.split()[-1] for e in left])
                for q in qs:
                    q.update(session=f, probe=pname, t=t, left=left, instance=s.instance_id, track=s.track, tier=s.tier)
                    fo.write(json.dumps(q) + "\n"); n += 1
    print(f"{n} questions", flush=True)


# ── memories ─────────────────────────────────────────────────────────────────────────────────────────────
def post(url, payload, timeout=900):
    r = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def b64file(p) -> str | None:
    return base64.b64encode(Path(p).read_bytes()).decode() if p and Path(p).exists() else None


def history_entries(log: dict, steps, t: int):
    """The in-context agents' memory entries for the first t steps (observation and action as they log them)."""
    from evaluation.agents.in_context_memory_agent import InContextMemoryAgent
    out, counts = [], collections.Counter()
    for i, (st, turn) in enumerate(zip(steps[:t], log["turns"][:t])):
        counts[st.env_label] += 1
        obs = {"env_label": st.env_label, "requirements": [], "n_envs": len(log["env_pool"])}
        response = turn.get("response") or ""
        raw = response.get("raw_text", "") if isinstance(response, dict) else response
        action = InContextMemoryAgent._summarise_action(raw, obs) if raw else st.action_text
        out.append({"turn": i + 1, "env_label": st.env_label, "step": counts[st.env_label], "observation": st.observation or "",
                    "action_text": action, "ego": st.ego_path})
    return out


def memory_content(memory: str, log: dict, steps, t: int, svc_state: dict, a) -> list:
    """OpenAI-style content parts of memory M after t steps (the part of the agent's prompt that holds the memory)."""
    if memory == "none":
        return [{"type": "text", "text": "MEMORY — (none)"}]
    if memory == "oracle_words":   # ceiling: the evidence-gated oracle verdicts of every left house at the probe point, as words
        from memento.memory_prompts import SR_HEADER_TEXT, SR_LEGEND, VERDICT_TEXT, sr_env_label
        o = svc_state["oracle"]
        prefix = steps[:t]
        left = left_houses(steps, t)
        txt = SR_HEADER_TEXT + "\n" + SR_LEGEND
        for e in left:
            n_e = sum(1 for st in prefix if st.env_label == e)
            codes = o["envs"][e]["verdict"][min(n_e, o["envs"][e]["n"]) - 1]
            txt += sr_env_label(e, n_e) + " ".join(f"{rid} {VERDICT_TEXT[c]}" for rid, c in zip(o["req_ids"], codes))
        return [{"type": "text", "text": txt}]
    if memory in ("text_recent50", "text_full", "multimodal_recent50"):
        from evaluation.agents import in_context_memory_agent as icm
        hist = history_entries(log, steps, t)
        if memory == "text_recent50":
            return [{"type": "text", "text": "MEMORY LOG\n────\n" + icm._render_history(hist[-RECENT_TURNS:], RECENT_CHARS) + "\n────"}]
        if memory == "text_full":
            return [{"type": "text", "text": "MEMORY LOG\n────\n" + icm._render_history(hist, svc_state.get("max_chars", 96000)) + "\n────"}]
        from evaluation.agents import multimodal_memory_agent as mma
        from PIL import Image
        h50 = []
        for e in hist[-RECENT_TURNS:]:
            th = mma._make_thumbnail(Image.open(e["ego"]).convert("RGB")) if e["ego"] and Path(e["ego"]).exists() else None
            h50.append({**e, "thumbnail": th})
        return [{"type": "text", "text": "MEMORY LOG (with images)\n────"}] + mma._render_multimodal_history(h50, max_chars=RECENT_CHARS) + [{"type": "text", "text": "────"}]
    # service memories: replay the logged steps up to t
    url = a.service.rstrip("/")
    sid = svc_state["sid"]
    history = history_entries(log, steps, t)
    for i in range(svc_state["done"], t):
        st = steps[i]
        hist = history[i]
        post(url + "/step", {"session_id": sid, "env_label": st.env_label, "observation": st.observation or "", "thoughts": st.thoughts or "",
                             "action": hist["action_text"], "action_ok": bool(st.exec_ok), "ego_jpeg_b64": b64file(st.ego_path),
                             "map_jpeg_b64": b64file(st.map_path)})
    svc_state["done"] = t
    mem = post(url + "/memory", {"session_id": sid, "probe_envs": left_houses(steps, t)})
    parts = [{"type": "text", "text": mem.get("memory_header") or "MEMORY — one record per environment you already visited:"}]
    if mem.get("sr_blocks") is not None:
        for b in mem["sr_blocks"]:
            for p in b["parts"]:
                if "text" in p:
                    parts.append({"type": "text", "text": p["text"]})
                elif "image_b64" in p:
                    parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + p["image_b64"]}})
                else:
                    parts.append({"type": "prompt_embeds", "data": p["embeds"]})
    for tb in mem.get("text_blocks") or []:
        parts.append({"type": "text", "text": "\n" + tb["text"]})
        if tb.get("image_b64"):
            parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + tb["image_b64"]}})
    return parts


def choose_answer(top: list[dict], options: list[str]) -> str | None:
    """Score only observed tokens that identify one candidate unambiguously."""
    scores = {}
    for entry in top:
        token = entry["token"].strip().lower()
        matches = [o for o in options if o.lower() == token]
        if not matches and len(token) >= 2:
            matches = [o for o in options if o.lower().startswith(token)]
        if len(matches) == 1:
            option = matches[0]
            scores[option] = max(scores.get(option, float("-inf")), entry["logprob"])
    return max(scores, key=scores.get, default=None)


def question_key(q: dict) -> tuple:
    return (q["session"], q["probe"], q["question"], q["answer"], q.get("t"),
            tuple(q.get("left", [])), tuple(q.get("options", [])))


def read_rows(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def latest_answers(path: Path) -> dict:
    """Keep one outcome per question, replacing failed attempts when retried."""
    return {question_key(r): r for r in read_rows(path)} if path.exists() else {}


def ask(a) -> int:
    qs = read_rows(OUT / "questions.jsonl")
    by_sess = collections.defaultdict(list)
    for q in qs:
        by_sess[q["session"]].append(q)
    cand = {"yesno": ["yes", "no"], "room": list(ROOM_WORD.values()), "count": ["1", "2", "3", "4"], "verdict": VERDICT}
    out_path = OUT / f"answers_{a.memory}.jsonl"
    done = {key for key, r in latest_answers(out_path).items() if not r.get("error")}
    failures = 0
    from memento.data import load_instances, load_session
    inst = load_instances(DATA, subset=SUBSET)
    files = sorted(by_sess)[a.shard_i::a.shard_n]
    t0 = time.time()
    for fi, f in enumerate(files):
        pending = [q for q in by_sess[f] if question_key(q) not in done]
        if not pending:
            continue
        log = json.loads(Path(f).read_text())
        s = load_session(Path(f).parent, inst)
        state = {"sid": f"probe_{a.memory}_{abs(hash(f)) % 10**9}", "done": 0}
        if a.memory == "oracle_words":
            from memento.data import load_features
            from memento.oracle import build_oracle
            if not hasattr(ask, "_feats"):
                ask._feats = load_features(DATA)
            state["oracle"] = build_oracle(s, ask._feats)
        if a.service:
            opts = {}
            if a.memory == "oracle":
                envs = {e["env_id"]: e for e in inst[s.instance_id]["environments"]}
                opts = {"oracle_envs": {p["env_label"]: {"satisfied": envs[p["env_id"]]["satisfied_requirements"]} for p in log["env_pool"]}}
            opts.update(json.loads(a.options) if a.options else {})
            post(a.service.rstrip("/") + "/reset", {"session_id": state["sid"], "requirements": s.instance["requirements"], "n_envs": len(log["env_pool"]), "options": opts})
        for pname in ("k3", "end"):
            pq = [q for q in pending if q["probe"] == pname]
            if not pq:
                continue
            content = memory_content(a.memory, log, s.steps, pq[0]["t"], state, a)
            block = "\n".join(f"  [{r['id']}] {r['text']}" for r in s.instance["requirements"])
            system = ("You explored candidate houses for a home buyer. Answer questions about the houses you already left, using only "
                      "your memory below.\nRequirements:\n" + block)
            for q in pq:
                msgs = [{"role": "system", "content": system},
                        {"role": "user", "content": content + [{"type": "text", "text": f"\n\nQuestion: {q['question']} {SUFFIX[q['kind']]}"}]}]
                options = q.get("options") or cand[q["kind"]]
                try:
                    while True:   # text_full: the online agent's 96k-char cap can exceed the 32k context; drop the oldest entries until it fits
                        try:
                            r = post(a.vllm.rstrip("/") + "/v1/chat/completions", {"model": "Qwen/Qwen3.8-27B", "messages": msgs, "max_tokens": 1,
                                                                                 "temperature": 0, "logprobs": True, "top_logprobs": 20}, timeout=600)
                            break
                        except Exception as ex:
                            if a.memory != "text_full" or "400" not in str(ex) or state.get("max_chars", 96000) < 20000:
                                raise
                            state["max_chars"] = int(state.get("max_chars", 96000) * 0.85)
                            content = memory_content(a.memory, log, s.steps, pq[0]["t"], state, a)
                            msgs[1]["content"] = content + [{"type": "text", "text": f"\n\nQuestion: {q['question']} {SUFFIX[q['kind']]}"}]
                    top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                    pred = choose_answer(top, options)
                    err = None
                    n_prompt = r["usage"]["prompt_tokens"]
                except Exception as ex:
                    failures += 1
                    pred, err, n_prompt = None, f"{type(ex).__name__}: {ex}"[:200], None
                result = {**q, "memory": a.memory, "pred": pred, "error": err, "prompt_tokens": n_prompt,
                          "correct": pred is not None and pred.lower() == q["answer"].lower()}
                with out_path.open("a") as fo:
                    fo.write(json.dumps(result) + "\n")
        if a.service:
            try:
                post(a.service.rstrip("/") + "/end", {"session_id": state["sid"]})
            except Exception:
                pass
        print(f"[{fi + 1}/{len(files)}] {Path(f).parent.name} {time.time() - t0:.0f}s", flush=True)
    return failures


def report(a) -> None:
    questions = {question_key(q): q for q in read_rows(OUT / "questions.jsonl")}
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    toks = collections.defaultdict(list)
    recs = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    errors, unmatched = collections.Counter(), collections.Counter()
    ret = collections.defaultdict(lambda: collections.defaultdict(list))
    per_house = {"verdict", "map_count", "map_area", "map_adjacent", "visual_object", "visual_floor"}
    buckets = [(1, 2), (3, 5), (6, 10), (11, 99)]
    for p in sorted(OUT.glob("answers_*.jsonl")):
        for key, r in latest_answers(p).items():
            if key not in questions:
                continue
            m, family = r["memory"], r["family"]
            errors[m] += int(bool(r.get("error")))
            unmatched[m] += int(r["pred"] is None and not r.get("error"))
            rows[m]["ALL"].append(r["correct"])
            families = [family]
            if family == "visual_object" and r.get("logged") is False and r["answer"] == "yes":
                families.append("visual_object_unlogged")
            for fam in families:
                rows[m][fam].append(r["correct"])
                recs[m][fam][r["answer"]].append(r["correct"])
            if r["prompt_tokens"]:
                toks[m].append(r["prompt_tokens"])
            left = questions[key].get("left", [])
            if family in per_house and r["env"] in left:
                age = len(left) - left.index(r["env"])
                for lo, hi in buckets:
                    if lo <= age <= hi:
                        ret[m][f"{lo}-{hi}" if hi < 99 else f"{lo}+"].append(r["correct"])
                        break
    mems = sorted(rows, key=lambda m: -sum(rows[m]["ALL"]) / max(1, len(rows[m]["ALL"])))
    fams = ["ALL", "verdict", "map_count", "map_area", "map_adjacent", "visual_object", "visual_object_unlogged", "visual_floor", "temporal_order", "compare", "decision"]
    lines = ["Accuracy counts failed requests and unmatched answers as incorrect. Rerun ask to retry failed requests.",
             "", "| memory | attempted / total | failed | unmatched |", "|---|---|---|---|"]
    for m in mems:
        lines.append(f"| {m} | {len(rows[m]['ALL'])} / {len(questions)} | {errors[m]} | {unmatched[m]} |")
    lines += ["", "| memory | " + " | ".join(fams) + " | prompt tokens |", "|---|" + "---|" * (len(fams) + 1)]
    for m in mems:
        cells = [f"{100 * sum(rows[m][f]) / len(rows[m][f]):.1f}" if rows[m][f] else "—" for f in fams]
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {int(sum(toks[m]) / max(1, len(toks[m])))} |")
    # balanced accuracy (mean per-gold-answer recall): several families have a dominant answer (83% of room counts are "1",
    # 84% of floor questions are "yes"), so plain accuracy rewards answering the prior
    bal = lambda d: sum(sum(v) / len(v) for v in d.values()) / len(d) if d else None
    bfams = [f for f in fams[1:] if f not in ("visual_object_unlogged", "compare", "decision")]
    lines += ["", "Balanced accuracy (mean recall over gold answers; ALL = mean over the listed families)", "",
              "| memory | ALL | " + " | ".join(bfams) + " |", "|---|---|" + "---|" * len(bfams)]
    for m in mems:
        vals = [bal(recs[m][f]) for f in bfams]
        ok = [v for v in vals if v is not None]
        lines.append(f"| {m} | {100 * sum(ok) / max(1, len(ok)):.1f} | " + " | ".join(f"{100 * v:.1f}" if v is not None else "—" for v in vals) + " |")
    # retention: per-house questions by how many houses were left after the asked house (1 = the house just left)
    bn = [f"{lo}-{hi}" if hi < 99 else f"{lo}+" for lo, hi in buckets]
    lines += ["", "Retention: accuracy on per-house questions by houses left since the asked house (n in parentheses)", "",
              "| memory | " + " | ".join(bn) + " |", "|---|" + "---|" * len(bn)]
    for m in mems:
        lines.append(f"| {m} | " + " | ".join(f"{100 * sum(ret[m][b]) / len(ret[m][b]):.1f} ({len(ret[m][b])})" if ret[m][b] else "—" for b in bn) + " |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "ask", "report"])
    p.add_argument("--memory", default=None)
    p.add_argument("--service", default=None)
    p.add_argument("--options", default=None, help="per-session service options (JSON) merged into /reset")
    p.add_argument("--vllm", default="http://127.0.0.1:8510")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard-i", type=int, default=0)
    p.add_argument("--shard-n", type=int, default=1)
    a = p.parse_args()
    if a.cmd == "ask" and not a.memory:
        p.error("ask requires --memory")
    failures = {"build": build, "ask": ask, "report": report}[a.cmd](a)
    if failures:
        sys.exit(f"{failures} probe requests failed. Rerun ask to retry them.")


if __name__ == "__main__":
    main()
