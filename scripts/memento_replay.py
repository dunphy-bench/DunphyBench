#!/usr/bin/env python3
"""Replay logged sessions through a MeMento memory service and the frozen policy (vLLM): an offline reading test.

For every logged session (interaction.json + saved frames): /reset the memory service, then walk the logged turns.  At sampled
turns (every decision turn = switch / submit, the last turn, and every --every-th navigation turn) the agent asks the service
for its memory, builds the prompt exactly as in a live session and queries vLLM; our reply is recorded next to the logged one.
Afterwards the LOGGED step (observation, action, frames) is posted to the service, so the memory always follows the logged
trajectory, never our replies.  With --force-final the last turn carries the engine's "budget almost exhausted" notice.

Works with any memory service (soft records, v3 text records, ...), so the same trajectories give a paired comparison of what the
frozen policy does with each memory format.  Run in the `dunphy` env:

  PYTHONPATH=src python scripts/memento_replay.py \
      --sessions "results/memento_eval/N1M19_*_text_records_full/*" --data-dir data/test \
      --service http://127.0.0.1:8700 --api-base http://127.0.0.1:8511/v1 --out results/memento_replay/replay.jsonl --hints --deep --force-final
"""
from __future__ import annotations

import argparse
import glob
from collections import defaultdict
from functools import lru_cache
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation.agents.base import AgentConfig  # noqa: E402
from evaluation.agents.memento_agent import MementoAgent, _jpeg_b64  # noqa: E402
from evaluation.engine.actions import parse_action  # noqa: E402
from memento.data import load_instances, observed_env_labels  # noqa: E402  (older logs label switch turns with the destination)

TYPE_OF = {"NavigateAction": "navigate", "SwitchEnvAction": "switch_env", "SubmitAction": "submit", "ToolCallAction": "tool_call", "parse_error": "parse_error"}


class ControlAgent(MementoAgent):
    """Replay-only client: caches the service's /memory response of a turn and serves transformed copies of it, so several memory
    controls can be queried on exactly the same memory (one service call)."""
    control = "soft"
    E = None          # (4, H) verdict-word input embeddings (adapter buffer), for the oracle control
    oracle = None     # {env label: oracle verdict codes} of this session (oracle control)
    _mem_cache = None

    def _post(self, path: str, payload: dict, retries: int = 3) -> dict:
        if path != "/memory":
            return super()._post(path, payload, retries)
        if self._mem_cache is None:
            self._mem_cache = super()._post(path, payload, retries)
        return transform_memory(self._mem_cache, self.control, self.E, self.oracle)


@lru_cache(maxsize=1)
def load_verdict_embeddings(path: str):
    """Load the adapter buffer or a standalone verdict embedding export."""
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    table = payload.get("state_dict", payload).get("verdict_emb")
    if not isinstance(table, torch.Tensor) or table.ndim != 2 or table.shape[0] != 4:
        raise ValueError(f"{path} must contain a verdict_emb tensor with four rows")
    return table


def _dec(b64: str):
    import base64, io, torch
    return torch.load(io.BytesIO(base64.b64decode(b64)), weights_only=True)


def _enc(t) -> str:
    import base64, io, torch
    buf = io.BytesIO(); torch.save(t.contiguous(), buf)
    return base64.b64encode(buf.getvalue()).decode()


def transform_memory(mem: dict, control: str, E, oracle: dict | None = None) -> dict:
    """soft: unchanged (MeMento) | oracle: the simulator-truth evidence states (ceiling), each as the exact input embedding
    of its state word."""
    import copy
    mem = copy.deepcopy(mem)
    blocks = mem.get("sr_blocks") or []
    if control == "soft" or not blocks:
        return mem
    for b in blocks:
        j = 0
        for p in b["parts"]:
            if "embeds" not in p:
                continue
            t = _dec(p["embeds"])
            p["embeds"] = _enc(E[int(oracle[b["env_label"]][j])].unsqueeze(0).to(t.dtype))
            j += 1
    return mem


@lru_cache(maxsize=16)
def subset_instances(data_dir: Path, subset: str | None) -> dict[str, dict]:
    return load_instances(data_dir, subset=subset)


def replay_instance(data_dir: Path, sd: Path, log: dict) -> dict:
    # Older logs identify the subset only in the run directory name.
    prefix = sd.parent.name.split("_", 1)[0]
    subset = log.get("subset") or (prefix if prefix.startswith("N") and "M" in prefix else None)
    return subset_instances(data_dir, subset)[log["instance_id"]]


def our_action(raw: str) -> tuple[str, str]:
    act, err = parse_action(raw or "")
    if act is None:
        return "parse_error", (err or "")[:80]
    name = type(act).__name__
    detail = getattr(act, "command", None) or getattr(act, "target", None) or getattr(act, "chosen_env_label", None) or ""
    return TYPE_OF.get(name, name), str(detail)


def logged_action_text(parsed: dict) -> str:
    t, d = parsed.get("action_type") or "", parsed.get("action_detail") or ""
    if t == "NavigateAction":
        return f"navigate → {d}"
    if t == "SwitchEnvAction":
        return f"switch_env → {d}"
    if t == "SubmitAction":
        return f"submit → {d}"
    return t.replace("Action", "").lower()


def replay_session(sd: Path, controls: list[str], a, lock: threading.Lock, fout) -> dict:
    log = json.loads((sd / "interaction.json").read_text())
    inst = replay_instance(Path(a.data_dir), sd, log)
    if not log["turns"]:
        raise ValueError(f"No turns in {sd}")
    cfg = AgentConfig(model=a.model, api_base=a.api_base, temperature=0.0, max_tokens=768, timeout_seconds=240.0, max_retries=4,
                      extra={"memento_service": a.service, "memento_hints": a.hints, "memento_deep": a.deep,
                             "memento_options": json.loads(a.options) if a.options else None})
    agent = ControlAgent(cfg)
    agent.skip_step_post = True
    if "oracle" in controls:
        agent.oracle = json.loads(Path(a.oracle).read_text())[str(sd)]
        agent.E = load_verdict_embeddings(a.verdict_emb)
    agent.reset(inst)
    try:
        recs = replay_turns(sd, log, inst, controls, a, agent)
    finally:
        agent.on_session_end({})
    # A new sequence supersedes records left by an interrupted write.
    for rec in recs[:len(controls)]:
        rec["replay_start"] = True
    with lock:
        for rec in recs:
            fout.write(json.dumps(rec) + "\n")
        fout.flush()
    return {"session": str(sd), "n": len(recs)}


def replay_turns(sd, log, inst, controls, a, agent):
    turns = log["turns"]
    env_pool = log["env_pool"]
    labels = [e["env_label"] for e in env_pool]
    golden = next((e["env_label"] for e in env_pool if e["is_golden"]), None)
    recs = []
    obs_envs = observed_env_labels(turns, env_pool, log.get("turn_attribution"))
    steps_in = {}
    for i, t in enumerate(turns):
        env_obs = obs_envs[i]
        steps_in[env_obs] = steps_in.get(env_obs, 0) + 1
        parsed = t.get("parsed") or {}
        ltype = TYPE_OF.get(parsed.get("action_type") or "", "parse_error")
        is_last = i == len(turns) - 1
        sample = is_last if a.final_only else (ltype in ("switch_env", "submit") or is_last or (i % a.every == 0))
        ego_p, map_p = sd / "images" / f"turn_{t['turn']:04d}_ego.jpg", sd / "images" / f"turn_{t['turn']:04d}_map.jpg"
        if not ego_p.exists():
            raise FileNotFoundError(ego_p)
        ego = Image.open(ego_p).convert("RGB")
        mp = Image.open(map_p).convert("RGB") if map_p.exists() else None
        if sample and a.max_turns and len(recs) // len(controls) >= a.max_turns and not is_last:
            sample = False
        if sample:
            obs = {"ego_image": ego, "map_image": mp, "requirements": inst["requirements"], "track": log.get("track"),
                   "env_index": labels.index(env_obs) if env_obs in labels else 0, "env_label": env_obs, "n_envs": len(env_pool),
                   "steps_in_env": steps_in[env_obs] - 1, "max_steps_per_env": a.max_steps_per_env, "total_steps": int(t["turn"]) - 1,
                   "max_steps_per_session": a.max_steps_per_session, "forced_switch": bool(t.get("forced_switch")),
                   "forced_submit": bool(t.get("forced_submit")) or (a.force_final and is_last), "step_history": turns[:i]}
            agent._mem_cache = None   # one /memory call per sampled turn, shared by all controls
            for control in controls:
                agent.control = control
                t0 = time.time()
                raw, _, _ = agent.act(obs)
                otype, odetail = our_action(raw)
                rec = {"session": str(sd), "instance_id": inst["instance_id"], "turn": t["turn"], "env_label": env_obs, "is_last": is_last,
                       "control": control, "golden": golden, "logged_type": ltype, "logged_detail": parsed.get("action_detail") or "",
                       "our_type": otype, "our_detail": odetail, "our_raw": raw or "", "input_tokens": agent.last_usage.get("input_tokens"),
                       "memory": agent.last_memory, "seconds": round(time.time() - t0, 2), "n_turns": len(turns), "is_correct_logged": log.get("is_correct")}
                recs.append(rec)
        # the LOGGED step goes into the memory
        agent._post("/step", {"session_id": agent.session_id, "env_label": env_obs, "observation": parsed.get("observation") or "",
                              "thoughts": parsed.get("thoughts") or "", "action": logged_action_text(parsed), "action_ok": bool((t.get("execution") or {}).get("success")),
                              "ego_jpeg_b64": _jpeg_b64(ego), "map_jpeg_b64": _jpeg_b64(mp) if mp is not None else None}, retries=6)
    return recs


def replay_rows(path: Path, repair_tail: bool = False):
    """Read JSONL, tolerating a torn final write after a process interruption."""
    if not path.exists():
        return
    with path.open("rb+" if repair_tail else "rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                return
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b"\n"):
                    raise
                if repair_tail:
                    f.truncate(pos)
                return
            if repair_tail and not line.endswith(b"\n"):
                f.write(b"\n")
            yield row


def completed_controls(path: Path) -> dict[str, set[str]]:
    done = defaultdict(set)
    for row in replay_rows(path, repair_tail=True):
        if row["is_last"]:
            done[row["session"]].add(row.get("control", "soft"))
    return done


def summarize(path: Path) -> dict:
    sessions = defaultdict(list)
    for row in replay_rows(path):
        key = (row.get("control", "soft"), row["session"])
        if row.get("replay_start"):
            sessions[key].clear()
        sessions[key].append(row)
    groups = defaultdict(list)
    for (control, _), rows in sessions.items():
        if rows[-1]["is_last"]:
            groups[control].extend(rows)
    return {control: control_metrics(rows) for control, rows in sorted(groups.items())}


def control_metrics(recs: list[dict]) -> dict:
    n = len(recs)
    if not n:
        return {}
    for r in recs:   # older records: re-derive the submitted label from the raw reply; logged correctness from the logged final submit
        if r["our_type"] == "submit" and not r["our_detail"] and "}" in (r.get("our_raw") or ""):
            t2, d2 = our_action(r.get("our_raw", ""))
            if t2 == "submit":
                r["our_detail"] = d2
        if r["is_last"] and r.get("is_correct_logged") is None:
            r["is_correct_logged"] = r["logged_type"] == "submit" and r["logged_detail"] == r["golden"]
    parse_ok = sum(1 for r in recs if r["our_type"] != "parse_error") / n
    dec = [r for r in recs if r["logged_type"] in ("switch_env", "submit")]
    nav = [r for r in recs if r["logged_type"] == "navigate"]
    last = [r for r in recs if r["is_last"]]
    def frac(rs, f):
        return round(sum(1 for r in rs if f(r)) / max(len(rs), 1), 3)
    out = {"turns": n, "sessions": len({r["session"] for r in recs}), "parse_ok": round(parse_ok, 3),
           "logged_decision_turns": len(dec), "we_also_leave_or_submit": frac(dec, lambda r: r["our_type"] in ("switch_env", "submit")),
           "logged_nav_turns": len(nav), "we_leave_or_submit_on_nav": frac(nav, lambda r: r["our_type"] in ("switch_env", "submit")),
           "we_submit_on_nonfinal": frac([r for r in recs if not r["is_last"]], lambda r: r["our_type"] == "submit"),
           "final_turns": len(last), "final_we_submit": frac(last, lambda r: r["our_type"] == "submit"),
           "final_submit_golden": frac(last, lambda r: r["our_type"] == "submit" and r["our_detail"] == r["golden"]),
           "final_submit_golden_among_submits": frac([r for r in last if r["our_type"] == "submit"], lambda r: r["our_detail"] == r["golden"]),
           "final_logged_correct": frac(last, lambda r: r["is_correct_logged"]),
           "mean_input_tokens": round(sum(r["input_tokens"] or 0 for r in recs) / n), "mean_seconds": round(sum(r["seconds"] for r in recs) / n, 2)}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sessions", help="glob of session dirs (interaction.json + images/)")
    p.add_argument("--data-dir")
    p.add_argument("--service")
    p.add_argument("--api-base", default="http://127.0.0.1:8511/v1")
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--out", required=True)
    p.add_argument("--max-sessions", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--every", type=int, default=6, help="sample every n-th navigation turn (decision turns and the last turn are always sampled)")
    p.add_argument("--max-turns", type=int, default=40, help="cap of sampled turns per session (the last turn is always kept)")
    p.add_argument("--max-steps-per-env", type=int, default=60)
    p.add_argument("--max-steps-per-session", type=int, default=1200)
    p.add_argument("--hints", action="store_true")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--force-final", action="store_true")
    p.add_argument("--final-only", action="store_true", help="query the policy only at the last logged turn (all steps still feed the memory)")
    p.add_argument("--controls", default="soft", help="comma list of memory controls queried on the same memory: soft,oracle")
    p.add_argument("--options", default=None, help="JSON per-session memory options sent with /reset")
    p.add_argument("--oracle", default=None, help="json {session dir: {env: oracle verdict codes}} for the oracle control")
    p.add_argument("--verdict-emb", default=None, help="MeMento adapter.pt or a standalone verdict_emb.pt for the oracle control")
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    if a.summary_only:
        print(json.dumps(summarize(out), indent=1)); return
    if not (a.sessions and a.data_dir and a.service):
        p.error("replay requires --sessions, --data-dir and --service")
    controls = list(dict.fromkeys(c.strip() for c in a.controls.split(",")))
    if set(controls) - {"soft", "oracle"}:
        p.error("--controls must contain soft or oracle")
    if "oracle" in controls and not (a.oracle and a.verdict_emb):
        p.error("oracle requires --oracle and --verdict-emb")
    dirs = sorted(Path(d) for d in glob.glob(a.sessions) if (Path(d) / "interaction.json").exists())
    done = completed_controls(out)
    dirs = [d for d in dirs if not set(controls).issubset(done.get(str(d), set()))][: a.max_sessions]
    print(f"{len(dirs)} sessions to replay", flush=True)
    failures = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    with out.open("a") as fout, ThreadPoolExecutor(a.workers) as pool:
        def job(sd):
            pending = [c for c in controls if c not in done.get(str(sd), set())]
            try:
                return replay_session(sd, pending, a, lock, fout)
            except Exception as exc:
                traceback.print_exc()
                return {"session": str(sd), "error": str(exc)[:200]}
        for i, r in enumerate(pool.map(job, dirs)):
            failures += int("error" in r)
            print(f"[{i + 1}/{len(dirs)}] {r}", flush=True)
    print(json.dumps(summarize(out), indent=1), flush=True)
    if failures:
        sys.exit(f"{failures} replay sessions failed. Rerun to retry them.")


if __name__ == "__main__":
    main()
