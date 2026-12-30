"""Sessions (interaction.json + saved frames + per-turn simulator ground truth), benchmark instances and house
features, as produced by src/evaluation/engine/session.py and task_generation/.

A *session* is one benchmark instance played by one agent: an ordered list of steps over the anonymised
environment pool.  Steps carry the agent's own text (observation / thoughts / action), the paths of the ego
and map frames shown at that step, and the `sim` record (room, pose, objects in frame) that the engine logs
for training labels only.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator



@dataclass
class Step:
    turn: int
    step_in_env: int
    env_label: str
    env_id: str
    is_golden: bool
    observation: str
    thoughts: str
    action_type: str          # NavigateAction | SwitchEnvAction | SubmitAction | ToolCallAction | parse_error
    action_detail: str
    exec_ok: bool
    exec_msg: str
    ego_path: Path | None
    map_path: Path | None
    sim: dict | None

    @property
    def action_text(self) -> str:
        t = self.action_type.replace("Action", "").lower()
        return f"{t} {self.action_detail}".strip()

    def text(self) -> str:
        """The step's textual content for the step encoder."""
        obs = (self.observation or "").strip()
        th = (self.thoughts or "").strip()
        return f"Observation: {obs}\nThoughts: {th}\nAction: {self.action_text}" + ("" if self.exec_ok else " (failed)")


@dataclass
class Session:
    session_dir: Path
    instance_id: str
    subset: str
    track: str
    tier: str
    agent_class: str
    env_pool: list[dict]                 # [{"env_label","env_id","is_golden","tier"}] in presentation order
    steps: list[Step]
    instance: dict | None = None         # benchmark instance (requirements, environments with truth)
    chosen_env_label: str | None = None
    is_correct: bool | None = None
    termination_reason: str | None = None

    @property
    def key(self) -> str:
        return str(self.session_dir)

    def env_order(self) -> list[str]:
        """Environment labels in first-visit order."""
        seen: list[str] = []
        for s in self.steps:
            if s.env_label not in seen:
                seen.append(s.env_label)
        return seen

    def steps_by_env(self) -> dict[str, list[Step]]:
        out: dict[str, list[Step]] = {}
        for s in self.steps:
            out.setdefault(s.env_label, []).append(s)
        return out

    def env_entry(self, env_label: str) -> dict:
        return next(e for e in self.env_pool if e["env_label"] == env_label)

    def truth(self, env_id: str) -> dict:
        """{'satisfied': set(req ids), 'failed': set(req ids), 'env': env dict} from the benchmark instance."""
        assert self.instance is not None, "attach the benchmark instance first"
        for env in self.instance["environments"]:
            if env["env_id"] == env_id:
                return {"satisfied": set(env.get("satisfied_requirements") or []),
                        "failed": set(env.get("failed_requirements") or []), "env": env}
        raise KeyError(env_id)


def _turn_to_step(turn: dict, img_dir: Path) -> Step:
    parsed = turn.get("parsed") or {}
    ex = turn.get("execution") or {}
    n = int(turn["turn"])
    ego, mp = img_dir / f"turn_{n:04d}_ego.jpg", img_dir / f"turn_{n:04d}_map.jpg"
    return Step(
        turn=n, step_in_env=int(turn.get("step_in_env") or 0), env_label=str(turn.get("env_label")),
        env_id=str(turn.get("env_id")), is_golden=bool(turn.get("is_golden")),
        observation=str(parsed.get("observation") or ""), thoughts=str(parsed.get("thoughts") or ""),
        action_type=str(parsed.get("action_type") or ""), action_detail=str(parsed.get("action_detail") or ""),
        exec_ok=bool(ex.get("success")), exec_msg=str(ex.get("message") or ""),
        ego_path=ego if ego.exists() else None, map_path=mp if mp.exists() else None, sim=turn.get("sim"),
    )


def observed_env_labels(turns: list[dict], env_pool: list[dict], attribution: str | None = None) -> list[str]:
    """The environment each turn's observation (text, frames, sim record) was made in.

    Logs with turn_attribution == "observed" (the current engine) already label every turn with that environment.  Older
    logs (all the training and evaluation sessions of the paper) were written AFTER the action executed, so a successful
    switch turn carries the DESTINATION environment's label, id and golden flag while its observation, frames and sim
    snapshot belong to the environment being left.  For those, the sim snapshot (taken before acting) names the observed
    house; without it the environment is tracked through the turns: a turn is observed where the previous turn ended,
    except after a forced advance (per-environment budget, logged before the advance), which the next turn flags with
    forced_switch."""
    if attribution == "observed":
        return [str(t.get("env_label")) for t in turns]
    labels = [e["env_label"] for e in env_pool]
    by_id = {e["env_id"]: e["env_label"] for e in env_pool}
    out: list[str] = []
    cur = labels[0] if labels else None
    for t in turns:
        h = (t.get("sim") or {}).get("house")
        if h and f"{h.get('split')}_{h.get('house_index')}" in by_id:
            obs_env = by_id[f"{h['split']}_{h['house_index']}"]
        else:
            if t.get("forced_switch") and out:   # the engine advanced after the previous turn
                prev = out[-1]
                obs_env = labels[min(labels.index(prev) + 1, len(labels) - 1)] if prev in labels else t.get("env_label")
            else:
                obs_env = cur if cur is not None else t.get("env_label")
        out.append(str(obs_env))
        cur = str(t.get("env_label"))   # where this turn ended (destination of a switch, otherwise unchanged)
    return out


def load_session(session_dir: str | Path, instances: dict[str, dict] | None = None,
                 results: dict[str, dict] | None = None, fix_switch_attribution: bool = True) -> Session:
    session_dir = Path(session_dir)
    log = json.loads((session_dir / "interaction.json").read_text())
    img_dir = session_dir / "images"
    steps = [_turn_to_step(t, img_dir) for t in log.get("turns") or []]
    if fix_switch_attribution and steps:
        pool = list(log.get("env_pool") or [])
        by_label = {e["env_label"]: e for e in pool}
        counts: dict[str, int] = {}
        for st, lab in zip(steps, observed_env_labels(log.get("turns") or [], pool, log.get("turn_attribution"))):
            if lab in by_label:
                st.env_label, st.env_id, st.is_golden = lab, str(by_label[lab]["env_id"]), bool(by_label[lab]["is_golden"])
            counts[st.env_label] = counts.get(st.env_label, 0) + 1
            st.step_in_env = counts[st.env_label]
    s = Session(session_dir=session_dir, instance_id=log["instance_id"], subset=log.get("subset", ""),
                track=log.get("track", ""), tier=log.get("tier", ""), agent_class=log.get("agent_class", ""),
                env_pool=list(log.get("env_pool") or []), steps=steps)
    if instances is not None:
        s.instance = instances.get(s.instance_id)
    r = (results or {}).get(s.instance_id)
    if r:
        s.chosen_env_label, s.is_correct, s.termination_reason = r.get("chosen_env_label"), r.get("is_correct"), r.get("termination_reason")
    else:  # derive from the last turn
        last = steps[-1] if steps else None
        if last and last.action_type == "SubmitAction" and last.exec_ok:
            s.chosen_env_label, s.termination_reason = last.action_detail, "submit"
    return s


def load_instances(data_dir: str | Path, subset: str | None = None) -> dict[str, dict]:
    """Index one subset by ID. Multiple subsets may reuse the same IDs."""
    out: dict[str, dict] = {}
    for p in sorted(Path(data_dir).glob("N*_*.json")):
        if subset and not p.name.startswith(subset + "_"):
            continue
        for inst in json.loads(p.read_text()):
            iid = inst["instance_id"]
            if iid in out:
                raise ValueError(f"Duplicate instance {iid} in {p}. Select a single subset.")
            out[iid] = inst
    return out


def load_features(data_dir: str | Path) -> dict[tuple[str, int], dict]:
    """(split, house_index) -> house feature vector, from every cache/feature_vectors_*.json under data_dir."""
    out: dict[tuple[str, int], dict] = {}
    for p in sorted((Path(data_dir) / "cache").glob("feature_vectors_*.json")):
        for f in json.loads(p.read_text()):
            out[(f.get("split", "train"), int(f["house_index"]))] = f
    return out


def features_for_env(features: dict[tuple[str, int], dict], env_id: str) -> dict | None:
    split, idx = env_id.rsplit("_", 1)
    return features.get((split, int(idx)))


def _results_index(run_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    p = run_dir / "results.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    out[r["instance_id"]] = r
                except (ValueError, KeyError):
                    continue
    return out


def iter_session_dirs(roots: Iterable[str | Path], pattern: str = "*_full") -> Iterator[tuple[Path, Path]]:
    """(run_dir, session_dir) for every finished session under results roots (run dirs named *_full)."""
    for root in roots:
        root = Path(root)
        for run_dir in sorted(p for p in root.glob(pattern) if p.is_dir()):
            for sd in sorted(p for p in run_dir.iterdir() if p.is_dir() and (p / "interaction.json").exists()):
                yield run_dir, sd


def load_sessions(roots: Iterable[str | Path], data_dir: str | Path, pattern: str = "*_full",
                  require_sim: bool = True, min_steps: int = 2) -> list[Session]:
    instances = load_instances(data_dir)
    out: list[Session] = []
    for run_dir, sd in iter_session_dirs(roots, pattern):
        results = _results_index(run_dir)
        try:
            s = load_session(sd, instances, results)
        except (OSError, ValueError, KeyError) as exc:
            print(f"skip {sd}: {type(exc).__name__}: {exc}")
            continue
        if s.instance is None or len(s.steps) < min_steps:
            continue
        if require_sim and not any(st.sim and "objects" in st.sim for st in s.steps):
            continue
        out.append(s)
    return out


def split_by_instance(sessions: list[Session], val_fraction: float = 0.1, seed: int = 17) -> tuple[list[Session], list[Session]]:
    """Train / validation split on instance ids (all sessions of an instance land on one side)."""
    ids = sorted({s.instance_id for s in sessions})
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    val_ids = set(ids[:n_val])
    return [s for s in sessions if s.instance_id not in val_ids], [s for s in sessions if s.instance_id in val_ids]


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def camel_to_words(name: str | None) -> str:
    return _CAMEL.sub(" ", name or "").replace("_", " ").strip().lower()


def requirement_predicate(req: dict) -> dict:
    return req.get("predicate") or req.get("implied_predicate") or {}
