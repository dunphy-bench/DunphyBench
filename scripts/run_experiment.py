#!/usr/bin/env python3
"""Queue and run the sessions of one paper experiment (every row of a paper table is one config below).

Experiments (each config runs 25 instances x 2 tracks x 3 tiers = 150 sessions):
  grid      Table 2: memory {none, text, multimodal} x tools {none, sketchpad, retriever, both} on N1M19 (12 configs)
  window    Fig. 5: text / multimodal recency window W in {25, 75, 100, 150, 200} x 4 tool settings on N1M19
            (W = 50 is the grid); W turns, 210 W characters, W/5 thumbnails
  scaling   Fig. 3 (right): the 12 grid configs on N{1,3,5}M{4,9,19} (N1M19 is the grid); 60 (M+1) steps per session
  memento   Tables 3-4, Fig. 7: MeMento, its memory baselines and ablations on N1M19 (memory services: memento_services.sh)
  collect   MeMento training trajectories: text / multimodal Recent-50 on the training split (data/train, N1M9)

Evaluation uses data/eval when installed, otherwise data/test. Override with --data-dir.

  python scripts/run_experiment.py list grid [--configs a,b]                       configs and session counts
  python scripts/run_experiment.py init grid --root results/grid_qwen38_27b --model Qwen/Qwen3.8-27B
  python scripts/run_experiment.py init grid --root results/grid_claude --model anthropic.claude-opus-5-5 --backend anthropic_bedrock
  python scripts/run_experiment.py run --root results/grid_qwen38_27b --ports 8510,8511 --render-gpus 0,1 --workers 32

`init` writes one task per session to <root>/queue/pending (finished or queued sessions are skipped, so it can be re-run).
`run` keeps --workers persistent AI2-THOR workers (scripts/run_eval_worker.py) busy until the queue is empty: worker i
uses vLLM port ports[i % len] (none for API backends) and renders on render_gpus[i % len]. A session that fails is
retried up to MAX_ATTEMPTS times. Each config's results go to <root>/<subset>_<track>_<tier>_<config>_full/.
Summaries: scripts/summarize.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
EVAL = REPO / "data" / "eval"
if not (EVAL / "instances").is_dir():
    EVAL = REPO / "data" / "test"
WORKER = REPO / "scripts" / "run_eval_worker.py"
TRACKS, TIERS = ("explicit", "implicit"), ("easy", "medium", "hard")
STEPS_PER_HOUSE, MAX_TOKENS, MAX_RETRIES, MAX_ATTEMPTS = 60, 768, 12, 4
CHARS_PER_TURN, TURNS_PER_THUMBNAIL, DEFAULT_THUMBNAILS = 210, 5, 10
API_MAX_TOKENS, API_TIMEOUT = 16384, 300   # API models reason before they answer

TOOLS = {"none": [], "sketchpad": ["--use-sketchpad"], "retriever": ["--use-retriever"],
         "both": ["--use-sketchpad", "--use-retriever"]}


def recent(kind: str, w: int) -> list[str]:
    """Text or multimodal recency window of w turns (210 w characters; multimodal: w/5 thumbnails)."""
    flags = ["--agent", {"text": "in_context_memory", "multimodal": "multimodal_memory"}[kind],
             "--max-history-turns", str(w), "--max-history-chars", str(CHARS_PER_TURN * w)]
    if kind == "multimodal" and w // TURNS_PER_THUMBNAIL != DEFAULT_THUMBNAILS:
        flags += ["--max-history-images", str(w // TURNS_PER_THUMBNAIL)]
    return flags


def memory_configs(windows=(50,)) -> dict[str, list[str]]:
    mem = {"mem-none": ["--agent", "memoryless"]} if 50 in windows else {}
    mem |= {f"mem-{kind}-w{w}": recent(kind, w) for w in windows for kind in ("text", "multimodal")}
    return {f"{m}_tools-{t}": mf + tf for m, mf in mem.items() for t, tf in TOOLS.items()}


GRID = memory_configs()
WINDOW = memory_configs((25, 75, 100, 150, 200))

# Memory services (scripts/memento_services.sh <config>): base port; replica r listens on base + r.
SERVICES = {"memento": 8700, "record_writer": 8710, "rag": 8720, "gist": 8730, "student": 8760,
            "text_records": 8620, "text_summary": 8630, "no_memory": 8680, "soft_tokens": 8601}
GUIDED = ["--memento-hints", "--memento-deep"]
# config -> (memory service, per-session options of that service)
MEMENTO = {
    "memento": ("memento", None),                                            # Tables 3-4: MeMento
    "memento_no_revisit": ("memento", {"explore_legend": False}),            # Fig. 7: reference MeMento of the first group
    "oracle_states": ("memento", "oracle"),                                  # Table 3: ground-truth evidence states
    "text_summary": ("text_summary", None),                                  # Table 3: text summarization
    "multimodal_retrieval": ("rag", None),                                   # Table 3: multimodal retrieval
    "text_judgment_records": ("text_records", None),                         # Table 3: text judgment records
    "no_left_memory": ("no_memory", None),                                   # Tables 3-4: no memory of left houses
    "gist_tokens": ("gist", None),                                           # Fig. 7: task-agnostic gist (8 tokens)
    "generic_soft_tokens": ("soft_tokens", None),                            # Fig. 7: generic soft tokens (128)
    "vlm_judgment_words": ("memento", {"verdict_source": "lm", "render": "text", "explore_legend": False}),  # Fig. 7
    "lora_text_writer": ("record_writer", None),                             # Fig. 7: LoRA text writer
    "student_network": ("student", None),                                    # Fig. 7: student network
}
MEMENTO_EXTRA = {   # agent-side rows of the memory tables (no memory service)
    "whole_log": ["--agent", "in_context_memory", "--max-history-turns", "100000", "--max-history-chars", "96000"],  # 32k context
    "text_recent50": recent("text", 50),
}


def experiment(name: str, data: str | None = None) -> dict:
    """{"data": dir, "configs": {config: flags}, "subsets": [...], "budget": fn(subset) -> session steps}"""
    exp = _experiment(name)
    if data:
        exp["data"] = Path(data).resolve()
    return exp


def _experiment(name: str) -> dict:
    nm = lambda s: tuple(int(x) for x in s[1:].split("M"))  # "N3M9" -> (3, 9)
    fixed = lambda s: 1200
    if name == "grid":
        return {"data": EVAL, "configs": GRID, "subsets": ["N1M19"], "budget": fixed}
    if name == "window":
        return {"data": EVAL, "configs": WINDOW, "subsets": ["N1M19"], "budget": fixed}
    if name == "scaling":
        subsets = [f"N{n}M{m}" for n in (1, 3, 5) for m in (4, 9, 19) if (n, m) != (1, 19)]
        return {"data": EVAL, "configs": GRID, "subsets": subsets,
                "budget": lambda s: STEPS_PER_HOUSE * (nm(s)[1] + 1)}
    if name == "memento":
        return {"data": EVAL, "configs": {**{c: None for c in MEMENTO}, **MEMENTO_EXTRA},
                "subsets": ["N1M19"], "budget": fixed}
    if name == "collect":
        return {"data": REPO / "data/train", "subsets": ["N1M9"], "budget": fixed,
                "configs": {c: GRID[c] for c in ("mem-text-w50_tools-none", "mem-multimodal-w50_tools-none")}}
    sys.exit(f"unknown experiment {name!r}")


def oracle_options(instance: dict, tier: str) -> dict:
    """True satisfied requirements of every house of the session's pool, by the label the engine gives it (pool order,
    no shuffling: Env A, Env B, ...)."""
    from evaluation.engine.loader import build_env_pool
    pool = build_env_pool(instance, tier, shuffle=False)
    return {"oracle_envs": {f"Env {chr(65 + k)}": {"satisfied": e["satisfied_requirements"]} for k, e in enumerate(pool)}}


def config_flags(exp: dict, config: str, instance: dict, tier: str, k: int, a) -> list[str]:
    flags = exp["configs"][config]
    if flags is not None:
        return flags
    service, opts = MEMENTO[config]
    port = SERVICES[service] + a.port_offset + k % a.service_replicas
    flags = ["--agent", "memento", "--memento-service", f"http://127.0.0.1:{port}",
             *(["--memento-hints"] if service == "soft_tokens" else GUIDED)]
    if opts == "oracle":
        opts = oracle_options(instance, tier)
    return flags + (["--memento-options", json.dumps(opts)] if opts else [])


def instances(data: Path) -> Path:
    return data / "instances" if (data / "instances").is_dir() else data


def sessions(exp: dict, configs: list[str]):
    """(subset, config, track, tier, instance) in queue order."""
    for subset in exp["subsets"]:
        for config in configs:
            for track in TRACKS:
                for inst in json.loads((instances(exp["data"]) / f"{subset}_{track}.json").read_text()):
                    for tier in TIERS:
                        yield subset, config, track, tier, inst


def select(exp: dict, names: str | None) -> list[str]:
    configs = names.split(",") if names else list(exp["configs"])
    unknown = [c for c in configs if c not in exp["configs"]]
    if unknown:
        sys.exit(f"unknown configs {unknown}; known: {list(exp['configs'])}")
    return configs


def cmd_list(a) -> None:
    exp = experiment(a.experiment, a.data_dir)
    configs = select(exp, a.configs)
    n = sum(1 for _ in sessions(exp, configs))
    print(f"{a.experiment}: {len(configs)} configs x {len(exp['subsets'])} subsets, {n} sessions")
    for c in configs:
        print(f"  {c:32s} {' '.join(exp['configs'][c] or ['memory service', MEMENTO[c][0]])}")


def task_name(path: Path) -> str:
    """Strip worker IDs, including repeated suffixes left by earlier retries."""
    return re.sub(r"(?:\.w\d+)+\.json$", ".json", path.name)


def cmd_init(a) -> None:
    exp = experiment(a.experiment, a.data_dir)
    root = Path(a.root).resolve()
    queue = root / "queue"
    for d in ("pending", "running", "done", "failed", "workers"):
        (queue / d).mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    existing = {task_name(p).split("__", 1)[1]
                for d in ("pending", "running", "done", "failed") for p in (queue / d).glob("*.json")}
    api = a.backend != "openai"
    n_new = 0
    for k, (subset, config, track, tier, inst) in enumerate(sessions(exp, select(exp, a.configs))):
        name = f"{subset}__{config}__{track}__{tier}__{inst['instance_id']}.json"
        if name in existing:
            continue
        argv = ["--run-dir", str(root / f"{subset}_{track}_{tier}_{config}_full"), "--data-dir", str(exp["data"]),
                "--subset", subset, "--track", track, "--tier", tier, "--instances", inst["instance_id"],
                "--model", a.model, "--max-tokens", str(API_MAX_TOKENS if api else MAX_TOKENS),
                "--max-steps-per-env", str(STEPS_PER_HOUSE), "--max-steps-per-session", str(exp["budget"](subset)),
                "--no-shuffle", "--max-retries", str(MAX_RETRIES), *config_flags(exp, config, inst, tier, k, a)]
        if api:   # each API's default reasoning effort (Claude Opus 5.5: medium)
            argv += ["--backend", a.backend, "--request-timeout", str(API_TIMEOUT), "--reasoning-effort", "default"]
        spec = {"argv": argv, "log": str(root / "logs" / name.replace(".json", ".log")), "attempt": 1}
        (queue / "pending" / f"{k:06d}__{name}").write_text(json.dumps(spec, indent=1))
        n_new += 1
    print(f"{n_new} sessions queued under {queue} ({len(existing)} already there)")


def _recover_crashes(queue: Path, alive: set[int]) -> set[str]:
    recovered = set()
    workers = {f"w{i:03d}" for i in alive}
    for task in (queue / "running").glob("*.json"):
        worker = task.stem.rsplit(".", 1)[-1]
        if worker in workers:
            continue
        recovered.add(worker)
        spec = json.loads(task.read_text())
        # A worker can exit after persisting the outcome but before moving the file.
        if spec.get("state") in ("done", "failed"):
            task.replace(queue / spec["state"] / task_name(task))
            continue
        spec.update(state="failed", error="Worker exited during session")
        tmp = task.with_suffix(".tmp")
        tmp.write_text(json.dumps(spec, indent=1))
        tmp.replace(task)
        task.replace(queue / "failed" / task_name(task))
    return recovered


def _requeue_failed(queue: Path) -> None:
    for task in sorted((queue / "failed").glob("*.json")):
        spec = json.loads(task.read_text())
        if spec["attempt"] < MAX_ATTEMPTS and not spec.get("error", "").startswith("FatalAgentError"):
            spec["attempt"] += 1
            for key in ("worker", "gpu", "started", "finished", "seconds", "state", "error", "reused_controller"):
                spec.pop(key, None)
            tmp = task.with_suffix(".tmp")
            tmp.write_text(json.dumps(spec, indent=1))
            tmp.replace(task)
            task.replace(queue / "pending" / task_name(task))


def cmd_run(a) -> None:
    root = Path(a.root).resolve()
    queue = root / "queue"
    ports = [int(p) for p in a.ports.split(",")] if a.ports else []
    gpus = [int(g) for g in a.render_gpus.split(",")]
    py = os.environ.get("DUNPHY_PY", sys.executable)
    procs: dict[int, subprocess.Popen] = {}
    disabled = set()
    if a.workers < 1:
        sys.exit("--workers must be positive")
    while True:
        alive = {i for i, p in procs.items() if p.poll() is None}
        recovered = _recover_crashes(queue, alive)
        _requeue_failed(queue)
        pending = list((queue / "pending").glob("*.json"))
        if not pending and not alive:
            break
        for i in set(procs) - alive:
            if procs.pop(i).returncode and f"w{i:03d}" not in recovered:
                disabled.add(i)
                print(f"Worker {i} exited outside a session. See {root}/logs/worker_{i:03d}.out", file=sys.stderr)
        if len(disabled) == a.workers:
            sys.exit("All workers exited outside sessions. Check worker logs before restarting.")
        for i in range(a.workers):
            if i not in alive and i not in disabled and pending:
                cmd = [py, "-u", str(WORKER), "--queue", str(queue), "--gpu", str(gpus[i % len(gpus)]), "--worker-id", f"w{i:03d}"]
                if ports:
                    cmd += ["--port", str(ports[i % len(ports)])]
                with open(root / "logs" / f"worker_{i:03d}.out", "a") as log:
                    procs[i] = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        n = {d: len(list((queue / d).glob("*.json"))) for d in ("pending", "running", "done", "failed")}
        print(f"[{time.strftime('%H:%M:%S')}] {n}", flush=True)
        time.sleep(30)
    print(f"queue drained: {len(list((queue / 'done').glob('*.json')))} done, {len(list((queue / 'failed').glob('*.json')))} failed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("list", "init"):
        s = sub.add_parser(name)
        s.add_argument("experiment", choices=["grid", "window", "scaling", "memento", "collect"])
        s.add_argument("--configs", default=None, help="comma-separated subset of the experiment's configs")
        s.add_argument("--data-dir", default=None,
                       help="eval package or instance folder (default: data/eval or data/test, data/train for collect)")
        if name == "init":
            s.add_argument("--root", required=True)
            s.add_argument("--model", default=os.environ.get("MEMENTO_BACKBONE", "Qwen/Qwen3.8-27B"))
            s.add_argument("--backend", default="openai",
                           choices=["openai", "bedrock_openai", "anthropic_bedrock"], help="see src/evaluation/engine/llm_client.py")
            s.add_argument("--service-replicas", type=int, default=1, help="memory-service replicas per config (memento)")
            s.add_argument("--port-offset", type=int, default=int(os.environ.get("MEMENTO_PORT_OFFSET", 0)),
                           help="memory-service port offset of a second backbone (memento_services.sh)")
    s = sub.add_parser("run")
    s.add_argument("--root", required=True)
    s.add_argument("--ports", default=None, help="vLLM ports of the policy, e.g. 8510,8511 (omit for API backends)")
    s.add_argument("--render-gpus", default="0")
    s.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    {"list": cmd_list, "init": cmd_init, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
