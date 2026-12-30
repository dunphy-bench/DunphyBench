#!/usr/bin/env python3
"""Persistent evaluation worker: one AI2-THOR controller reused across many sessions.

Claims session tasks from a queue directory and runs each exactly as
`run_eval.py <argv> --instances <id>` would (same argument parsing, agent construction and
EvalSession), except that the controller survives between sessions (EvalSession
controller=/keep_controller=). The controller's first house of each session is then loaded with
reset(), like an env switch. Loading ProcTHOR once per worker and starting the player once per
worker instead of once per session is the point: player start-up queues on a driver lock shared
with every other rendering process on the machine.

Queue layout (the launcher creates it):
  pending/<rank>__<name>.json   {"argv": [...run_eval args...], "log": "<per-session log path>"}
  running/ done/ failed/        a task moves along by atomic rename; done/failed get timing added
  workers/<worker>.json         heartbeat: current task, sessions finished, pid, render GPU
  workers/<worker>.stop         if present, the worker exits after its current session

  python scripts/run_eval_worker.py --queue DIR --gpu 6 --port 8316 --worker-id g6w00 [--render-gpu 7]
  python scripts/run_eval_worker.py --queue DIR --gpu 0 --worker-id api00   (API models: the task argv names the backend)
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation import run_eval  # noqa: E402
from evaluation.engine.loader import load_instances, set_data_dir  # noqa: E402
from evaluation.engine.session import EvalConfig, EvalSession  # noqa: E402
from evaluation.engine.errors import FatalAgentError  # noqa: E402


def _now() -> str:
    return datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")


def _claim(queue: Path, worker: str) -> Path | None:
    for task in sorted((queue / "pending").glob("*.json")):
        dest = queue / "running" / f"{task.stem}.{worker}.json"
        try:
            task.rename(dest)
            return dest
        except FileNotFoundError:  # another worker claimed it first
            continue
    return None


def _run_one(argv: list[str], controller):
    """One session, built like run_eval.main() builds it. Returns the controller to reuse."""
    saved = sys.argv
    sys.argv = ["run_eval.py", *argv]
    try:
        args = run_eval.parse_args()
    finally:
        sys.argv = saved
    run_eval._set_gpu_env(args.gpu, args.agent)
    run_dir = run_eval._make_run_dir(args)
    if args.data_dir:
        set_data_dir(args.data_dir)
    cfg = EvalConfig(
        subset=args.subset, track=args.track, tier=args.tier, run_dir=run_dir,
        max_steps_per_env=args.max_steps_per_env, max_steps_per_session=args.max_steps_per_session,
        gpu_id=args.gpu,
        ai2thor_gpu_device=args.ai2thor_gpu if args.ai2thor_gpu is not None else args.gpu,
        shuffle_envs=not args.no_shuffle, save_images=not args.no_save_images,
        log_sim=not getattr(args, "no_log_sim", False),
    )
    agent = run_eval.build_agent(args)
    ids = set(args.instances.split(","))
    instances = [i for i in load_instances(args.subset, args.track) if i["instance_id"] in ids]
    if len(instances) != 1:
        raise ValueError(f"expected exactly one instance for {args.instances!r}, got {len(instances)}")
    print(f"Run dir : {run_dir}\nAgent   : {args.agent} / {args.model}\n"
          f"Subset  : {args.subset} {args.track} tier={args.tier} instance={args.instances}")
    session = EvalSession(instances[0], agent, cfg, run_dir.name,
                          controller=controller, keep_controller=True)
    session.run()
    return session.controller


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--queue", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--port", type=int, default=None,
                   help="local vLLM server port; omit for API backends, whose tasks carry --backend and its options")
    p.add_argument("--worker-id", required=True)
    p.add_argument("--render-gpu", type=int, help="GPU for the AI2-THOR player (default: --gpu)")
    a = p.parse_args()
    queue, worker = Path(a.queue), a.worker_id
    beat = queue / "workers" / f"{worker}.json"
    render_gpu = a.gpu if a.render_gpu is None else a.render_gpu
    gpu_args = ["--gpu", str(a.gpu), "--ai2thor-gpu", str(render_gpu)]
    if a.port is not None:
        gpu_args += ["--api-base", f"http://127.0.0.1:{a.port}/v1", "--api-key", "EMPTY"]
    controller, n_done = None, 0

    while not (queue / "workers" / f"{worker}.stop").exists():
        task = _claim(queue, worker)
        if task is None:
            break
        spec = json.loads(task.read_text())
        spec.update(worker=worker, gpu=a.gpu, started=_now(), reused_controller=controller is not None)
        beat.write_text(json.dumps({"task": task.stem, "since": spec["started"], "done": n_done, "pid": os.getpid(),
                                    "render_gpu": render_gpu}))
        t0 = time.time()
        with open(spec["log"], "a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                controller = _run_one(spec["argv"] + gpu_args, controller)
                state = "done"
            except Exception as exc:
                traceback.print_exc()
                state = "failed"
                spec["error"] = f"{type(exc).__name__}: {exc}"[:500]  # the launcher never re-queues a FatalAgentError
                # do not hand a possibly broken player to the next session (the server, not the player,
                # rejected a FatalAgentError's request, so that player is kept)
                if controller is not None and not isinstance(exc, FatalAgentError):
                    with contextlib.suppress(Exception):
                        controller.stop()
                    controller = None
        spec.update(finished=_now(), seconds=round(time.time() - t0, 1), state=state)
        tmp = task.with_suffix(".tmp")
        tmp.write_text(json.dumps(spec, indent=1))
        tmp.replace(task)
        task.replace(queue / state / (task.stem.rsplit(".", 1)[0] + ".json"))
        n_done += state == "done"

    if controller is not None:
        with contextlib.suppress(Exception):
            controller.stop()
    beat.write_text(json.dumps({"task": None, "since": _now(), "done": n_done, "exited": True, "pid": os.getpid()}))


if __name__ == "__main__":
    main()
