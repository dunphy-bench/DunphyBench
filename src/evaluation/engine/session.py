"""
EvalSession: orchestrates one full benchmark instance evaluation.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ai2thor.controller import Controller

from evaluation.engine.actions import (
    Action, NavigateAction, SwitchEnvAction, SubmitAction, ToolCallAction,
    parse_action,
)
from evaluation.engine.loader import get_house, build_env_pool
from evaluation.engine.errors import FatalAgentError


def _thor_children() -> dict[int, str]:
    """AI2-THOR player processes started by this process: pid -> state letter (Z = exited, unreaped)."""
    me, out = os.getpid(), {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = open(f"/proc/{d}/stat").read()
        except OSError:
            continue
        r = stat.rfind(")")
        fields = stat[r + 2:].split()
        if stat[stat.find("(") + 1:r].startswith("thor-") and int(fields[1]) == me:
            out[int(d)] = fields[0]
    return out


def _kill_players(pids) -> None:
    """Kill and reap player processes (a start that timed out inside Controller() leaves its player
    running with no controller to stop it)."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass


def _substitute_image_names(prompt: Optional[list], turn_num: int) -> Optional[list]:
    """Replace <image_omitted> placeholders with actual image filenames.

    Two cases:
      - Current-turn ego/map: identified by preceding text ending in
        "Ego view:" or "Map:".  → turn_NNNN_ego.jpg / turn_NNNN_map.jpg
      - Multimodal thumbnail in history: identified by following text
        containing "[Turn N |".  → turn_NNNN_ego.jpg
    """
    if prompt is None:
        return None
    result = []
    for msg in prompt:
        content = msg.get("content")
        if not isinstance(content, list):
            result.append(msg)
            continue
        new_content = []
        for i, block in enumerate(content):
            if not (block.get("type") == "image_url"
                    and block.get("image_url", {}).get("url") == "<image_omitted>"):
                new_content.append(block)
                continue
            # Find preceding text block
            prev_text = next(
                (content[j].get("text", "") for j in range(i - 1, -1, -1)
                 if content[j].get("type") == "text"),
                ""
            )
            if "Ego view:" in prev_text:
                name = f"turn_{turn_num:04d}_ego.jpg"
            elif "Map:" in prev_text:
                name = f"turn_{turn_num:04d}_map.jpg"
            else:
                # Multimodal thumbnail — get turn from next text block
                # Format: "[Turn N | Env X | step S]"
                next_text = next(
                    (content[j].get("text", "") for j in range(i + 1, len(content))
                     if content[j].get("type") == "text"),
                    ""
                )
                m = re.search(r'\[Turn (\d+) \|', next_text)
                name = f"turn_{int(m.group(1)):04d}_ego.jpg" if m else "<image_omitted>"
            new_content.append({"type": "image_url", "image_url": {"url": name}})
        result.append({**msg, "content": new_content})
    return result


@dataclass
class EvalConfig:
    subset: str
    track: str
    run_dir: Path                   # all run output lives here (set by run_eval.py)
    tier: str = "medium"
    max_steps_per_env: int = 20
    max_steps_per_session: int = 200
    view_mode: str = "RGB"
    gpu_id: int = 0                 # CUDA device index (used for CUDA_VISIBLE_DEVICES)
    ai2thor_gpu_device: int = 0     # EGL device index passed to AI2-THOR CloudRendering
    shuffle_envs: bool = True
    save_images: bool = True
    log_sim: bool = True            # per-turn simulator ground truth in interaction.json ("sim"); never shown to agents


class EvalSession:
    """
    Runs one benchmark instance end-to-end.

    Call .run() to execute the session.
    Returns a SessionResult dict.
    """

    def __init__(self, instance: dict, agent, cfg: EvalConfig, run_id: str,
                 controller: Optional[Controller] = None, keep_controller: bool = False):
        self.instance = instance
        self.agent    = agent
        self.cfg      = cfg
        self.run_id   = run_id
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.session_id = f"{cfg.subset}_{instance['instance_id']}_{ts}"

        # Build anonymised env pool
        self.env_pool      = build_env_pool(instance, cfg.tier, cfg.shuffle_envs)
        self._anon_labels  = [f"Env {chr(65 + i)}" for i in range(len(self.env_pool))]
        self._label_to_idx = {lbl: i for i, lbl in enumerate(self._anon_labels)}

        # AI2-THOR controller (lazy). To reuse one controller across sessions, pass a running
        # controller (the first house is then loaded with reset(), exactly like an env switch)
        # and/or keep_controller=True; the controller is then left running at the end (read it
        # back via .controller). Otherwise the session stops the controller it created.
        self._controller: Optional[Controller] = controller
        self._stop_controller_at_end = controller is None and not keep_controller
        self._current_house: Optional[dict]    = None
        self._crouching = False

        # Session counters
        self.env_idx       = 0
        self._steps_by_env = [0] * len(self.env_pool)
        self.total_steps   = 0
        self.visited_env_ids: set[str] = set()

        # Outcome
        self.turns: list[dict]             = []
        self._sim: list[Optional[dict]]    = []   # ground truth per turn, merged into interaction.json at save time
        self.started_at: Optional[str]     = None
        self.ended_at:   Optional[str]     = None
        self.termination_reason: Optional[str] = None
        self.chosen_env_id:    Optional[str]   = None
        self.chosen_env_label: Optional[str]   = None

    @property
    def steps_in_env(self) -> int:
        return self._steps_by_env[self.env_idx]

    def _available_env(self, direction: int, wrap: bool = False) -> int | None:
        n = len(self.env_pool)
        for offset in range(1, n):
            idx = self.env_idx + direction * offset
            if not wrap and not 0 <= idx < n:
                break
            if self._steps_by_env[idx % n] < self.cfg.max_steps_per_env:
                return idx % n
        return None

    def _switch_to(self, idx: int) -> None:
        old_idx = self.env_idx
        self.env_idx = idx
        self._load_env(self.env_pool[idx])
        self.agent.on_env_switch(old_idx, idx)

    # ── AI2-THOR helpers ───────────────────────────────────────────────────

    @property
    def controller(self) -> Optional[Controller]:
        """The live controller (a replacement if the session had to restart it), or None."""
        return self._controller

    _CONTROLLER_MAX_RETRIES: int = 3
    _CONTROLLER_RESTART_WAIT: float = 5.0  # seconds between restart attempts

    def _init_controller(self, house: dict) -> Controller:
        from ai2thor.controller import Controller
        from ai2thor.platform import CloudRendering
        print(f"  Starting AI2-THOR (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}) …")
        ctrl = Controller(
            scene=house,
            platform=CloudRendering,
            width=640, height=480,
            fieldOfView=90,
            makeAgentsVisible=False,
            renderDepthImage=True,
            renderInstanceSegmentation=True,
            gpu_device=self.cfg.ai2thor_gpu_device,
        )
        print("  Controller ready.")
        return ctrl

    def _load_env(self, env: dict) -> None:
        house = get_house(env["split"], env["house_index"])
        self._current_house = house
        self._crouching = False

        last_exc: Optional[Exception] = None
        for attempt in range(1, self._CONTROLLER_MAX_RETRIES + 1):
            players_before = set(_thor_children())
            try:
                if self._controller is None:
                    self._controller = self._init_controller(house)
                else:
                    self._controller.reset(scene=house)
                break  # success
            except (TimeoutError, RuntimeError) as exc:
                last_exc = exc
                print(f"  [AI2-THOR error (attempt {attempt}/{self._CONTROLLER_MAX_RETRIES}): "
                      f"{type(exc).__name__}]")
                self._stop_controller()  # kill the stuck Unity process
                _kill_players(set(_thor_children()) - players_before)  # and one whose start timed out
                if attempt < self._CONTROLLER_MAX_RETRIES:
                    print(f"  [Restarting AI2-THOR in {self._CONTROLLER_RESTART_WAIT:.0f}s …]")
                    time.sleep(self._CONTROLLER_RESTART_WAIT)
                # _controller is now None; next iteration calls _init_controller
        else:
            raise RuntimeError(
                f"AI2-THOR failed to load env after {self._CONTROLLER_MAX_RETRIES} attempts"
            ) from last_exc

        self.visited_env_ids.add(env["env_id"])
        label = self._anon_labels[self.env_idx]
        print(f"  Loaded {label} ({env['env_id']})")

    # ── Observation construction ────────────────────────────────────────────

    def _build_obs(self, forced_switch: bool = False, forced_submit: bool = False) -> dict:
        from evaluation.engine.renderer import render_ego, render_minimap
        ego_img = render_ego(self._controller, self.cfg.view_mode)
        map_img = render_minimap(self._controller, self._current_house)
        return {
            "ego_image":              ego_img,
            "map_image":              map_img,
            "requirements":           self.instance["requirements"],
            "track":                  self.cfg.track,
            "env_index":              self.env_idx,
            "env_label":              self._anon_labels[self.env_idx],
            "n_envs":                 len(self.env_pool),
            "steps_in_env":           self.steps_in_env,
            "max_steps_per_env":      self.cfg.max_steps_per_env,
            "total_steps":            self.total_steps,
            "max_steps_per_session":  self.cfg.max_steps_per_session,
            "forced_switch":          forced_switch,
            "forced_submit":          forced_submit,
            "step_history":           self.turns,  # agent may use for memory
        }

    # ── Simulator ground truth (training labels; never part of the agent's observation) ────────────

    _SIM_MIN_PX = 0.001   # keep segmentation ids covering >= 0.1% of the frame (~300 px at 640x480)
    _SIM_MAX_OBJS = 60

    @staticmethod
    def _asset_name(asset_id: str) -> str:
        """Same normalisation as task_generation/taskgen/features.py, so names match the
        feature vectors / predicates (e.g. 'Fridge_10' -> 'fridge', 'TV_Stand_3' -> 'tv stand')."""
        name = re.sub(r"_\d+$", "", asset_id or "")
        name = re.sub(r"^RoboTHOR_", "", name, flags=re.IGNORECASE)
        return name.replace("_", " ").strip().lower()

    def _sim_snapshot(self, env: dict) -> Optional[dict]:
        """What the current frame actually contains: agent pose, current room, and every object / structure whose
        instance mask covers >= _SIM_MIN_PX of the frame (plus AI2-THOR's own 'visible' flag and distance)."""
        try:
            import numpy as np
            from evaluation.engine.utils import get_current_room
            ev = self._controller.last_event
            meta = ev.metadata
            agent = meta["agent"]
            pos, rot = agent["position"], agent["rotation"]
            room = get_current_room(self._current_house, pos) if self._current_house else None
            objs = {o["objectId"]: o for o in meta.get("objects", [])}
            px: dict[str, float] = {}
            seg = ev.instance_segmentation_frame
            if seg is not None:
                keys = (seg[..., 0].astype(np.int32) << 16) | (seg[..., 1].astype(np.int32) << 8) | seg[..., 2].astype(np.int32)
                uniq, counts = np.unique(keys, return_counts=True)
                total = float(keys.size)
                for k, c in zip(uniq.tolist(), counts.tolist()):
                    oid = ev.color_to_object_id.get(((k >> 16) & 255, (k >> 8) & 255, k & 255))
                    if oid is not None and c / total >= self._SIM_MIN_PX:
                        px[oid] = round(c / total, 4)
            for oid, o in objs.items():  # within AI2-THOR's visibility distance but too small / occluded for the mask cut
                if o.get("visible") and oid not in px:
                    px[oid] = 0.0
            items = []
            for oid, frac in sorted(px.items(), key=lambda kv: -kv[1])[: self._SIM_MAX_OBJS]:
                o = objs.get(oid)
                items.append({
                    "id": oid,
                    "type": o.get("objectType") if o else None,
                    "name": self._asset_name(o.get("assetId", "")) if o and o.get("assetId") else None,
                    "px": frac,
                    "dist": round(float(o["distance"]), 2) if o and o.get("distance") is not None else None,
                    "vis": bool(o.get("visible")) if o else None,
                })
            return {
                "house": {"split": env.get("split"), "house_index": env.get("house_index")},
                "agent": {"x": round(pos["x"], 3), "y": round(pos["y"], 3), "z": round(pos["z"], 3),
                          "rot_y": round(rot["y"], 1), "horizon": round(float(agent.get("cameraHorizon", 0.0)), 1),
                          "standing": bool(agent.get("isStanding", True))},
                "room": ({"id": room.get("id"), "type": room.get("roomType")} if room else None),
                "objects": items,
            }
        except Exception as exc:  # ground truth must never break a session
            return {"error": f"{type(exc).__name__}: {exc}"[:200]}

    # ── Action execution ────────────────────────────────────────────────────

    def _execute(self, action: Action) -> tuple[bool, str, dict]:
        """Execute action in simulator. Returns (ok, message, extra_dict)."""
        extra: dict = {}

        if isinstance(action, NavigateAction):
            cmd = action.command

            if cmd == "Crouch":
                cmd = "Stand" if self._crouching else "Crouch"
            try:
                ev = self._controller.step(action=cmd)
            except (TimeoutError, RuntimeError) as exc:
                print(f"  [AI2-THOR step error: {type(exc).__name__} — restarting controller]")
                self._stop_controller()
                time.sleep(self._CONTROLLER_RESTART_WAIT)
                self._load_env(self.env_pool[self.env_idx])
                return False, f"✗ controller restarted after {type(exc).__name__}", extra
            ok  = ev.metadata["lastActionSuccess"]
            if action.command == "Crouch" and ok:
                self._crouching = not self._crouching
            return ok, f"{'✓' if ok else '✗'} {action.command}", extra

        if isinstance(action, ToolCallAction):
            result = self.agent.on_tool_call(action)
            extra["tool_response"] = result
            return True, f"✓ tool_call: {action.tool}", extra

        if isinstance(action, SwitchEnvAction):
            target = action.target
            n      = len(self.env_pool)
            if target in ("next", "prev"):
                new_idx = self._available_env(1 if target == "next" else -1)
            else:
                new_idx = int(target)
            if new_idx is None or not 0 <= new_idx < n:
                return False, "No available environment in that direction or at that index", extra
            if new_idx == self.env_idx:
                return False, "Already in that environment", extra
            if self._steps_by_env[new_idx] >= self.cfg.max_steps_per_env:
                return False, "Environment step budget exhausted", extra
            self._switch_to(new_idx)
            extra["new_env_label"] = self._anon_labels[new_idx]
            return True, f"✓ Switched to {self._anon_labels[new_idx]}", extra

        if isinstance(action, SubmitAction):
            label = action.chosen_env_label.strip()
            # Match case-insensitively
            matched = None
            for env_entry, anon in zip(self.env_pool, self._anon_labels):
                if anon.lower() == label.lower():
                    matched = env_entry
                    break
            if matched is None:
                return False, f"✗ Unknown env label: {label!r}", extra
            self.chosen_env_id    = matched["env_id"]
            self.chosen_env_label = anon
            extra["chosen_env_id"] = self.chosen_env_id
            return True, f"✓ Submitted {label}", extra

        return False, "✗ Unhandled action type", extra

    # ── Main loop ───────────────────────────────────────────────────────────

    def _stop_controller(self) -> None:
        """Shut down the AI2-THOR Unity process cleanly."""
        if self._controller is not None:
            try:
                self._controller.stop()
            except Exception:
                pass
            self._controller = None

    @staticmethod
    def _extract_field(field: str, src: str) -> str | None:
        """Extract a string field value from a JSON object embedded in text."""
        m = re.search(rf'"{re.escape(field)}"\s*:\s*"((?:[^"\\]|\\.)*)"', src or "")
        return m.group(1) if m else None

    def run(self) -> dict:
        self.started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        print(f"\n{'='*60}")
        print(f"Session: {self.session_id}")
        print(f"  {len(self.env_pool)} envs | budget: {self.cfg.max_steps_per_env}/env, "
              f"{self.cfg.max_steps_per_session} total")

        self.agent.reset(self.instance)
        self._load_env(self.env_pool[0])

        forced_switch = False
        forced_submit = False

        try:
            while True:
                # ── Check global budget ─────────────────────────────────────────
                if self.total_steps >= self.cfg.max_steps_per_session:
                    print(f"  [Session budget exhausted at step {self.total_steps} — force-submitting]")
                    self.chosen_env_id    = self.env_pool[self.env_idx]["env_id"]
                    self.chosen_env_label = self._anon_labels[self.env_idx]
                    self.termination_reason = "step_budget"
                    break

                # ── Build observation & call agent ──────────────────────────────
                obs = self._build_obs(forced_switch=forced_switch, forced_submit=forced_submit)
                sim = self._sim_snapshot(self.env_pool[self.env_idx]) if self.cfg.log_sim else None
                forced_switch = False
                forced_submit = False

                t0 = time.time()
                try:
                    raw_text, thoughts, _ = self.agent.act(obs)
                    action, parse_error = parse_action(raw_text)
                except FatalAgentError:  # e.g. the server rejected the prompt: end the session, visibly
                    raise
                except Exception as exc:
                    raw_text    = str(exc)
                    thoughts    = None
                    action      = None
                    parse_error = str(exc)
                latency_ms = int((time.time() - t0) * 1000)

                observation_logged = self._extract_field("observation", raw_text)

                self.total_steps  += 1
                self._steps_by_env[self.env_idx] += 1
                # the turn belongs to the house it was observed in: a switch_env action changes env_idx below
                turn_env_idx, turn_step_in_env = self.env_idx, self.steps_in_env

                # ── Execute ─────────────────────────────────────────────────────
                if action is None:
                    exec_ok, exec_msg, exec_extra = False, f"parse_error: {parse_error}", {}
                    atype        = "parse_error"
                    adetail      = ""
                    action_params: dict = {}
                    print(f"  [{self.total_steps}] PARSE ERROR — {(parse_error or '')[:80]}")
                else:
                    exec_ok, exec_msg, exec_extra = self._execute(action)
                    atype = type(action).__name__
                    if isinstance(action, NavigateAction):
                        adetail      = action.command
                        action_params = {"command": action.command}
                    elif isinstance(action, SwitchEnvAction):
                        adetail      = str(action.target)
                        action_params = {"target": action.target}
                    elif isinstance(action, SubmitAction):
                        adetail      = action.chosen_env_label
                        action_params = {"chosen_env": action.chosen_env_label}
                    elif isinstance(action, ToolCallAction):
                        adetail      = action.tool
                        action_params = action.parameters
                    else:
                        adetail      = ""
                        action_params = {}
                    print(f"  [{self.total_steps}] {atype}({adetail}) → {exec_msg}  [{latency_ms}ms]")

                # ── Log turn ────────────────────────────────────────────────────
                tool_response = exec_extra.pop("tool_response", None)
                turn: dict = {
                    "turn":          self.total_steps,
                    "step_in_env":   turn_step_in_env,
                    "env_label":     self._anon_labels[turn_env_idx],
                    "env_id":        self.env_pool[turn_env_idx]["env_id"],
                    "is_golden":     self.env_pool[turn_env_idx]["is_golden"],
                    "forced_switch": obs["forced_switch"],
                    "forced_submit": obs["forced_submit"],
                    "prompt":        _substitute_image_names(
                                         getattr(self.agent, "last_prompt", None),
                                         self.total_steps,
                                     ),
                    "parsed": {
                        "observation":       observation_logged,
                        "thoughts":          thoughts,
                        "action_type":       atype,
                        "action_detail":     adetail,
                        "action_parameters": action_params,
                        "parse_error":       parse_error,
                    },
                    "tool_response": tool_response,
                    "execution": {
                        "success": exec_ok,
                        "message": exec_msg,
                        **exec_extra,
                    },
                    "response": {
                        "raw_text":      raw_text,
                        "latency_ms":    latency_ms,
                        **self.agent.last_usage,
                    },
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }

                # Save images if requested
                if self.cfg.save_images:
                    img_dir = self._session_dir() / "images"
                    img_dir.mkdir(parents=True, exist_ok=True)
                    obs["ego_image"].save(img_dir / f"turn_{self.total_steps:04d}_ego.jpg")
                    obs["map_image"].save(img_dir / f"turn_{self.total_steps:04d}_map.jpg")

                self.turns.append(turn)
                self._sim.append(sim)

                # ── Check submit ────────────────────────────────────────────────
                if isinstance(action, SubmitAction) and exec_ok:
                    self.termination_reason = "submit"
                    break

                # ── Check per-env budget ────────────────────────────────────────
                if self.steps_in_env >= self.cfg.max_steps_per_env:
                    next_idx = self._available_env(1, wrap=True)
                    if next_idx is None:
                        # Pool exhausted — force-submit current env
                        print("  [All envs exhausted — force-submitting current env]")
                        self.chosen_env_id    = self.env_pool[self.env_idx]["env_id"]
                        self.chosen_env_label = self._anon_labels[self.env_idx]
                        self.termination_reason = "all_envs_exhausted"
                        break
                    self._switch_to(next_idx)
                    forced_switch = True
                    print(f"  [Env budget reached — auto-advancing to {self._anon_labels[self.env_idx]}]")

        finally:
            if self._stop_controller_at_end:
                self._stop_controller()

        self.ended_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        result = self._make_result()
        self.agent.on_session_end(result)
        self._save(result)
        return result

    # ── Result construction ─────────────────────────────────────────────────

    def _make_result(self) -> dict:
        golden_id  = self.instance["golden_env_id"]
        is_correct = self.chosen_env_id == golden_id
        n_total    = self.instance["total_requirements"]

        chosen_env = next(
            (e for e in self.env_pool if e["env_id"] == self.chosen_env_id), None
        )
        chosen_sat = chosen_env["satisfaction_count"] if chosen_env else 0

        # Token totals
        total_in  = sum(t["response"].get("input_tokens",  0) for t in self.turns)
        total_out = sum(t["response"].get("output_tokens", 0) for t in self.turns)
        mean_lat  = (
            sum(t["response"]["latency_ms"] for t in self.turns) / len(self.turns)
            if self.turns else 0
        )
        elapsed = round(
            (datetime.datetime.fromisoformat(self.ended_at) -
             datetime.datetime.fromisoformat(self.started_at)).total_seconds(), 2
        )

        def _count(atype: str) -> int:
            return sum(1 for t in self.turns if t["parsed"]["action_type"] == atype)

        tool_calls = [
            t for t in self.turns
            if t["parsed"]["action_type"] == "ToolCallAction"
        ]
        tool_call_breakdown = {}
        for t in tool_calls:
            tool = t["parsed"]["action_parameters"].get("tool", "unknown")
            tool_call_breakdown[tool] = tool_call_breakdown.get(tool, 0) + 1

        return {
            "session_id":          self.session_id,
            "run_id":              self.run_id,
            "instance_id":         self.instance["instance_id"],
            "subset":              self.cfg.subset,
            "track":               self.cfg.track,
            "tier":                self.cfg.tier,
            "agent_class":         type(self.agent).__name__,
            "model":               getattr(getattr(self.agent, "cfg", None), "model", "unknown"),
            "chosen_env_label":    self.chosen_env_label,
            "chosen_env_id":       self.chosen_env_id,
            "golden_env_id":       golden_id,
            "is_correct":          is_correct,
            "chosen_sat_count":    chosen_sat,
            "chosen_sat_ratio":    round(chosen_sat / n_total, 4) if n_total else None,
            "total_steps":         self.total_steps,
            "total_envs_visited":  len(self.visited_env_ids),
            "n_navigate":          _count("NavigateAction"),
            "n_switch_env":        _count("SwitchEnvAction"),
            "n_tool_calls":        len(tool_calls),
            "n_tool_calls_by_tool": tool_call_breakdown,
            "n_parse_errors":      _count("parse_error"),
            "total_input_tokens":  total_in,
            "total_output_tokens": total_out,
            "mean_latency_ms":     round(mean_lat, 1),
            "elapsed_seconds":     elapsed,
            "termination_reason":  self.termination_reason,
            "log_path":            str(self._session_dir() / "interaction.json"),
            "steps":               self.turns,
        }

    # ── Persistence ─────────────────────────────────────────────────────────

    def _session_dir(self) -> Path:
        """Per-session folder: run_dir/{instance_id}/"""
        return self.cfg.run_dir / self.instance["instance_id"]

    def _save(self, result: dict) -> None:
        session_dir = self._session_dir()
        session_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.run_dir.mkdir(parents=True, exist_ok=True)

        # Full interaction log
        agent_cfg  = self.agent.cfg if hasattr(self.agent, "cfg") else None
        agent_tools = [
            t for t, on in [
                ("sketchpad", getattr(agent_cfg, "use_sketchpad", False)),
                ("retriever", getattr(agent_cfg, "use_retriever", False)),
            ] if on
        ]
        interaction_log = {
            "session_id":  self.session_id,
            "instance_id": self.instance["instance_id"],
            "subset":      self.cfg.subset,
            "track":       self.cfg.track,
            "tier":        self.cfg.tier,
            "agent_class": type(self.agent).__name__,
            "agent_tools": agent_tools,
            "agent_cfg":   (
                {k: ("<redacted>" if k == "api_key" and v not in (None, "", "EMPTY") else str(v))
                 for k, v in vars(agent_cfg).items()}
                if agent_cfg is not None else {}
            ),
            "env_pool": [
                {
                    "env_label": self._anon_labels[i],
                    "env_id":    e["env_id"],
                    "is_golden": e["is_golden"],
                    "tier":      e.get("distractor_tier"),
                }
                for i, e in enumerate(self.env_pool)
            ],
            "started_at": self.started_at,
            "ended_at":   self.ended_at,
            "turn_attribution": "observed",   # each turn carries the house it was observed in (older logs: the house after its action)
            "turns":      [dict(t, sim=sm) for t, sm in zip(self.turns, self._sim)] if self.cfg.log_sim else self.turns,
        }
        log_path = session_dir / "interaction.json"
        with open(log_path, "w") as fh:
            json.dump(interaction_log, fh, indent=2, default=str)

        # Append slim result to per-run JSONL inside run_dir
        slim = {k: v for k, v in result.items() if k != "steps"}
        results_path = self.cfg.run_dir / "results.jsonl"
        with open(results_path, "a") as fh:
            fh.write(json.dumps(slim, default=str) + "\n")

        verdict = "✔ CORRECT" if result["is_correct"] else "✘ WRONG"
        print(f"  {verdict} | sat={result['chosen_sat_count']}/{self.instance['total_requirements']} "
              f"| steps={self.total_steps} | reason={self.termination_reason}")
        print(f"  Log → {log_path}")
