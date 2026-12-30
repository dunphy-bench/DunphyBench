#!/usr/bin/env python3
"""Memory service for the compressor-based baselines of the MeMento evaluation (MeMento itself: memento.memento_service).

One process per GPU (set CUDA_VISIBLE_DEVICES; LD_LIBRARY_PATH unset).  Holds the frozen backbone pieces
(embedding table + vision tower, ~4 GB), the trained compressor and per-session state; the frozen LM itself
runs in vLLM (--enable-prompt-embeds) and the agent sends the memory returned here in its chat request.

Memory formats (--memory-format) and writers (--writer):
  soft                     paper-style soft tokens: one block of 128 learned tokens per visited environment (prompt_embeds)
  structured --writer records   text verdict records ("v3"): the compressor's preference-conditioned cross-attention
                           selects the most informative steps (text + ego frames) of a left environment and the frozen
                           backbone (via vLLM) writes one verdict per requirement (confirmed / ruled out / doubtful / unchecked)
  structured --writer summary   per-house free-text summary of all observation texts (no frames, no schema, no selection)
  structured --writer none      control: no memory of houses already left
In the structured formats the current environment is shown as its last --current-log-steps raw steps.

  python -m memento.baselines.service --checkpoint results/memento_train/stage2_full/compressor.pt --port 8620 \
      --memory-format structured --writer records --keyword-api-base http://127.0.0.1:8510/v1

API (JSON):
  POST /reset   {session_id, requirements:[{id,text,...}], n_envs}              -> {keywords, tokens_per_env, hidden}
  POST /step    {session_id, env_label, observation, thoughts, action, action_ok, ego_jpeg_b64, map_jpeg_b64} -> {n_steps}
  POST /memory  {session_id}  -> {blocks:[{env_label, n_tokens, data}], text_blocks:[{env_label, text, n_steps}],
                                  current_env, current_log, steps_per_env, diag}
  POST /end     {session_id}
  GET  /health
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import threading
import time

import torch
from PIL import Image

from memento.backbone import Backbone
from memento.config import BACKBONE, MementoConfig, MEMENTO_WORK
from memento.encoders import StepEncoder, generate_keywords
from memento.selector import MementoCompressor, load_checkpoint

from pydantic import BaseModel  # noqa: E402


class ResetReq(BaseModel):
    session_id: str
    requirements: list[dict]
    n_envs: int
    options: dict | None = None


class StepReq(BaseModel):
    session_id: str
    env_label: str
    observation: str = ""
    thoughts: str = ""
    action: str = ""
    action_ok: bool = True
    ego_jpeg_b64: str | None = None
    map_jpeg_b64: str | None = None


class SessionReq(BaseModel):
    session_id: str
    probe_envs: list[str] | None = None


RECORD_SYSTEM = (
    "You summarise what an embodied agent observed in ONE candidate house for a home buyer, as one verdict per requirement. "
    "Be strictly factual: only state what the listed observations and frames support. Four verdicts:\n"
    "- confirmed: the evidence clearly shows the requirement is met. For a material / finish / colour requirement, 'confirmed' when the "
    "observed surface is compatible with the named material (e.g. a white wood floor for WhiteWood1, a blue floor for RobinEgg, grey tiles "
    "for a tile material).\n"
    "- ruled_out: ONLY when the requirement is definitively impossible from reliable facts: room counts, room types, areas and adjacency "
    "read from the map, or a count that is already exceeded (e.g. 'at most 2 bedrooms' with 3 bedrooms on the map). Never rule out a "
    "material, finish, colour or object from how it looked in a frame.\n"
    "- doubtful: the agent looked at the relevant room, surface or object and the evidence speaks against the requirement without being "
    "conclusive: a material / finish / colour that looked different (lighting and rendering distort colours and exact asset names cannot "
    "be verified visually), an object that was not found in a room the agent explored, a count still below the target after exploring.\n"
    "- unchecked: the relevant room, surface or object has not been visited or looked at yet (e.g. kitchen not yet visited, flooring not "
    "observed). Never mark unvisited or unobserved things as doubtful.\n"
    "Prefer 'doubtful' over 'ruled_out' whenever a careful human could disagree with the agent's perception.")
RECORD_TAIL = ('Return ONLY a JSON object of this form:\n'
               '{"confirmed": [{"id": "r01", "evidence": "<= 10 words"}], "ruled_out": [{"id": "r02", "evidence": "<= 10 words"}], '
               '"doubtful": [{"id": "r03", "evidence": "<= 10 words"}], "unchecked": ["r04"], "seen": "<= 12 words: rooms and notable objects seen"}')
LEGEND = ("Legend: 'ruled out' = disproved by the map or an exceeded count (reliable). 'doubtful' = looked different or not seen yet; "
          "perception of materials, colours and small objects is often wrong, so a doubtful requirement does NOT disqualify a house. "
          "'unchecked' = not looked at yet. Choose the house with the most confirmed requirements and no ruled-out ones; among equals, "
          "the fewest doubtful.")
SUMMARY_SYSTEM = ("You summarise what an embodied agent observed in ONE candidate house for a home buyer. Write plain prose of at most 80 "
                  "words listing the observations that matter for the buyer's requirements: rooms seen with their counts and areas from the "
                  "map, objects seen and where, floor / ceiling / wall materials and colours, which rooms connect. Report only what the "
                  "observations state; do not judge whether requirements are met.")
SUMMARY_HEAD = """Buyer requirements:
{block}

Environment {label}, visited for {n} steps. The agent's observations in visit order:"""
SUMMARY_HEADER = "MEMORY — one summary per environment you already visited, written from your own observations:"
RECORD_HEAD = """Buyer requirements:
{block}

Environment {label}, visited for {n} steps. The most informative observations (selected automatically) with their ego-view frames:"""


def _json_obj(text: str) -> dict | None:
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


class SessionState:
    def __init__(self, requirements: list[dict], n_envs: int, keywords: dict, pref: dict[str, torch.Tensor]):
        self.requirements, self.n_envs, self.keywords, self.pref = requirements, n_envs, keywords, pref
        self.env_order: list[str] = []
        self.img: dict[str, list[torch.Tensor]] = {}     # env label -> [ (n_img, H) fp16 cpu ]
        self.txt: dict[str, list[torch.Tensor]] = {}
        self.txt_mask: dict[str, list[torch.Tensor]] = {}
        self.raw: dict[str, list[dict]] = {}             # env label -> [{observation, action, ego_b64}]
        self.dirty: set[str] = set()
        self.blocks: dict[str, torch.Tensor] = {}        # env label -> (M, H) bf16 cpu
        self.records: dict[str, str] = {}                # env label -> text record
        self.verdicts: dict[str, dict] = {}              # env label -> {'confirmed': [...], 'ruled_out': [...]}
        self.record_steps: dict[str, int] = {}           # env label -> number of steps the record covers
        self.diag: dict[str, dict] = {}
        self.img_mask: dict[str, list[torch.Tensor]] = {}  # env label -> [(n_img,) bool]: which image cells were sent
        self.current_env: str | None = None
        self.touched = time.time()


class MementoService:
    def __init__(self, checkpoint: str | None, keyword_api_base: str, memory_format: str, writer: str = "records",
                 evidence_k: int = 4, current_log_steps: int = 10, device: str = "cuda"):
        self.device = torch.device(device)
        self.bb = Backbone(device=device, load_vision=True)
        self.cfg = MementoConfig()
        self.variant = "full"
        if checkpoint:
            comp_cfg, comp, extra = load_checkpoint(checkpoint)
            mc = extra.get("memento_config")
            if mc:
                self.cfg = MementoConfig.from_dict(mc)
            self.variant = extra.get("variant") or "full"   # P: raw requirement text as preference; T: text-only steps
            self.comp_cfg, self.comp = comp_cfg, comp.to(self.device).eval()
            print(f"compressor from {checkpoint}: variant {extra.get('variant')} metrics {extra.get('metrics', {})}", flush=True)
        else:
            self.comp_cfg = self.cfg.compressor
            self.comp_cfg.d_in = self.bb.hidden
            self.comp = MementoCompressor(self.comp_cfg).to(self.device).eval()
            print("WARNING: untrained compressor (no checkpoint)", flush=True)
        self.memory_format, self.writer = memory_format, writer
        self.evidence_k, self.current_log_steps = evidence_k, current_log_steps
        self.enc = StepEncoder(self.bb, self.cfg.encoder)
        self.keyword_api_base = keyword_api_base
        self.sessions: dict[str, SessionState] = {}
        self.lock = threading.Lock()
        self.kw_cache = MEMENTO_WORK / "keywords_service.json"
        self.M = self.comp_cfg.tokens_per_env
        from openai import OpenAI
        self.client = OpenAI(base_url=keyword_api_base, api_key="EMPTY", timeout=120)
        self.record_calls, self.record_failures = 0, 0

    # ── session lifecycle ────────────────────────────────────────────────────────────────────────────
    def reset(self, session_id: str, requirements: list[dict], n_envs: int) -> dict:
        kws = None if self.variant == "P" else generate_keywords(requirements, self.keyword_api_base, cache_file=self.kw_cache)
        with self.lock:
            pref = self.enc.preference_tokens(requirements, kws)
            self.sessions[session_id] = SessionState(requirements, n_envs, kws or {}, pref)
        return {"keywords": kws or {}, "tokens_per_env": self.M, "hidden": self.bb.hidden, "memory_format": self.memory_format}

    def step(self, session_id: str, env_label: str, observation: str, thoughts: str, action: str, action_ok: bool,
             ego_b64: str | None, map_b64: str | None) -> dict:
        st = self.sessions[session_id]
        with self.lock:
            img = torch.zeros(self.enc.n_img, self.bb.hidden, dtype=torch.float16)
            if self.variant != "T":
                n_ego = self.cfg.encoder.ego_pool[0] * self.cfg.encoder.ego_pool[1]
                images, slots = [], []
                if ego_b64:
                    images.append(Image.open(io.BytesIO(base64.b64decode(ego_b64)))); slots.append(("ego", 0))
                if map_b64:
                    images.append(Image.open(io.BytesIO(base64.b64decode(map_b64)))); slots.append(("map", n_ego))
                if images:
                    grids = self.bb.image_grids(images)
                    for (kind, off), g in zip(slots, grids):
                        pool = self.cfg.encoder.ego_pool if kind == "ego" else self.cfg.encoder.map_pool
                        img[off:off + pool[0] * pool[1]] = self.bb.pool_grid(g, pool).to(torch.float16).cpu()
            imask = torch.zeros(self.enc.n_img, dtype=torch.bool)
            if self.variant != "T":
                n_ego_cells = self.cfg.encoder.ego_pool[0] * self.cfg.encoder.ego_pool[1]
                imask[:n_ego_cells] = bool(ego_b64)
                imask[n_ego_cells:] = bool(map_b64)
            txt, mask = self.enc.step_text_tokens([_ServiceStep(observation, thoughts, action, action_ok)])
            if env_label not in st.env_order:
                st.env_order.append(env_label)
            st.img.setdefault(env_label, []).append(img)
            st.txt.setdefault(env_label, []).append(txt[0])
            st.txt_mask.setdefault(env_label, []).append(mask[0])
            st.img_mask.setdefault(env_label, []).append(imask)
            st.raw.setdefault(env_label, []).append({"observation": observation or "", "action": action or "",
                                                     "ego_b64": ego_b64 if self.memory_format != "soft" else None})
            st.dirty.add(env_label)
            st.current_env = env_label
            st.touched = time.time()
        return {"n_steps": len(st.img[env_label]), "n_envs": len(st.env_order)}

    # ── memory ───────────────────────────────────────────────────────────────────────────────────────
    def memory(self, session_id: str, probe_envs: list[str] | None = None) -> dict:
        st = self.sessions[session_id]
        # At a probe boundary the last recorded observation belongs to the house just left.
        encode = probe_envs if probe_envs is not None else [e for e in st.env_order if e != st.current_env]
        display = probe_envs if probe_envs is not None else st.env_order
        out: dict = {"blocks": [], "text_blocks": [], "current_env": st.current_env, "current_log": "",
                     "steps_per_env": {e: len(v) for e, v in st.img.items()}, "format": self.memory_format}
        if self.memory_format == "soft":
            out["blocks"] = self._soft_blocks(st)
        else:
            if self.writer == "none":   # control: same client, guidance and current-house log, but no memory of houses already left
                out["memory_header"] = "MEMORY — none:"
                out["text_blocks"] = [{"env_label": "NONE", "n_steps": 0, "text": "this agent keeps no notes about the environments it has already "
                                       "left; only your recent steps in the current environment are shown below."}]
            else:
                # one record for every environment except the current one (its record is written once the agent leaves it)
                for env in encode:
                    n = len(st.raw.get(env, []))
                    if n and st.record_steps.get(env, 0) != n:
                        text, verdict = (self._write_summary if self.writer == "summary" else self._write_record)(st, env)
                        with self.lock:
                            st.records[env], st.record_steps[env], st.verdicts[env] = text, n, verdict
                out["text_blocks"] = [{"env_label": e, "text": st.records[e], "n_steps": st.record_steps[e]} for e in display if e in st.records]
                if self.writer == "summary":
                    out["memory_header"] = SUMMARY_HEADER
                elif out["text_blocks"]:
                    out["text_blocks"].insert(0, {"env_label": "LEGEND", "text": LEGEND, "n_steps": 0})
            if st.current_env and st.raw.get(st.current_env):
                rows = st.raw[st.current_env][-self.current_log_steps:]
                start = len(st.raw[st.current_env]) - len(rows)
                out["current_log"] = "\n".join(f"[step {start + i + 1}] {r['observation']} → {r['action']}" for i, r in enumerate(rows))
        out["diag"] = {e: d for e, d in st.diag.items()}
        return out

    @torch.no_grad()
    def _soft_blocks(self, st: SessionState) -> list[dict]:
        with self.lock:
            if self.comp_cfg.group_by_env:
                for env in list(st.dirty):
                    st.blocks[env], st.diag[env] = self._compress(st, [env])
                st.dirty.clear()
            elif st.dirty:   # one block over everything (the U ablation's compressor), recomputed when anything changed
                block, diag = self._compress(st, list(st.env_order))
                st.blocks = {"ALL": block}; st.diag = {"ALL": diag}; st.dirty.clear()
            order = ["ALL"] if not self.comp_cfg.group_by_env else st.env_order
            blocks = []
            for env in order:
                if env not in st.blocks:
                    continue
                buf = io.BytesIO(); torch.save(st.blocks[env].contiguous(), buf)
                blocks.append({"env_label": env if env != "ALL" else "All environments", "n_tokens": int(st.blocks[env].shape[0]),
                               "data": base64.b64encode(buf.getvalue()).decode()})
        return blocks

    @torch.no_grad()
    def _evidence_steps(self, st: SessionState, env: str) -> list[int]:
        """Indices (within the env) of the steps the preference-conditioned attention ranks highest, plus the last step."""
        with self.lock:
            _, diag = self._compress(st, [env])
            st.diag[env] = diag
        n = len(st.raw[env])
        lo = max(0, n - self.comp_cfg.max_steps_per_env)
        top = [lo + i for i in diag["top_attn_steps"][: self.evidence_k]]
        if n - 1 not in top:
            top.append(n - 1)
        return sorted(set(i for i in top if 0 <= i < n))

    def _write_summary(self, st: SessionState, env: str) -> tuple[str, dict]:
        """Text-summariser baseline: a free-text summary of ALL observation texts of the environment (no frames, no verdict schema,
        no learned evidence selection); same cadence and placement as the verdict records."""
        rows = st.raw[env]
        n = len(rows)
        block = "\n".join(f"  [{r['id']}] {r['text']}" for r in st.requirements)
        lines = [f"[step {i + 1}] {r['observation']} (action: {r['action']})" for i, r in enumerate(rows[-60:], start=max(0, n - 60))]
        content = [{"type": "text", "text": SUMMARY_HEAD.format(block=block, label=env, n=n) + "\n" + "\n".join(lines)}]
        text = ""
        for attempt in range(2):
            try:
                self.record_calls += 1
                resp = self.client.chat.completions.create(model=BACKBONE, temperature=0, max_tokens=200,
                                                           messages=[{"role": "system", "content": SUMMARY_SYSTEM}, {"role": "user", "content": content}])
                text = " ".join((resp.choices[0].message.content or "").split())
                if text:
                    break
            except Exception:
                text = ""
                time.sleep(2)
        if not text:
            self.record_failures += 1
            text = "no summary available; last observations: " + "; ".join(r["observation"] for r in rows[-3:] if r["observation"])
        return f"{env} ({n} step{'s' if n != 1 else ''}): {text[:700]}", {"confirmed": [], "ruled_out": [], "doubtful": []}

    def _write_record(self, st: SessionState, env: str) -> tuple[str, dict]:
        """One compact verdict record for an environment, written by the frozen backbone from the selected evidence.
        Returns (record text, {'confirmed': [ids], 'ruled_out': [ids]})."""
        rows = st.raw[env]
        n = len(rows)
        idx = self._evidence_steps(st, env)
        req_ids = [r["id"] for r in st.requirements]
        block = "\n".join(f"  [{r['id']}] {r['text']}" for r in st.requirements)
        content = [{"type": "text", "text": RECORD_HEAD.format(block=block, label=env, n=n)}]
        for i in idx:
            r = rows[i]
            content.append({"type": "text", "text": f"[step {i + 1}] {r['observation']} (action: {r['action']})"})
            if r.get("ego_b64"):
                content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + r["ego_b64"]}})
        content.append({"type": "text", "text": RECORD_TAIL})
        text, obj = "", None
        for attempt in range(2):
            try:
                self.record_calls += 1
                resp = self.client.chat.completions.create(model=BACKBONE, temperature=0, max_tokens=400,
                                                           messages=[{"role": "system", "content": RECORD_SYSTEM},
                                                                     {"role": "user", "content": content}])
                text = resp.choices[0].message.content or ""
                obj = _json_obj(text)
                if obj:
                    break
            except Exception as exc:
                text = f"error: {exc}"
                time.sleep(2)
        if not obj:
            self.record_failures += 1
            obs = "; ".join(rows[i]["observation"] for i in idx[-3:] if rows[i]["observation"])
            return f"{env} ({n} steps): no verdicts extracted; observations: {obs[:240]}", {"confirmed": [], "ruled_out": []}

        def items(key: str) -> list[tuple[str, str]]:
            out = []
            for it in obj.get(key) or []:
                if isinstance(it, dict) and it.get("id") in req_ids:
                    out.append((it["id"], str(it.get("evidence") or "")[:60]))
                elif isinstance(it, str) and it in req_ids:
                    out.append((it, ""))
            return out

        conf, ruled, doubt = items("confirmed"), items("ruled_out"), items("doubtful")
        seen_ids = set()
        conf = [x for x in conf if not (x[0] in seen_ids or seen_ids.add(x[0]))]
        ruled = [x for x in ruled if not (x[0] in seen_ids or seen_ids.add(x[0]))]
        doubt = [x for x in doubt if not (x[0] in seen_ids or seen_ids.add(x[0]))]
        unchecked = [i for i in req_ids if i not in seen_ids]
        parts = []
        parts.append("confirmed " + ", ".join(f"{i} ({e})" if e else i for i, e in conf) if conf else "confirmed none")
        parts.append("ruled out " + ", ".join(f"{i} ({e})" if e else i for i, e in ruled) if ruled else "ruled out none")
        parts.append("doubtful " + ", ".join(f"{i} ({e})" if e else i for i, e in doubt) if doubt else "doubtful none")
        parts.append("unchecked " + " ".join(unchecked) if unchecked else "unchecked none")
        seen = str(obj.get("seen") or "")[:120]
        if seen:
            parts.append(f"seen: {seen}")
        return (f"{env} ({n} step{'s' if n != 1 else ''}): " + "; ".join(parts),
                {"confirmed": [i for i, _ in conf], "ruled_out": [i for i, _ in ruled], "doubtful": [i for i, _ in doubt]})

    def _compress(self, st: SessionState, envs: list[str]) -> tuple[torch.Tensor, dict]:
        steps_img, steps_txt, steps_mask, step_idx, env_idx, steps_imask = [], [], [], [], [], []
        for env in envs:
            e_pos = st.env_order.index(env)
            n = len(st.img[env])
            lo = max(0, n - self.comp_cfg.max_steps_per_env) if self.comp_cfg.group_by_env else 0
            for k in range(lo, n):
                steps_img.append(st.img[env][k]); steps_txt.append(st.txt[env][k]); steps_mask.append(st.txt_mask[env][k])
                steps_imask.append(st.img_mask[env][k])
                step_idx.append(k if self.comp_cfg.group_by_env else len(step_idx)); env_idx.append(e_pos)
        img = torch.stack(steps_img); txt = torch.stack(steps_txt); tmask = torch.stack(steps_mask)
        img_mask = torch.stack(steps_imask)   # ego / map cells count only if that image was sent (all False for variant T)
        tokens = torch.cat([img, txt], 1).unsqueeze(0).to(self.device)
        mask = torch.cat([img_mask, tmask], 1).unsqueeze(0).to(self.device)
        pref = (st.pref["raw"] if self.variant == "P" else st.pref["kw"]).unsqueeze(0).to(self.device)
        out = self.comp(tokens, mask, torch.tensor([step_idx], device=self.device), torch.tensor([env_idx], device=self.device),
                        pref, torch.ones(pref.shape[:2], dtype=torch.bool, device=self.device), need_head=True)
        attn = out["attn"][0].float().cpu()
        logits = out["logits"][0].float().cpu()
        top = attn.topk(min(max(5, self.evidence_k), attn.numel()))
        diag = {"n_steps": int(attn.numel()), "top_attn_steps": [int(i) for i in top.indices], "top_attn_mass": [round(float(v), 3) for v in top.values],
                "attn_rank": [int(i) for i in attn.argsort(descending=True)],
                "pred_classes": torch.bincount(logits.argmax(-1), minlength=4).tolist()}
        return out["memory"][0].to(torch.bfloat16).cpu(), diag

    def end(self, session_id: str) -> None:
        with self.lock:
            self.sessions.pop(session_id, None)

    def sweep(self, max_age_s: float = 6 * 3600) -> None:
        now = time.time()
        with self.lock:
            for sid in [s for s, st in self.sessions.items() if now - st.touched > max_age_s]:
                self.sessions.pop(sid, None)


class _ServiceStep:
    """Minimal stand-in for data.Step used by StepEncoder.step_text_tokens."""

    def __init__(self, observation: str, thoughts: str, action: str, ok: bool):
        self.observation, self.thoughts, self.action_text, self.exec_ok = observation or "", thoughts or "", action or "", ok


def main() -> None:
    import uvicorn
    from fastapi import FastAPI, HTTPException

    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--port", type=int, default=8601)
    p.add_argument("--keyword-api-base", default="http://127.0.0.1:8510/v1")
    p.add_argument("--memory-format", default="soft", choices=["soft", "structured"])
    p.add_argument("--writer", choices=["records", "summary", "none"], default="records",
                   help="structured format: records = verdict records from attention-selected evidence; summary = free-text per-house "
                        "summary of all observation texts; none = no memory of left houses (control)")
    p.add_argument("--evidence-k", type=int, default=4)
    p.add_argument("--current-log-steps", type=int, default=10)
    a = p.parse_args()
    svc = MementoService(a.checkpoint, a.keyword_api_base, a.memory_format, a.writer, a.evidence_k, a.current_log_steps)
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "sessions": len(svc.sessions), "variant": svc.variant, "format": svc.memory_format, "writer": svc.writer,
                "tokens_per_env": svc.M, "checkpoint": a.checkpoint, "record_calls": svc.record_calls, "record_failures": svc.record_failures}

    @app.post("/reset")
    def reset(r: ResetReq):
        svc.sweep()
        return svc.reset(r.session_id, r.requirements, r.n_envs)

    @app.post("/step")
    def step(r: StepReq):
        if r.session_id not in svc.sessions:
            raise HTTPException(404, "unknown session; call /reset first")
        return svc.step(r.session_id, r.env_label, r.observation, r.thoughts, r.action, r.action_ok, r.ego_jpeg_b64, r.map_jpeg_b64)

    @app.post("/memory")
    def memory(r: SessionReq):
        if r.session_id not in svc.sessions:
            raise HTTPException(404, "unknown session; call /reset first")
        return svc.memory(r.session_id, probe_envs=r.probe_envs)

    @app.post("/end")
    def end(r: SessionReq):
        svc.end(r.session_id)
        return {"ok": True}

    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning", workers=1)


if __name__ == "__main__":
    main()
