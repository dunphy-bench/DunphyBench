#!/usr/bin/env python3
"""MeMento inference service: soft verdict records for live agents.

Per session it keeps every step's text + frames per environment.  When the agent asks for its memory, every environment it
has LEFT and whose step count changed is re-encoded: the frozen backbone (HF, in-process) reads the environment's observation
texts, the Stage-1 compressor's attention-selected key frames and the last map frame (memento.integrate.Extractor,
two-pass probe), and the trained adapter (memento.adapter.SoftRecAdapter) turns the probe states into one soft token per
requirement (+ 'seen').  The agent splices them into its chat request as prompt_embeds parts between the text labels
(memento.memory_prompts.sr_env_parts); the frozen LM runs in vLLM (--enable-prompt-embeds).

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m memento.memento_service --port 8700 \
      --compressor results/memento_train/stage2_full/compressor.pt --adapter results/memento_train/adapter/adapter.pt \
      --keyword-api-base http://127.0.0.1:8511/v1

API (JSON), same shape as memento.baselines.service plus `sr_blocks`:
  POST /reset   {session_id, requirements, n_envs}  -> {memory_format: "memento", tokens_per_slot, ...}
  POST /step    {session_id, env_label, observation, thoughts, action, action_ok, ego_jpeg_b64, map_jpeg_b64} -> {n_steps}
  POST /memory  {session_id} -> {sr_blocks: [{env_label, n_steps, parts: [{text} | {embeds}]}], memory_header, current_env,
                                 current_log, steps_per_env, format, diag}
  POST /end, GET /health
"""
from __future__ import annotations

import argparse
import base64
import io
import threading
import time

import torch
from PIL import Image

from memento.backbone import Backbone
from memento.config import MementoConfig, MEMENTO_WORK
from memento.encoders import StepEncoder, generate_keywords
from memento.selector import load_checkpoint
from memento.baselines.service import ResetReq, SessionReq, StepReq, _ServiceStep   # pydantic models + the text-step stand-in
from memento.memory_prompts import SR_HEADER, SR_HEADER_TEXT, SR_LEGEND, VERDICT_TEXT, sr_env_label, sr_env_parts
from memento.adapter import load_adapter

GIST_HEADER = ("MEMORY — one compressed record per environment you already visited: after its label and step count, 8 learned memory "
               "tokens that encode what you observed there.")
WRITER_HEADER = ("MEMORY — one record per environment you already visited, written from your own observations against the requirements: "
                 "each requirement id with its verdict (confirmed / excluded / doubtful / unchecked) and the evidence, then what was seen.")
LEGEND_EXPLORE = (" Exploration: spend enough steps in each house to check every requirement (enter the kitchen, bedrooms and bathrooms; "
                  "look down for floors and up for ceilings; count rooms and windows on the map). After seeing every house, go back to the "
                  "best candidates and check their unchecked requirements before you submit.")


def _b64_tensor(t: torch.Tensor) -> str:
    buf = io.BytesIO()
    torch.save(t.contiguous(), buf)
    return base64.b64encode(buf.getvalue()).decode()


class SRSession:
    def __init__(self, requirements: list[dict], keywords: dict, pref: dict[str, torch.Tensor], options: dict | None = None):
        self.requirements, self.keywords, self.pref = requirements, keywords, pref
        self.options = dict(options or {})     # verdict_source adapter|lm, render soft|text, explore_legend, oracle_envs
        self.adapter_codes: dict[str, list[int]] = {}
        self.lm_codes: dict[str, list[int]] = {}
        self.records: dict[str, str] = {}      # writer baseline: generated text record per left house
        self.req_ids = [r["id"] for r in requirements]
        self.env_order: list[str] = []
        self.img: dict[str, list[torch.Tensor]] = {}
        self.img_mask: dict[str, list[torch.Tensor]] = {}
        self.txt: dict[str, list[torch.Tensor]] = {}
        self.txt_mask: dict[str, list[torch.Tensor]] = {}
        self.raw: dict[str, list[dict]] = {}
        self.soft: dict[str, torch.Tensor] = {}          # env -> (S*T, H) bf16
        self.soft_steps: dict[str, int] = {}
        self.diag: dict[str, dict] = {}
        self.current_env: str | None = None
        self.touched = time.time()


class SoftRecService:
    def __init__(self, compressor: str, adapter: str | None, keyword_api_base: str, evidence_k: int = 4, max_obs: int = 60,
                 current_log_steps: int = 10, device: str = "cuda", load_extractor: bool = True, writer_model: str | None = None,
                 writer_api_base: str | None = None, gist_adapter: str | None = None, student: str | None = None):
        self.device = torch.device(device)
        self.bb = Backbone(device=device, load_vision=True)
        comp_cfg, comp, extra = load_checkpoint(compressor)
        self.cfg = MementoConfig.from_dict(extra["memento_config"]) if extra.get("memento_config") else MementoConfig()
        self.comp_cfg, self.comp = comp_cfg, comp.to(self.device).eval()
        self.enc = StepEncoder(self.bb, self.cfg.encoder)
        self.adapter, self.T = None, 1
        if adapter:
            self.adapter, ad_extra = load_adapter(adapter)
            self.adapter = self.adapter.to(self.device).eval()
            self.T = self.adapter.T
            print(f"adapter {adapter}: step {ad_extra.get('step')} metrics {str(ad_extra.get('metrics'))[:300]}", flush=True)
        self.ex = None
        if load_extractor:
            from memento.integrate import Extractor
            self.ex = Extractor(device=device)
        self.student = None
        if student:   # reader-free MeMento: the verdicts come from memento.baselines.student's compressor, no LM pass
            from memento.baselines.student import StudentReader
            sp = torch.load(student, map_location="cpu", weights_only=False)
            self.student = StudentReader(**sp["config"])
            self.student.load_state_dict(sp["state_dict"])
            self.student = self.student.to(self.device).eval()
            self.student_use = set(sp["config"]["use"].split(","))
            v_ids = [self.bb.tokenizer(" " + VERDICT_TEXT[c], add_special_tokens=False)["input_ids"][0] for c in range(4)]
            self.student_vemb = self.bb.embed.weight[torch.tensor(v_ids, device=self.bb.embed.weight.device)].float()
            print(f"student {student}: inputs {sorted(self.student_use)} bias {self.student.verdict_bias.tolist()} "
                  f"val {sp['report'].get('val_biased', {}).get('decision_acc')}", flush=True)
        self.writer_model = writer_model           # baseline: supervised TEXT record writer served by vLLM (LoRA module name)
        if writer_model:
            from openai import OpenAI
            self.writer = OpenAI(base_url=writer_api_base or keyword_api_base, api_key="EMPTY", timeout=180)
        self.write_calls, self.write_failures = 0, 0
        self.gist_ad = None                       # baseline: task-agnostic gist tokens (8 per house, requirement-free reading)
        if gist_adapter:
            self.gist_ad, _ = load_adapter(gist_adapter)
            self.gist_ad = self.gist_ad.to(self.device).eval()
        self.evidence_k, self.max_obs, self.current_log_steps = evidence_k, max_obs, current_log_steps
        self.keyword_api_base = keyword_api_base
        self.kw_cache = MEMENTO_WORK / "keywords_service.json"
        self.sessions: dict[str, SRSession] = {}
        self.lock = threading.Lock()
        self.encode_calls, self.encode_seconds = 0, 0.0
        self.deep_legend = True

    # ── lifecycle ────────────────────────────────────────────────────────────────────────────────────
    def reset(self, session_id: str, requirements: list[dict], n_envs: int, options: dict | None = None) -> dict:
        kws = generate_keywords(requirements, self.keyword_api_base, cache_file=self.kw_cache)
        with self.lock:
            pref = self.enc.preference_tokens(requirements, kws)
            self.sessions[session_id] = SRSession(requirements, kws or {}, pref, options)
        fmt = "memento_text" if (options or {}).get("render") == "text" else "memento"
        if self.gist_ad is not None:
            fmt = "gist"
        elif self.writer_model:
            fmt = "memento_text"
        return {"memory_format": fmt, "tokens_per_slot": self.T, "hidden": self.bb.hidden, "keywords": kws or {}, "options": options or {}}

    def step(self, session_id: str, env_label: str, observation: str, thoughts: str, action: str, action_ok: bool,
             ego_b64: str | None, map_b64: str | None) -> dict:
        st = self.sessions[session_id]
        with self.lock:
            img = torch.zeros(self.enc.n_img, self.bb.hidden, dtype=torch.float16)
            imask = torch.zeros(self.enc.n_img, dtype=torch.bool)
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
                    imask[off:off + pool[0] * pool[1]] = True
            txt, mask = self.enc.step_text_tokens([_ServiceStep(observation, thoughts, action, action_ok)])
            if env_label not in st.env_order:
                st.env_order.append(env_label)
            st.img.setdefault(env_label, []).append(img)
            st.img_mask.setdefault(env_label, []).append(imask)
            st.txt.setdefault(env_label, []).append(txt[0])
            st.txt_mask.setdefault(env_label, []).append(mask[0])
            st.raw.setdefault(env_label, []).append({"observation": observation or "", "action": action or "", "ego_b64": ego_b64, "map_b64": map_b64})
            st.current_env = env_label
            st.touched = time.time()
        return {"n_steps": len(st.raw[env_label]), "n_envs": len(st.env_order)}

    # ── memory ───────────────────────────────────────────────────────────────────────────────────────
    def memory(self, session_id: str, probe_envs: list[str] | None = None) -> dict:
        st = self.sessions[session_id]
        # At a probe boundary the last recorded observation belongs to the house just left.
        encode = probe_envs if probe_envs is not None else [e for e in st.env_order if e != st.current_env]
        display = probe_envs if probe_envs is not None else st.env_order
        if self.gist_ad is not None:   # task-agnostic gist baseline: label + 8 soft tokens per left house
            for env in encode:
                n = len(st.raw.get(env, []))
                if n and st.soft_steps.get(env, 0) != n:
                    self._encode_gist(st, env)
            blocks = []
            for e in display:
                if e in st.soft:
                    parts = [{"text": sr_env_label(e, st.soft_steps[e])}] + [{"embeds": _b64_tensor(st.soft[e][k:k + 1])} for k in range(st.soft[e].shape[0])]
                    blocks.append({"env_label": e, "n_steps": st.soft_steps[e], "parts": parts})
            out = {"format": "gist", "sr_blocks": blocks, "blocks": [], "text_blocks": [], "current_env": st.current_env, "current_log": "",
                   "steps_per_env": {e: len(v) for e, v in st.raw.items()}, "memory_header": GIST_HEADER, "diag": dict(st.diag)}
            if st.current_env and st.raw.get(st.current_env):
                rows = st.raw[st.current_env][-self.current_log_steps:]
                start = len(st.raw[st.current_env]) - len(rows)
                out["current_log"] = "\n".join(f"[step {start + i + 1}] {r['observation']} → {r['action']}" for i, r in enumerate(rows))
            return out
        if self.writer_model:   # supervised text writer baseline: one generated record per left house
            for env in encode:
                n = len(st.raw.get(env, []))
                if n and st.soft_steps.get(env, 0) != n:
                    self._write(st, env)
            blocks = [{"env_label": e, "n_steps": st.soft_steps[e], "parts": [{"text": sr_env_label(e, st.soft_steps[e]) + st.records[e]}]}
                      for e in display if e in st.records]
            out = {"format": "memento_text", "sr_blocks": blocks, "blocks": [], "text_blocks": [], "current_env": st.current_env, "current_log": "",
                   "steps_per_env": {e: len(v) for e, v in st.raw.items()},
                   "memory_header": WRITER_HEADER + "\n" + SR_LEGEND + (LEGEND_EXPLORE if st.options.get("explore_legend", self.deep_legend) else ""),
                   "diag": dict(st.diag)}
            if st.current_env and st.raw.get(st.current_env):
                rows = st.raw[st.current_env][-self.current_log_steps:]
                start = len(st.raw[st.current_env]) - len(rows)
                out["current_log"] = "\n".join(f"[step {start + i + 1}] {r['observation']} → {r['action']}" for i, r in enumerate(rows))
            return out
        for env in encode:
            n = len(st.raw.get(env, []))
            if n and st.soft_steps.get(env, 0) != n:
                self._encode(st, env)
        blocks = []
        opts = st.options
        render, source = opts.get("render", "soft"), opts.get("verdict_source", "adapter")
        explore = opts.get("explore_legend", self.deep_legend)
        shown = [e for e in display if e in st.soft]
        if render == "text" or source == "lm":   # verdict words: the adapter's argmax or the frozen LM's own pass-2 verdicts
            for env in shown:
                codes = st.lm_codes[env] if source == "lm" else st.adapter_codes[env]
                if render == "text":
                    parts = [{"text": sr_env_label(env, st.soft_steps[env]) + " ".join(f"{rid} {VERDICT_TEXT[c]}" for rid, c in zip(st.req_ids, codes))}]
                else:   # exact input embeddings of the verdict words, in the soft-record layout
                    E = self.adapter.verdict_emb
                    texts = sr_env_parts(env, st.soft_steps[env], st.req_ids, seen=False)
                    parts = []
                    for j, text in enumerate(texts):
                        if text:
                            parts.append({"text": text})
                        if j < len(texts) - 1:
                            parts.append({"embeds": _b64_tensor(E[codes[j]].unsqueeze(0).to(torch.bfloat16).cpu())})
                blocks.append({"env_label": env, "n_steps": st.soft_steps[env], "parts": parts})
            shown = []   # handled
        for env in shown:
            soft = st.soft[env]
            texts = sr_env_parts(env, st.soft_steps[env], st.req_ids, seen=self.adapter.use_seen)
            parts = []
            for j, text in enumerate(texts):
                if text:
                    parts.append({"text": text})
                if j < len(texts) - 1:
                    parts.append({"embeds": _b64_tensor(soft[j * self.T:(j + 1) * self.T])})
            blocks.append({"env_label": env, "n_steps": st.soft_steps[env], "parts": parts})
        out: dict = {"format": "memento_text" if render == "text" else "memento", "sr_blocks": blocks, "blocks": [], "text_blocks": [],
                     "current_env": st.current_env, "current_log": "", "steps_per_env": {e: len(v) for e, v in st.raw.items()},
                     "memory_header": (SR_HEADER_TEXT if render == "text" else SR_HEADER) + "\n" + SR_LEGEND + (LEGEND_EXPLORE if explore else ""),
                     "diag": dict(st.diag)}
        if st.current_env and st.raw.get(st.current_env):
            rows = st.raw[st.current_env][-self.current_log_steps:]
            start = len(st.raw[st.current_env]) - len(rows)
            out["current_log"] = "\n".join(f"[step {start + i + 1}] {r['observation']} → {r['action']}" for i, r in enumerate(rows))
        return out

    @torch.no_grad()
    def _key_steps(self, st: SRSession, env: str) -> list[int]:
        n = len(st.raw[env])
        e_pos = st.env_order.index(env)
        lo = max(0, n - self.comp_cfg.max_steps_per_env)
        img = torch.stack(st.img[env][lo:n]); imask = torch.stack(st.img_mask[env][lo:n])
        txt = torch.stack(st.txt[env][lo:n]); tmask = torch.stack(st.txt_mask[env][lo:n])
        tokens = torch.cat([img, txt], 1).unsqueeze(0).to(self.device)
        mask = torch.cat([imask, tmask], 1).unsqueeze(0).to(self.device)
        pref = st.pref["kw"].unsqueeze(0).to(self.device)
        out = self.comp(tokens, mask, torch.arange(lo, n, device=self.device).unsqueeze(0), torch.full((1, n - lo), e_pos, device=self.device),
                        pref, torch.ones(pref.shape[:2], dtype=torch.bool, device=self.device), need_head=False)
        attn = out["attn"][0].float().cpu()
        top = [lo + int(i) for i in attn.topk(min(self.evidence_k, attn.numel())).indices]
        if n - 1 not in top:
            top.append(n - 1)
        return sorted(set(i for i in top if 0 <= i < n))

    @torch.no_grad()
    def _encode_gist(self, st: SRSession, env: str) -> None:
        from memento.integrate import uniform_steps
        t0 = time.time()
        with self.lock:
            rows = st.raw[env]
            n = len(rows)
            ks = uniform_steps(n, self.evidence_k)
            lo = max(0, n - self.max_obs)
            lines = [f"[step {i + 1}] {r['observation'].strip() or '(no observation)'} (action: {r['action']})" for i, r in enumerate(rows) if i >= lo]
            frames = [(i, Image.open(io.BytesIO(base64.b64decode(rows[i]["ego_b64"]))).convert("RGB")) for i in ks if rows[i].get("ego_b64")]
            map_img = Image.open(io.BytesIO(base64.b64decode(rows[-1]["map_b64"]))).convert("RGB") if rows[-1].get("map_b64") else None
            res = self.ex.run_gist(env, lines, frames, map_img)
            cues = res["cues"].unsqueeze(0).to(self.device)
            slot_ids = torch.arange(cues.shape[1], device=self.device).unsqueeze(0)
            st.soft[env] = self.gist_ad(cues, None, slot_ids)[0].to(torch.bfloat16).cpu()
            st.soft_steps[env] = n
            st.diag[env] = {"n_steps": n, "frames": ks, "n_tokens": res["n_tokens"], "seconds": round(time.time() - t0, 2)}

    def _write(self, st: SRSession, env: str) -> None:
        from memento.integrate import encoder_messages
        t0 = time.time()
        with self.lock:
            rows = st.raw[env]
            n = len(rows)
            ks = self._key_steps(st, env)
        lo = max(0, n - self.max_obs)
        lines = [f"[step {i + 1}] {r['observation'].strip() or '(no observation)'} (action: {r['action']})" for i, r in enumerate(rows) if i >= lo]
        frames = [(i, rows[i]["ego_b64"]) for i in ks if rows[i].get("ego_b64")]
        map_b64 = rows[-1].get("map_b64")
        msgs, _ = encoder_messages(st.requirements, env, lines, [(i, None) for i, _ in frames], None)
        # HF-style message -> OpenAI chat parts (same chat template on the vLLM side); images as base64 JPEG
        imgs = iter([b for _, b in frames])
        user = []
        for part in msgs[1]["content"]:
            if part["type"] == "image":
                user.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + next(imgs)}})
            else:
                user.append({"type": "text", "text": part["text"]})
        if map_b64:   # encoder_messages placed no map (map_img None): insert it before the closing instruction, as in training
            user.insert(len(user) - 1, {"type": "text", "text": f"Map at step {n}:"})
            user.insert(len(user) - 1, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + map_b64}})
        text = ""
        for attempt in range(3):
            try:
                self.write_calls += 1
                resp = self.writer.chat.completions.create(model=self.writer_model, temperature=0.0, max_tokens=240,
                                                           messages=[{"role": "system", "content": msgs[0]["content"][0]["text"]},
                                                                     {"role": "user", "content": user}])
                text = " ".join((resp.choices[0].message.content or "").split())
                if text:
                    break
            except Exception as exc:
                print(f"writer call failed: {exc}", flush=True)
                time.sleep(2)
        if not text:
            self.write_failures += 1
            text = "no record available"
        with self.lock:
            st.records[env], st.soft_steps[env] = text[:900], n
            st.diag[env] = {"n_steps": n, "key_steps": ks, "seconds": round(time.time() - t0, 2)}

    @torch.no_grad()
    def _encode_student(self, st: SRSession, env: str) -> None:
        """Reader-free verdict tokens: the student compressor over the visit's observation lines (input embeddings), the key
        frames' and the last map's vision tokens (memento.baselines.student_data layout), no language-model pass."""
        from memento.baselines.student_data import pool2
        from memento.baselines.student_data import MAX_LINE, MAX_OBS
        t0 = time.time()
        with self.lock:
            rows = st.raw[env]
            n = len(rows)
            ks = self._key_steps(st, env)
            lo = max(0, n - MAX_OBS)
            tok = self.bb.tokenizer
            ids, steps = [], []
            for i, r in enumerate(rows):
                if i < lo:
                    continue
                t = tok(f"[step {i + 1}] {r['observation'].strip() or '(no observation)'} (action: {r['action']})" + "\n",
                        add_special_tokens=False)["input_ids"][:MAX_LINE]
                ids += t; steps += [i + 1] * len(t)
            frames = [(j, i, Image.open(io.BytesIO(base64.b64decode(rows[i]["ego_b64"]))).convert("RGB")) for j, i in enumerate(ks) if rows[i].get("ego_b64")]
            map_img = Image.open(io.BytesIO(base64.b64decode(rows[-1]["map_b64"]))).convert("RGB") if rows[-1].get("map_b64") else None
            grids = self.bb.image_grids([im for _, _, im in frames] + ([map_img] if map_img is not None else []))
            H, dev = self.bb.hidden, self.device
            xs, tags = [], {k: [] for k in ("kind", "step", "slot", "row", "col")}
            def add(x, kind, step, slot, row, col):
                xs.append(x.to(torch.bfloat16)); m = x.shape[0]
                for k, v in (("kind", kind), ("step", step), ("slot", slot), ("row", row), ("col", col)):
                    tags[k].append(v if torch.is_tensor(v) else torch.full((m,), v, dtype=torch.long))
            if "text" in self.student_use and ids:
                t = torch.tensor(ids[-2048:], device=self.bb.embed.weight.device)
                add(self.bb.embed(t).to(dev), 0, torch.tensor(steps[-2048:]), 0, 0, 0)
            if "ego" in self.student_use:
                for (j, i, _), g in zip(frames, grids):
                    pg = pool2(g.float()); pr, pc = pg.shape[:2]
                    add(pg.reshape(pr * pc, H), 1, i + 1, j, torch.arange(pr).repeat_interleave(pc), torch.arange(pc).repeat(pr))
            if "map" in self.student_use:
                if map_img is not None:
                    g = grids[-1].float(); rr, cc = g.shape[:2]
                    add(g.reshape(rr * cc, H), 2, min(n, 63), 7, torch.arange(rr).repeat_interleave(cc), torch.arange(cc).repeat(rr))
                else:
                    add(torch.zeros(225, H, device=dev), 2, min(n, 63), 7, torch.arange(15).repeat_interleave(15), torch.arange(15).repeat(15))
            x = torch.cat(xs).unsqueeze(0).to(dev)
            tg = {k: torch.cat(v).long().unsqueeze(0).to(dev) for k, v in tags.items()}
            pad = torch.zeros(x.shape[:2], dtype=torch.bool, device=dev)
            req = torch.stack([self.bb.embed(torch.tensor(tok(r["text"], add_special_tokens=False)["input_ids"], device=self.bb.embed.weight.device)).float().mean(0)
                               for r in st.requirements]).unsqueeze(0).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = self.student(x, pad, tg["kind"], tg["step"], tg["slot"], tg["row"], tg["col"], req, None)[0].float()
            lg = lg + self.student.verdict_bias
            pr_ = torch.softmax(lg, -1)
            soft = (pr_ @ self.student_vemb.to(dev)).to(torch.bfloat16).cpu()                 # (R, H): one token per requirement
            st.soft[env], st.soft_steps[env] = soft, n
            st.adapter_codes[env] = [int(c) for c in lg.argmax(-1)]
            st.diag[env] = {"n_steps": n, "key_steps": ks, "verdict": st.adapter_codes[env], "p": [[round(float(v), 3) for v in row] for row in pr_],
                            "seconds": round(time.time() - t0, 2), "reader": "student"}
            self.encode_calls += 1; self.encode_seconds += time.time() - t0

    def _encode_oracle(self, st: SRSession, env: str) -> None:
        """Ceiling of the 7-token interface: the true verdict of every requirement in a left house, as if fully checked
        (map-level facts confirmed / excluded, perceptual ones confirmed / doubtful), as the exact verdict-word embeddings."""
        from memento.data import requirement_predicate
        from memento.oracle import MAP_LEVEL
        truth = st.options["oracle_envs"].get(env, {})
        sat = set(truth.get("satisfied", []))
        codes = []
        for r in st.requirements:
            if r["id"] in sat:
                codes.append(1)
            else:
                codes.append(2 if requirement_predicate(r).get("type") in MAP_LEVEL else 3)
        if not hasattr(self, "oracle_vemb"):
            v_ids = [self.bb.tokenizer(" " + VERDICT_TEXT[c], add_special_tokens=False)["input_ids"][0] for c in range(4)]
            self.oracle_vemb = self.bb.embed.weight[torch.tensor(v_ids, device=self.bb.embed.weight.device)].float()
        st.soft[env] = self.oracle_vemb[torch.tensor(codes, device=self.oracle_vemb.device)].to(torch.bfloat16).cpu()
        st.soft_steps[env] = len(st.raw[env])
        st.adapter_codes[env] = codes
        st.diag[env] = {"n_steps": st.soft_steps[env], "verdict": codes, "reader": "oracle_truth"}

    @torch.no_grad()
    def _encode(self, st: SRSession, env: str) -> None:
        if "oracle_envs" in st.options:
            return self._encode_oracle(st, env)
        if self.student is not None:
            return self._encode_student(st, env)
        t0 = time.time()
        with self.lock:
            rows = st.raw[env]
            n = len(rows)
            ks = self._key_steps(st, env)
            lo = max(0, n - self.max_obs)
            lines = [f"[step {i + 1}] {r['observation'].strip() or '(no observation)'} (action: {r['action']})" for i, r in enumerate(rows) if i >= lo]
            frames = [(i, Image.open(io.BytesIO(base64.b64decode(rows[i]["ego_b64"]))).convert("RGB")) for i in ks if rows[i].get("ego_b64")]
            map_img = Image.open(io.BytesIO(base64.b64decode(rows[-1]["map_b64"]))).convert("RGB") if rows[-1].get("map_b64") else None
            res = self.ex.run(st.requirements, env, lines, frames, map_img, st.req_ids)
            cues = res["cues"].unsqueeze(0).to(self.device)                                   # (1, S, L, H)
            S = cues.shape[1]
            vlog = torch.zeros(1, S, 4, device=self.device)
            vlog[0, : S - 1] = res["vlogits2"].to(self.device)
            slot_ids = torch.tensor([list(range(S - 1)) + [11]], device=self.device)
            soft = self.adapter(cues, vlog, slot_ids)[0]                                     # (S_used*T, H)
            soft = soft.to(torch.bfloat16).cpu()
            st.soft[env], st.soft_steps[env] = soft, n
            st.diag[env] = {"n_steps": n, "key_steps": ks, "drafts": res["drafts"], "pass2": [int(c) for c in res["vlogits2"].argmax(-1)],
                            "n_tokens": res["n_tokens"], "seconds": round(time.time() - t0, 2)}
            st.lm_codes[env] = [int(c) for c in res["vlogits2"].argmax(-1)]
            if self.adapter.last_logits is not None:   # mixture mode: the verdict distribution each token encodes
                pr = torch.softmax(self.adapter.last_logits[0].float(), -1).cpu()
                st.adapter_codes[env] = [int(c) for c in pr.argmax(-1)]
                st.diag[env]["verdict"] = st.adapter_codes[env]
                st.diag[env]["p"] = [[round(float(x), 3) for x in row] for row in pr]
            self.encode_calls += 1; self.encode_seconds += time.time() - t0

    def end(self, session_id: str) -> None:
        with self.lock:
            self.sessions.pop(session_id, None)

    def sweep(self, max_age_s: float = 6 * 3600) -> None:
        now = time.time()
        with self.lock:
            for sid in [s for s, st in self.sessions.items() if now - st.touched > max_age_s]:
                self.sessions.pop(sid, None)


def main() -> None:
    import uvicorn
    from fastapi import FastAPI, HTTPException

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8700)
    p.add_argument("--compressor", required=True, help="Stage-1/2 compressor checkpoint (key-frame selection)")
    p.add_argument("--adapter", default=None, help="trained SoftRecAdapter checkpoint (not needed for the writer baseline)")
    p.add_argument("--no-extractor", action="store_true", help="do not load the HF backbone (writer baseline: records come from vLLM)")
    p.add_argument("--writer-model", default=None, help="vLLM model name of the supervised text record writer (LoRA module)")
    p.add_argument("--writer-api-base", default=None)
    p.add_argument("--student", default=None, help="reader-free MeMento: student compressor checkpoint (memento.baselines.student); implies --no-extractor")
    p.add_argument("--gist-adapter", default=None, help="task-agnostic gist baseline: 8 soft tokens per house from a requirement-free reading")
    p.add_argument("--keyword-api-base", default="http://127.0.0.1:8510/v1")
    p.add_argument("--evidence-k", type=int, default=4)
    p.add_argument("--max-obs", type=int, default=60)
    p.add_argument("--current-log-steps", type=int, default=10)
    p.add_argument("--no-explore-legend", action="store_true")
    a = p.parse_args()
    svc = SoftRecService(a.compressor, a.adapter, a.keyword_api_base, a.evidence_k, a.max_obs, a.current_log_steps,
                         load_extractor=not (a.no_extractor or a.student), writer_model=a.writer_model, writer_api_base=a.writer_api_base,
                         gist_adapter=a.gist_adapter, student=a.student)
    svc.deep_legend = not a.no_explore_legend
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "format": "memento", "writer_model": svc.writer_model, "write_calls": svc.write_calls, "write_failures": svc.write_failures,
                "sessions": len(svc.sessions), "tokens_per_slot": svc.T, "adapter": a.adapter, "compressor": a.compressor,
                "encode_calls": svc.encode_calls, "encode_seconds_mean": round(svc.encode_seconds / max(svc.encode_calls, 1), 3)}

    @app.post("/reset")
    def reset(r: ResetReq):
        svc.sweep()
        return svc.reset(r.session_id, r.requirements, r.n_envs, r.options)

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
