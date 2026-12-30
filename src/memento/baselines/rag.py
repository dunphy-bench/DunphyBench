#!/usr/bin/env python3
"""Baseline memory service: automatic multimodal retrieval (RAG) over the session's past observations.

Every turn, for every requirement, the past steps of the houses the agent has already LEFT are ranked by cosine similarity between
the requirement text and the step's observation note (all-MiniLM-L6-v2, the embedding model of the sweep's retriever tool); the top
k steps are shown with their house and step (at most one step per house per requirement, so the evidence spans houses), and the
frame of every requirement's best match is attached as one tiled image.  The agent never has to call a tool.  The current house is
shown as its last raw steps, like every other memory of the MeMento client.  Runs in the `dunphy` env (CPU):

  PYTHONPATH=src python -m memento.baselines.rag --port 8720

Same HTTP API as memento.baselines.service / memento.memento_service (/reset, /step, /memory, /end, /health); returns text_blocks.
"""
from __future__ import annotations

import argparse
import base64
import io
import threading
import time

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel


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


HEADER = ("MEMORY — retrieved automatically from your own earlier observations in the houses you already left: for every requirement, "
          "the most relevant past observations (house and step), and one image with the frame of each requirement's best match.")
TILE = (256, 192)


def tile(frames: list[tuple[str, str]], cols: int = 2) -> str | None:
    """[(label, jpeg b64)] -> one JPEG (b64) with labelled tiles."""
    if not frames:
        return None
    cols = min(cols, len(frames))
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (TILE[0] * cols, TILE[1] * rows), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for j, (lab, b64) in enumerate(frames):
        im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB").resize(TILE, Image.BILINEAR)
        x, y = (j % cols) * TILE[0], (j // cols) * TILE[1]
        canvas.paste(im, (x, y))
        draw.rectangle([x, y, x + 7 * len(lab) + 6, y + 13], fill=(0, 0, 0))
        draw.text((x + 3, y + 1), lab, fill=(255, 255, 255))
    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


class Session:
    def __init__(self, requirements: list[dict], q_emb: np.ndarray):
        self.requirements, self.q = requirements, q_emb          # (R, D) normalised
        self.steps: list[dict] = []                             # {env, i, obs, action, ego_b64}
        self.emb: list[np.ndarray] = []
        self.env_counts: dict[str, int] = {}
        self.current_env: str | None = None
        self.touched = time.time()


class RagService:
    def __init__(self, k: int = 3, current_log_steps: int = 10, model: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model, device="cpu")
        self.k, self.current_log_steps = k, current_log_steps
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def _embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True), dtype=np.float32)

    def reset(self, sid: str, requirements: list[dict]) -> dict:
        q = self._embed([r.get("text", "") for r in requirements])
        with self.lock:
            self.sessions[sid] = Session(requirements, q)
        return {"memory_format": "rag"}

    def step(self, sid: str, r: StepReq) -> dict:
        st = self.sessions[sid]
        obs = (r.observation or "").strip()
        e = self._embed([obs or "(no observation)"])[0]
        with self.lock:
            st.env_counts[r.env_label] = st.env_counts.get(r.env_label, 0) + 1
            st.steps.append({"env": r.env_label, "i": st.env_counts[r.env_label], "obs": obs, "action": r.action or "", "ego_b64": r.ego_jpeg_b64})
            st.emb.append(e)
            st.current_env = r.env_label
            st.touched = time.time()
        return {"n_steps": len(st.steps)}

    def memory(self, sid: str, probe_envs: list[str] | None = None) -> dict:
        st = self.sessions[sid]
        with self.lock:
            eligible = set(probe_envs) if probe_envs is not None else set(st.env_counts) - {st.current_env}
            idx = [j for j, s in enumerate(st.steps) if s["env"] in eligible and s["obs"]]
            blocks, frames = [], []
            if idx:
                E = np.stack([st.emb[j] for j in idx])                       # (N, D)
                sims = st.q @ E.T                                           # (R, N)
                for ri, req in enumerate(st.requirements):
                    order = np.argsort(-sims[ri])
                    picked, envs = [], set()
                    for o in order:
                        s = st.steps[idx[o]]
                        if s["env"] in envs:
                            continue
                        picked.append(s); envs.add(s["env"])
                        if len(picked) == self.k:
                            break
                    hits = "; ".join(f"{p['env']} step {p['i']}: \"{p['obs'][:160]}\"" for p in picked)
                    blocks.append(f"{req.get('id')} ({req.get('text', '')[:90]}): {hits}")
                    if picked and picked[0].get("ego_b64"):
                        frames.append((f"{req.get('id')}: {picked[0]['env']} s{picked[0]['i']}", picked[0]["ego_b64"]))
            cur = [s for s in st.steps if s["env"] == st.current_env][-self.current_log_steps:]
            n_cur = st.env_counts.get(st.current_env, 0) if st.current_env else 0
            current_log = "\n".join(f"[step {n_cur - len(cur) + i + 1}] {s['obs']} → {s['action']}" for i, s in enumerate(cur))
            steps_per_env = dict(st.env_counts)
        text_blocks = []
        if blocks:
            text_blocks.append({"env_label": "RETRIEVED", "n_steps": len(idx), "text": "\n".join(blocks), "image_b64": tile(frames)})
        return {"format": "rag", "blocks": [], "text_blocks": text_blocks, "memory_header": HEADER, "current_env": st.current_env,
                "current_log": current_log, "steps_per_env": steps_per_env, "diag": {}}

    def end(self, sid: str) -> None:
        with self.lock:
            self.sessions.pop(sid, None)

    def sweep(self, max_age_s: float = 6 * 3600) -> None:
        now = time.time()
        with self.lock:
            for sid in [s for s, st in self.sessions.items() if now - st.touched > max_age_s]:
                self.sessions.pop(sid, None)


def main() -> None:
    import uvicorn
    from fastapi import FastAPI, HTTPException
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8720)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--current-log-steps", type=int, default=10)
    a = p.parse_args()
    svc = RagService(a.k, a.current_log_steps)
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"ok": True, "format": "rag", "k": svc.k, "sessions": len(svc.sessions)}

    @app.post("/reset")
    def reset(r: ResetReq):
        svc.sweep()
        return svc.reset(r.session_id, r.requirements)

    @app.post("/step")
    def step(r: StepReq):
        if r.session_id not in svc.sessions:
            raise HTTPException(404, "unknown session; call /reset first")
        return svc.step(r.session_id, r)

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
