"""Preference and step encoders (paper Sec. 5.1) and the per-session feature cache.

Preference: the frozen backbone (through vLLM) rewrites each requirement into a few visual keywords; the keyword
tokens' input embeddings are the preference tokens (pooled inside the compressor).  MeMento-P uses the raw
requirement text instead.

Step: ego image and map image go through the backbone's vision tower + merger (the exact tokens the LM would
see) and are average-pooled to small grids (20 + 9 tokens by default); the step's text (observation, thoughts,
action) contributes up to `text_tokens` input-embedding rows.  Everything lives in the LM's input-embedding
space (hidden = 5120 for Qwen3.8-27B) and is cached as fp16 safetensors per session.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import torch
from PIL import Image

from .backbone import Backbone
from .config import BACKBONE, FEATURE_ROOT, EncoderConfig
from .data import Session, Step

KEYWORD_SYSTEM = ("You turn home-buyer requirements into short visual search keywords for an embodied agent that "
                  "inspects houses. Keywords name rooms, objects, counts, materials or layout facts that could be "
                  "seen while walking through a house.")
KEYWORD_PROMPT = """Requirements:
{block}

For EACH requirement id, give 3 to 6 short keywords (1-3 words each) that an agent should look for to verify it.
Make implicit lifestyle statements concrete (e.g. "I cook a lot" -> kitchen, stove, fridge, countertop).
Return ONLY a JSON object mapping requirement id to a list of keyword strings, e.g. {{"r01": ["three bedrooms", "bed"]}}."""


def _json_object(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group())
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def requirements_hash(requirements: list[dict]) -> str:
    return hashlib.sha1("\n".join(f"{r.get('id')}:{r.get('text')}" for r in requirements).encode()).hexdigest()[:16]


def generate_keywords(requirements: list[dict], api_base: str, model: str = BACKBONE, cache_file: Path | None = None,
                      timeout: float = 120.0) -> dict[str, list[str]]:
    """{req id: [keywords]} from the backbone through vLLM; cached by requirement content."""
    key = requirements_hash(requirements)
    cache = {}
    if cache_file and cache_file.exists():
        try:
            cache = json.loads(cache_file.read_text())
        except ValueError:
            cache = {}
    if key in cache:
        return cache[key]
    from openai import OpenAI
    client = OpenAI(base_url=api_base, api_key="EMPTY", timeout=timeout)
    block = "\n".join(f"  [{r['id']}] {r['text']}" for r in requirements)
    text = ""
    for attempt in range(3):
        resp = client.chat.completions.create(model=model, temperature=0.0, max_tokens=600,
                                              messages=[{"role": "system", "content": KEYWORD_SYSTEM},
                                                        {"role": "user", "content": KEYWORD_PROMPT.format(block=block)}])
        text = resp.choices[0].message.content or ""
        obj = _json_object(text)
        if obj:
            break
    else:
        obj = {}
    out: dict[str, list[str]] = {}
    for r in requirements:
        kws = obj.get(r["id"], []) if isinstance(obj, dict) else []
        kws = [str(k).strip() for k in kws if str(k).strip()] if isinstance(kws, list) else []
        if not kws:  # fall back to the requirement's own content words
            kws = [w for w in re.findall(r"[A-Za-z][A-Za-z ]{2,}", r["text"])][:4] or [r["text"]]
        out[r["id"]] = kws[:6]
    if cache_file:
        cache[key] = out
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1))
    return out


class StepEncoder:
    """Turns sessions into step tokens and preference tokens in the backbone's input-embedding space."""

    def __init__(self, backbone: Backbone, cfg: EncoderConfig):
        self.bb, self.cfg = backbone, cfg
        cfg.hidden = backbone.hidden
        self.n_img = cfg.ego_pool[0] * cfg.ego_pool[1] + cfg.map_pool[0] * cfg.map_pool[1]

    # ── preference ──────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def preference_tokens(self, requirements: list[dict], keywords: dict[str, list[str]] | None) -> dict[str, torch.Tensor]:
        """'kw': keyword tokens (MeMento), 'raw': requirement-text tokens (MeMento-P); both (n, hidden) fp16."""
        kw_texts = []
        for r in requirements:
            kws = (keywords or {}).get(r["id"], [])
            kw_texts.append(", ".join(kws) if kws else r["text"])
        kw = torch.cat(self.bb.text_embeddings(kw_texts, max_tokens=max(4, self.cfg.max_keywords // max(1, len(requirements)))), 0)
        raw = torch.cat(self.bb.text_embeddings([r["text"] for r in requirements], max_tokens=24), 0)
        return {"kw": kw.to(torch.float16).cpu(), "raw": raw.to(torch.float16).cpu()}

    # ── steps ───────────────────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def step_image_tokens(self, steps: list[Step]) -> torch.Tensor:
        """(T, n_img, hidden) fp16; zeros for steps whose frames are missing."""
        T, H = len(steps), self.bb.hidden
        out = torch.zeros(T, self.n_img, H, dtype=torch.float16)
        egos = [(i, s.ego_path) for i, s in enumerate(steps) if s.ego_path]
        maps = [(i, s.map_path) for i, s in enumerate(steps) if s.map_path]
        n_ego = self.cfg.ego_pool[0] * self.cfg.ego_pool[1]
        for items, pool, offset in ((egos, self.cfg.ego_pool, 0), (maps, self.cfg.map_pool, n_ego)):
            for j in range(0, len(items), 128):
                chunk = items[j:j + 128]
                images = [Image.open(p) for _, p in chunk]
                grids = self.bb.image_grids(images)
                for (i, _), g in zip(chunk, grids):
                    out[i, offset:offset + pool[0] * pool[1]] = self.bb.pool_grid(g, pool).to(torch.float16).cpu()
        return out

    @torch.no_grad()
    def step_text_tokens(self, steps: list[Step]) -> tuple[torch.Tensor, torch.Tensor]:
        """(T, text_tokens, hidden) fp16 and (T, text_tokens) bool mask.  Observation first, then thoughts+action."""
        T, K, H = len(steps), self.cfg.text_tokens, self.bb.hidden
        out = torch.zeros(T, K, H, dtype=torch.float16)
        mask = torch.zeros(T, K, dtype=torch.bool)
        k_obs = min(K, max(4, (2 * K) // 3))
        obs = self.bb.text_embeddings([f"Observation: {s.observation.strip()}" for s in steps], max_tokens=k_obs)
        act = self.bb.text_embeddings([f"Action: {s.action_text}" + ("" if s.exec_ok else " (failed)") +
                                       (f". Thoughts: {s.thoughts.strip()}" if s.thoughts else "") for s in steps], max_tokens=K)
        for i in range(T):
            o, a = obs[i], act[i]
            o = o[:K]
            n_a = max(0, min(a.shape[0], K - o.shape[0]))
            toks = torch.cat([o, a[:n_a]], 0)[:K]
            out[i, :toks.shape[0]] = toks.to(torch.float16).cpu()
            mask[i, :toks.shape[0]] = True
        return out, mask


# ── feature cache ──────────────────────────────────────────────────────────────────────────────────────

def session_cache_dir(session_key: str, root: Path = FEATURE_ROOT) -> Path:
    return root / hashlib.sha1(session_key.encode()).hexdigest()[:20]


def write_session_features(session: Session, enc: StepEncoder, keywords: dict[str, list[str]] | None,
                           labels: list, root: Path = FEATURE_ROOT) -> Path:
    """Cache step tokens, preference tokens and labels for one session.  Layout:
         steps.safetensors   img (T, n_img, H) f16 | txt (T, K, H) f16 | txt_mask (T, K) bool
                             env_idx (T) int16 (first-visit order) | step_idx (T) int16 (step within env, 0-based)
                             label (T) int8 | label_req (T, R) int8
         pref.safetensors    kw (P, H) f16 | raw (P2, H) f16
         meta.json           session_dir, instance_id, track, tier, env order, env ids, turns, requirement ids, keywords"""
    from safetensors.torch import save_file
    out = session_cache_dir(session.key, root)
    out.mkdir(parents=True, exist_ok=True)
    steps = session.steps
    order = session.env_order()
    env_pos = {e: i for i, e in enumerate(order)}
    env_idx = torch.tensor([env_pos[s.env_label] for s in steps], dtype=torch.int16)
    counters: dict[str, int] = {}
    step_idx = []
    for s in steps:
        step_idx.append(counters.get(s.env_label, 0))
        counters[s.env_label] = counters.get(s.env_label, 0) + 1
    req_ids = [r["id"] for r in session.instance["requirements"]]
    from .config import LABEL_CLASSES
    cls_id = {c: i for i, c in enumerate(LABEL_CLASSES)}
    label = torch.tensor([cls_id[l.cls] for l in labels], dtype=torch.int8)
    label_req = torch.tensor([[cls_id[l.per_req.get(r, "irrelevant")] for r in req_ids] for l in labels], dtype=torch.int8)
    img = enc.step_image_tokens(steps)
    txt, txt_mask = enc.step_text_tokens(steps)
    save_file({"img": img, "txt": txt, "txt_mask": txt_mask, "env_idx": env_idx,
               "step_idx": torch.tensor(step_idx, dtype=torch.int16), "label": label, "label_req": label_req},
              str(out / "steps.safetensors"))
    pref = enc.preference_tokens(session.instance["requirements"], keywords)
    save_file(pref, str(out / "pref.safetensors"))
    meta = {"session_dir": str(session.session_dir), "instance_id": session.instance_id, "track": session.track,
            "tier": session.tier, "agent_class": session.agent_class, "env_order": order,
            "env_ids": {e: session.env_entry(e)["env_id"] for e in order},
            "golden": {e: bool(session.env_entry(e)["is_golden"]) for e in order},
            "turns": [s.turn for s in steps], "req_ids": req_ids, "keywords": keywords or {},
            "is_correct": session.is_correct, "chosen_env_label": session.chosen_env_label,
            "encoder": {"ego_pool": list(enc.cfg.ego_pool), "map_pool": list(enc.cfg.map_pool), "text_tokens": enc.cfg.text_tokens,
                        "hidden": enc.bb.hidden, "backbone": enc.bb.model_name}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def load_session_features(cache_dir: Path, device: str | torch.device = "cpu") -> dict:
    from safetensors.torch import load_file
    d = load_file(str(cache_dir / "steps.safetensors"), device=str(device))
    d.update({f"pref_{k}": v for k, v in load_file(str(cache_dir / "pref.safetensors"), device=str(device)).items()})
    d["meta"] = json.loads((cache_dir / "meta.json").read_text())
    return d
