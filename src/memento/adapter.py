#!/usr/bin/env python3
"""MeMento adapter, and its LM-in-the-loop trainer (stage B, not used for the evaluated adapter): the adapter that turns the frozen backbone's probe states of a house visit into soft verdict
tokens, trained through the frozen LM so that the tokens are legible in the agent's prompt.

Example kinds (all share the agent-side memory layout of memento.memory_prompts):
  recon    "Write out the memory record of Env K in words" -> oracle record text (per-requirement verdict + evidence; seen)
  best     "Which environment best satisfies the requirements (most confirmed, no ruled out)?" -> "Env K"
  conf     "Which requirement ids are confirmed in Env K?" -> "r01, r04" | "none"       (also ruled out: kind 'ruled')
  verdict  "What is the verdict for rXX in Env K?" -> confirmed | ruled out | doubtful | unchecked
Loss = token CE on the answer (verdict words weighted).  Only the adapter trains; the LM is frozen (bf16, checkpointed).

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m memento.adapter --data $MEMENTO_WORK/readings \
      --out results/memento_train/adapter_b [--epochs 3 --batch 16 --tokens-per-slot 1 --layers 0,1,2,3]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memento.config import BACKBONE, HF_HUB_CACHE, REPO_ROOT, MEMENTO_WORK  # noqa: E402
from memento.oracle import CODES, render_record  # noqa: E402
from memento.prompts import PLACEHOLDER_TOKEN, qa_system_prompt  # noqa: E402
from memento.memory_prompts import SR_WRITE_INSTRUCTION, sr_memory_text, sr_system_prompt  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", HF_HUB_CACHE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from memento.memory_prompts import VERDICT_TEXT  # noqa: E402
CODE_OF_WORD = {"unchecked": 0, "confirmed": 1, "excluded": 2, "ruled": 2, "doubtful": 3}
Q_BEST = ("Which environment best satisfies the requirements so far (the most confirmed requirements and none excluded; among "
          "equals the fewest doubtful)? Answer with the environment label only, e.g. Env C.")
Q_CONF = "Which requirement ids are confirmed in {env}? Answer with the ids separated by commas, or 'none'."
Q_RULED = "Which requirement ids are excluded in {env}? Answer with the ids separated by commas, or 'none'."
Q_VERDICT = "What is the memory verdict for {rid} in {env}? Answer with exactly one of: confirmed, excluded, doubtful, unchecked."


# ── adapter ──────────────────────────────────────────────────────────────────────────────────────────────────────

class SoftRecAdapter(nn.Module):
    """Probe states (S slots x L layers x H) of one house -> soft tokens in the LM input space.

    mode 'free':    every token is a free vector (LayerNorm scaled to the embedding row norm).
    mode 'mixture': per requirement slot a verdict head gives p over (unchecked, confirmed, excluded, doubtful); the slot's first
                    token is sum_c p_c * E[verdict word c] (input embeddings of the four words) + gate * free residual, so the token
                    is legible from the start and can drift off the word manifold during LM-in-the-loop training; further tokens of
                    a slot (tokens_per_slot > 1) are free residual tokens.  The 'seen' slot (use_seen) has only free tokens.
    """

    def __init__(self, hidden: int = 5120, layer_sel: tuple[int, ...] = (0, 1, 2, 3), d: int = 1024, depth: int = 2, heads: int = 8,
                 tokens_per_slot: int = 1, max_slots: int = 12, use_vlogits: bool = True, row_norm_target: float | None = None, dropout: float = 0.1,
                 mode: str = "free", use_seen: bool = True, verdict_emb: torch.Tensor | None = None):
        super().__init__()
        self.cfg = {"hidden": hidden, "layer_sel": list(layer_sel), "d": d, "depth": depth, "heads": heads, "tokens_per_slot": tokens_per_slot,
                    "max_slots": max_slots, "use_vlogits": use_vlogits, "row_norm_target": row_norm_target, "dropout": dropout,
                    "mode": mode, "use_seen": use_seen}
        self.layer_sel = list(layer_sel)
        self.T, self.H, self.mode, self.use_seen = tokens_per_slot, hidden, mode, use_seen
        in_dim = len(layer_sel) * hidden
        self.norm_in = nn.LayerNorm(in_dim)
        self.proj_in = nn.Linear(in_dim, d)
        self.slot_embed = nn.Embedding(max_slots, d)
        self.use_vlogits = use_vlogits
        if use_vlogits:
            self.vlog_proj = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, tokens_per_slot * hidden)
        self.tok_norm = nn.LayerNorm(hidden)
        if row_norm_target:
            with torch.no_grad():
                self.tok_norm.weight.fill_(row_norm_target / math.sqrt(hidden))
                self.tok_norm.bias.zero_()
        self.verdict_head = nn.Linear(d, 4)
        self.register_buffer("verdict_emb", verdict_emb.float().clone() if verdict_emb is not None else torch.zeros(4, hidden))
        self.register_buffer("verdict_bias", torch.zeros(4))     # decision calibration (set after pre-training, not trained)
        self.gate = nn.Parameter(torch.zeros(1))
        self.last_logits: torch.Tensor | None = None

    def forward(self, cues: torch.Tensor, vlogits: torch.Tensor | None, slot_ids: torch.Tensor) -> torch.Tensor:
        """cues (B, S, L_all, H); vlogits (B, S, 4) (zeros for the 'seen' slot); slot_ids (B, S) long; the last slot is 'seen'.
        Returns (B, S_used * T, H) fp32; self.last_logits = verdict logits (B, S_req, 4) in mixture mode."""
        if not self.use_seen:
            cues, slot_ids = cues[:, :-1], slot_ids[:, :-1]
            vlogits = None if vlogits is None else vlogits[:, :-1]
        B, S = cues.shape[:2]
        x = cues[:, :, self.layer_sel].float().reshape(B, S, -1)
        x = self.proj_in(self.norm_in(x)) + self.slot_embed(slot_ids)
        if self.use_vlogits and vlogits is not None:
            v = vlogits.float()
            v = v - v.mean(-1, keepdim=True)   # restricted logits -> centred (log-odds-like) features
            x = x + self.vlog_proj(v)
        h = self.encoder(x)
        free = self.tok_norm(self.out(self.out_norm(h)).reshape(B, S, self.T, self.H))           # (B, S, T, H)
        if self.mode != "mixture":
            self.last_logits = None
            return free.reshape(B, S * self.T, self.H)
        S_req = S - 1 if self.use_seen else S
        logits = self.verdict_head(h[:, :S_req]) + self.verdict_bias
        self.last_logits = logits
        mix = torch.softmax(logits.float(), -1) @ self.verdict_emb                                 # (B, S_req, H)
        tok = free.clone()
        tok[:, :S_req, 0] = mix + self.gate * free[:, :S_req, 0]
        return tok.reshape(B, S * self.T, self.H)

    def n_slots(self, n_req: int) -> int:
        return n_req + (1 if self.use_seen else 0)


def save_adapter(path, adapter: SoftRecAdapter, extra: dict | None = None) -> None:
    torch.save({"config": adapter.cfg, "state_dict": adapter.state_dict(), **(extra or {})}, path)


def load_adapter(path, map_location="cpu") -> tuple[SoftRecAdapter, dict]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    cfg = payload["config"]
    ad = SoftRecAdapter(cfg["hidden"], tuple(cfg["layer_sel"]), cfg["d"], cfg["depth"], cfg["heads"], cfg["tokens_per_slot"], cfg["max_slots"],
                        cfg["use_vlogits"], None, cfg.get("dropout", 0.1), cfg.get("mode", "free"), cfg.get("use_seen", True))
    missing, unexpected = ad.load_state_dict(payload["state_dict"], strict=False)
    allowed = {"verdict_head.weight", "verdict_head.bias", "verdict_emb", "verdict_bias", "gate"}   # checkpoints from before the mixture mode
    assert not unexpected and set(missing) <= allowed, (missing, unexpected)
    return ad, {k: v for k, v in payload.items() if k not in ("config", "state_dict")}


# ── data ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def load_sessions(data_dir: Path) -> list[dict]:
    out = []
    for p in sorted(data_dir.glob("*.pt")):
        d = torch.load(p, weights_only=False)
        if not d["examples"]:
            continue
        full = {}
        for e in d["examples"]:
            if e["n"] == e["N"]:
                full[e["env"]] = e
        d["full"] = full
        d["path"] = str(p)
        out.append(d)
    return out


def split_sessions(sessions: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    ids = sorted({s["meta"]["instance_id"] for s in sessions})
    random.Random(seed).shuffle(ids)
    val = set(ids[: max(1, int(round(len(ids) * val_fraction)))])
    return [s for s in sessions if s["meta"]["instance_id"] not in val], [s for s in sessions if s["meta"]["instance_id"] in val]


def oracle_best(full: dict, env_order: list[str]) -> str | None:
    scored = []
    for e in env_order:
        if e not in full:
            continue
        v = full[e]["verdict"]
        scored.append((-v.count(1), v.count(2) > 0, v.count(3), e))
    ok = sorted(s for s in scored if not s[1])
    if not ok:
        return None
    top = [s for s in ok if s[0] == ok[0][0] and s[2] == ok[0][2]]
    return top[0][3] if len(top) == 1 else None


class SoftRecItems(Dataset):
    """Items reference a session and describe which records go into the prompt and what the LM must answer."""

    def __init__(self, sessions: list[dict], seed: int, qa_per_session: dict[str, int] | None = None, max_envs: int = 20, recon: bool = True,
                 recon_envs: int = 4):
        self.sessions = sessions
        self.recon_envs = recon_envs
        self.items: list[dict] = []
        rng = random.Random(seed)
        qa = qa_per_session or {"best": 1, "conf": 2, "ruled": 1, "verdict": 4}
        for si, s in enumerate(sessions):
            order = [e for e in s["meta"]["env_order"] if e in s["full"]][-max_envs:]
            if not order:
                continue
            req_ids = s["meta"]["req_ids"]
            if recon:
                for ei, e in enumerate(s["examples"]):
                    if e["env"] in order:
                        self.items.append({"s": si, "kind": "recon", "ex": ei, "env": e["env"]})
            best = oracle_best(s["full"], order)
            if best and qa.get("best"):
                self.items.append({"s": si, "kind": "best", "ex": None, "env": best})
            for kind in ("conf", "ruled"):
                for e in rng.sample(order, min(len(order), qa.get(kind, 0))):
                    self.items.append({"s": si, "kind": kind, "ex": None, "env": e})
            for _ in range(qa.get("verdict", 0)):
                e = rng.choice(order)
                rid_i = rng.randrange(len(req_ids))
                self.items.append({"s": si, "kind": "verdict", "ex": None, "env": e, "rid_i": rid_i})
        rng.shuffle(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> dict:
        it = self.items[k]
        s = self.sessions[it["s"]]
        meta = s["meta"]
        req_ids = meta["req_ids"]
        order = [e for e in meta["env_order"] if e in s["full"]][-20:]
        records = {e: s["full"][e] for e in order}
        if it["kind"] == "recon":
            ex = s["examples"][it["ex"]]
            records[ex["env"]] = ex                                  # the probed environment at its prefix
            if self.recon_envs and len(order) > self.recon_envs:     # shorter prompts: the probed house + a few others, visit order kept
                rng = random.Random(f"{meta['instance_id']}|{it['ex']}")
                others = [e for e in order if e != ex["env"]]
                keep = set(rng.sample(others, self.recon_envs - 1)) | {ex["env"]}
                order = [e for e in order if e in keep]
            question = SR_WRITE_INSTRUCTION.format(env=ex["env"])
            target = ex["record"].replace(" ruled out", " excluded")
        elif it["kind"] == "best":
            question, target = Q_BEST, it["env"]
        elif it["kind"] in ("conf", "ruled"):
            code = 1 if it["kind"] == "conf" else 2
            ids = [r for r, c in zip(req_ids, records[it["env"]]["verdict"]) if c == code]
            question = (Q_CONF if code == 1 else Q_RULED).format(env=it["env"])
            target = ", ".join(ids) if ids else "none"
        else:
            rid = req_ids[it["rid_i"]]
            question = Q_VERDICT.format(rid=rid, env=it["env"])
            target = VERDICT_TEXT[records[it["env"]]["verdict"][it["rid_i"]]]
        envs = [(e, records[e]["n"]) for e in order]
        cues = torch.stack([records[e]["cues"] for e in order])                       # (E, S, L, H)
        S = cues.shape[1]
        vlog = torch.zeros(len(order), S, 4)
        for i, e in enumerate(order):
            vlog[i, : S - 1] = records[e]["vlogits2"]
        slot_ids = torch.tensor([list(range(S - 1)) + [11]] * len(order))
        text_records = {e: render_record(req_ids, records[e]["verdict"], _evidence_of(records[e]), _seen_of(records[e])).replace(" ruled out", " excluded")
                        for e in order}
        codes = torch.tensor([records[e]["verdict"] for e in order])                         # (E, R) oracle verdicts of the shown records
        return {"instance_id": meta["instance_id"], "req_ids": req_ids, "envs": envs, "cues": cues, "vlog": vlog, "slot_ids": slot_ids, "codes": codes,
                "question": question, "target": target, "kind": it["kind"], "env": it["env"], "n_envs_pool": len(meta["env_order"]),
                "text_records": text_records}


def _evidence_of(ex: dict) -> dict:
    # the extraction stored the rendered record only; recover evidence phrases from it for the text-reference evaluation
    out = {}
    for part in ex["record"].split("; seen:")[0].split("; "):
        if "(" in part:
            rid = part.split(" ", 1)[0]
            out[rid] = part[part.index("(") + 1: part.rindex(")")]
    return out


def _seen_of(ex: dict) -> str:
    return ex["record"].split("; seen: ", 1)[-1]


def collate(batch: list[dict]) -> dict:
    return {"examples": batch}


def val_loader_of(ds, batch: int) -> DataLoader:
    return DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=collate, num_workers=1)


# ── trainer ──────────────────────────────────────────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, a, instances: dict[str, dict]):
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
        self.a, self.instances = a, instances
        self.device = torch.device("cuda")
        self.tok = AutoTokenizer.from_pretrained(BACKBONE)
        self.ph_id = self.tok.convert_tokens_to_ids(PLACEHOLDER_TOKEN)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        print("loading backbone …", flush=True)
        self.lm = Qwen3_5ForConditionalGeneration.from_pretrained(BACKBONE, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device)
        for p in self.lm.parameters():
            p.requires_grad_(False)
        self.lm.gradient_checkpointing_enable()
        self.lm.train()   # checkpointing needs train mode; the model has no dropout
        self.embed = self.lm.get_input_embeddings()
        self.row_norm = float(self.embed.weight.float().norm(dim=1).mean())
        # verdict first tokens: inside a record ("r01 confirmed") the word carries a leading space; as a bare answer it does not
        self.v_space = torch.tensor([self.tok(" " + VERDICT_TEXT[c], add_special_tokens=False)["input_ids"][0] for c in range(4)], device=self.device)
        self.v_bare = torch.tensor([self.tok(VERDICT_TEXT[c], add_special_tokens=False)["input_ids"][0] for c in range(4)], device=self.device)
        self.verdict_emb = self.embed.weight[self.v_space].detach().float().clone()          # (4, H) for mixture-mode adapters
        self.seen = True
        print("row norm", round(self.row_norm, 3), "verdict ids", self.v_space.tolist(), self.v_bare.tolist(), flush=True)

    def build(self, ex: dict, text_mode: bool) -> dict:
        inst = self.instances[ex["instance_id"]]
        use_action = zlib.crc32(f"{ex['instance_id']}|{ex['question']}|{ex['env']}".encode()) % 100 < int(100 * self.a.action_prompt_frac)
        sys_text = sr_system_prompt(inst["requirements"], ex["n_envs_pool"]) if use_action else qa_system_prompt(inst["requirements"])
        if text_mode:   # reference: the same questions over oracle TEXT records
            from memento.memory_prompts import SR_LEGEND
            mem = "MEMORY — one record per environment you already visited (verdict per requirement with evidence; what was seen).\n" + SR_LEGEND + "\n"
            mem += "".join(f"\n{e} ({n} step{'s' if n != 1 else ''}): {ex['text_records'][e]}" for e, n in ex["envs"]) + "\n"
        else:
            mem = sr_memory_text(ex["envs"], ex["req_ids"], self.a.tokens_per_slot, seen=self.seen)
        msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": mem + "\n" + ex["question"]}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        t_enc = self.tok(ex["target"], add_special_tokens=False, return_offsets_mapping=True)
        t_ids = t_enc["input_ids"] + [self.im_end]
        # positions (within the target) of the verdict words, for the verdict-accuracy metric and the loss weight
        vpos: list[tuple[int, int]] = []   # (target token index, oracle code)
        if ex["kind"] == "recon":
            for rid in ex["req_ids"]:
                key = f"{rid} "
                i = ex["target"].find(key)
                if i < 0:
                    continue
                start = i + len(key)
                word = ex["target"][start:].split(" ")[0].rstrip(";")
                code = CODE_OF_WORD.get(word)
                for ti, (s0, _) in enumerate(t_enc["offset_mapping"]):
                    if s0 == start or (s0 < start and ti + 1 < len(t_enc["offset_mapping"]) and t_enc["offset_mapping"][ti + 1][0] > start):
                        if code is not None:
                            vpos.append((ti, code))
                        break
        elif ex["kind"] == "verdict":
            vpos.append((0, CODE_OF_WORD[ex["target"].split()[0]]))
        choice = None   # ('best': target token index of the env letter, candidate ids of all visited envs, index of the right one)
        if ex["kind"] == "best":
            letters = [e.split()[-1] for e, _ in ex["envs"]]
            cand = [self.tok(" " + l, add_special_tokens=False)["input_ids"][0] for l in letters]
            start = len("Env ")
            for ti, (s0, _) in enumerate(t_enc["offset_mapping"]):
                if s0 == start:
                    choice = (ti, cand, letters.index(ex["target"].split()[-1]))
                    break
        return {"ids": p_ids + t_ids, "n_prompt": len(p_ids), "n_target": len(t_ids), "vpos": vpos, "n_ph": sum(1 for t in p_ids if t == self.ph_id), "choice": choice}

    def step(self, batch: dict, adapter: SoftRecAdapter | None, text_mode: bool = False) -> dict:
        exs = batch["examples"]
        built = [self.build(ex, text_mode) for ex in exs]
        L = max(len(b["ids"]) for b in built)
        input_ids = torch.full((len(exs), L), self.pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((len(exs), L), dtype=torch.long, device=self.device)
        for i, b in enumerate(built):
            input_ids[i, : len(b["ids"])] = torch.tensor(b["ids"], device=self.device)
            attn[i, : len(b["ids"])] = 1
        emb = self.embed(input_ids)
        if not text_mode:
            cues = torch.cat([ex["cues"] for ex in exs], 0).to(self.device)             # (G, S, L, H)
            vlog = torch.cat([ex["vlog"] for ex in exs], 0).to(self.device)
            slots = torch.cat([ex["slot_ids"] for ex in exs], 0).to(self.device)
            soft = adapter(cues, vlog, slots)                                              # (G, S_used*T, H)
            ph = input_ids == self.ph_id
            for i, (ex, b) in enumerate(zip(exs, built)):
                n_slots = adapter.n_slots(ex["cues"].shape[1] - 1)
                assert b["n_ph"] == ex["cues"].shape[0] * n_slots * self.a.tokens_per_slot, (b["n_ph"], ex["cues"].shape)
            emb = emb.masked_scatter(ph.unsqueeze(-1), soft.reshape(-1, soft.shape[-1]).to(emb.dtype))
        hidden = self.lm.model(input_ids=input_ids, inputs_embeds=emb, attention_mask=attn, use_cache=False).last_hidden_state
        losses, n_tok, tok_correct, seq_correct = [], 0, 0, 0
        v_correct, v_total, v_conf = 0, 0, [[0] * 4 for _ in range(4)]
        c_correct, c_total = 0, 0
        for i, b in enumerate(built):
            n_p, n_t = b["n_prompt"], b["n_target"]
            pos = torch.arange(n_p - 1, n_p - 1 + n_t, device=self.device)
            logits = self.lm.lm_head(hidden[i, pos]).float()                                # (n_t, V)
            tgt = input_ids[i, n_p: n_p + n_t]
            w = torch.ones(n_t, device=self.device)
            for ti, _ in b["vpos"]:
                w[ti] = self.a.verdict_weight
            ce = F.cross_entropy(logits, tgt, reduction="none")
            losses.append((ce * w).sum() / w.sum())
            pred = logits.argmax(-1)
            tok_correct += int((pred == tgt).sum()); n_tok += n_t
            seq_correct += int(bool((pred == tgt).all()))
            cand = self.v_bare if exs[i]["kind"] == "verdict" else self.v_space
            for ti, code in b["vpos"]:
                pv = int(logits[ti, cand].argmax())
                v_correct += int(pv == code); v_total += 1; v_conf[code][pv] += 1
            if b["choice"] is not None:
                ti, cands, right = b["choice"]
                c_total += 1; c_correct += int(int(logits[ti, torch.tensor(cands, device=self.device)].argmax()) == right)
        loss = torch.stack(losses).mean()
        head_acc = None
        if not text_mode and adapter is not None and adapter.last_logits is not None and self.a.head_ce > 0:
            codes = torch.cat([ex["codes"] for ex in exs], 0).to(self.device)           # (G, R)
            hl = adapter.last_logits
            loss = loss + self.a.head_ce * F.cross_entropy(hl.reshape(-1, 4).float(), codes.reshape(-1))
            head_acc = float((hl.argmax(-1) == codes).float().mean())
        return {"loss": loss, "loss_value": float(loss.detach()), "head_acc": head_acc, "n": len(exs), "c_correct": c_correct, "c_total": c_total, "tok_correct": tok_correct, "n_tok": n_tok, "seq_correct": seq_correct, "v_correct": v_correct,
                "v_total": v_total, "v_conf": v_conf, "kinds": [ex["kind"] for ex in exs], "tokens": int(attn.sum())}


def evaluate(trainer: Trainer, adapter: SoftRecAdapter | None, loader: DataLoader, text_mode: bool = False) -> dict:
    if adapter is not None:
        adapter.eval()
    agg: dict[str, dict] = {}
    conf = [[0] * 4 for _ in range(4)]
    with torch.no_grad():
        for vb in loader:
            for ex in vb["examples"]:   # one example at a time: per-kind metrics
                r1 = trainer.step({"examples": [ex]}, adapter, text_mode)
                k = ex["kind"]
                a = agg.setdefault(k, {"n": 0, "seq": 0, "tok": 0, "n_tok": 0, "v": 0, "nv": 0, "loss": 0.0, "c": 0, "nc": 0})
                a["n"] += 1; a["seq"] += r1["seq_correct"]; a["tok"] += r1["tok_correct"]; a["n_tok"] += r1["n_tok"]
                a["c"] += r1["c_correct"]; a["nc"] += r1["c_total"]
                a["v"] += r1["v_correct"]; a["nv"] += r1["v_total"]; a["loss"] += r1["loss_value"]
                for x in range(4):
                    for y in range(4):
                        conf[x][y] += r1["v_conf"][x][y]
    if adapter is not None:
        adapter.train()
    out = {}
    for k, a in agg.items():
        out[k] = {"n": a["n"], "seq_acc": round(a["seq"] / max(a["n"], 1), 4), "tok_acc": round(a["tok"] / max(a["n_tok"], 1), 4),
                  "loss": round(a["loss"] / max(a["n"], 1), 4)}
        if a["nv"]:
            out[k]["verdict_acc"] = round(a["v"] / a["nv"], 4)
        if a["nc"]:
            out[k]["choice_acc"] = round(a["c"] / a["nc"], 4)
    f1 = []
    for c in range(4):
        tp = conf[c][c]; fp = sum(conf[x][c] for x in range(4) if x != c); fn = sum(conf[c][y] for y in range(4) if y != c)
        f1.append(round(2 * tp / max(2 * tp + fp + fn, 1), 3))
    out["verdict_f1"] = dict(zip(CODES, f1))
    out["verdict_confusion"] = conf
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(MEMENTO_WORK / "readings"))
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "train"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--tokens-per-slot", type=int, default=1)
    p.add_argument("--layers", default="0,1,2,3", help="indices into the saved probe layers (16,32,48,64)")
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--no-vlogits", action="store_true")
    p.add_argument("--verdict-weight", type=float, default=3.0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-val", type=int, default=240)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--text-ref-eval", action="store_true", help="also evaluate the QA kinds with oracle TEXT records (legibility upper bound)")
    p.add_argument("--init", default=None)
    p.add_argument("--action-prompt-frac", type=float, default=0.25, help="fraction of examples under the agent's long action system prompt (rest: short QA prompt)")
    p.add_argument("--recon-envs", type=int, default=4, help="records shown in a reconstruction prompt: the probed house + this many minus one others (0 = all)")
    p.add_argument("--mode", default="mixture", choices=["free", "mixture"])
    p.add_argument("--no-seen", action="store_true", help="drop the 'seen' slot (records hold only the requirement tokens)")
    p.add_argument("--head-ce", type=float, default=0.5, help="weight of the verdict-head CE on the oracle verdicts (mixture mode)")
    p.add_argument("--eval-only", action="store_true", help="evaluate --init on the validation items (QA through the frozen LM) and exit")
    p.add_argument("--lr-gate", type=float, default=None, help="learning rate of the residual gate (default: --lr)")
    a = p.parse_args()
    from memento.data import load_instances
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    instances = load_instances(a.data_dir)
    sessions = load_sessions(Path(a.data))
    train_s, val_s = split_sessions(sessions, a.val_fraction, a.seed)
    train_ds = SoftRecItems(train_s, a.seed, recon_envs=a.recon_envs)
    val_ds = SoftRecItems(val_s, a.seed + 1, qa_per_session={"best": 1, "conf": 1, "ruled": 1, "verdict": 2}, recon_envs=a.recon_envs)
    if a.limit:
        train_ds.items = train_ds.items[: a.limit]
    rng = random.Random(a.seed)
    rng.shuffle(val_ds.items)
    # balanced validation subset: up to max_val/2 recon + the rest QA
    rec = [it for it in val_ds.items if it["kind"] == "recon"][: a.max_val // 2]
    qa = [it for it in val_ds.items if it["kind"] != "recon"][: a.max_val - len(rec)]
    val_ds.items = rec + qa
    kinds = {}
    for it in train_ds.items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print(f"sessions train/val {len(train_s)}/{len(val_s)}; train items {len(train_ds)} {kinds}; val items {len(val_ds)}", flush=True)
    trainer = Trainer(a, instances)
    layer_sel = tuple(int(x) for x in a.layers.split(","))
    if a.init:
        adapter, _ = load_adapter(a.init)
        a.tokens_per_slot = adapter.T
    else:
        adapter = SoftRecAdapter(trainer.embed.weight.shape[1], layer_sel, a.d, a.depth, 8, a.tokens_per_slot, 12, not a.no_vlogits, trainer.row_norm,
                                 mode=a.mode, use_seen=not a.no_seen, verdict_emb=trainer.verdict_emb)
    trainer.seen = adapter.use_seen
    adapter.to(trainer.device).train()
    if a.eval_only:
        m = evaluate(trainer, adapter, val_loader_of(val_ds, a.batch))
        print("EVAL:", json.dumps({k: v for k, v in m.items() if k != "verdict_confusion"}), flush=True)
        (out / "eval_only.json").write_text(json.dumps(m, indent=1))
        return
    n_params = sum(p.numel() for p in adapter.parameters())
    print(f"adapter params {n_params / 1e6:.1f}M", flush=True)
    loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, collate_fn=collate, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=a.batch, shuffle=False, collate_fn=collate, num_workers=1)
    gate_params = [adapter.gate]
    other = [p for n, p in adapter.named_parameters() if n != "gate"]
    opt = torch.optim.AdamW([{"params": other}, {"params": gate_params, "lr": a.lr_gate or a.lr, "weight_decay": 0.0}], lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(st, total) / max(total, 1)))))
    status = {"run": out.name, "state": "running", "step": 0, "total_steps": total, "epoch": 0, "loss": None, "loss_history": [], "metrics": {},
              "args": vars(a), "adapter": adapter.cfg, "n_train": len(train_ds), "n_val": len(val_ds), "updated": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (out / "status.json").write_text(json.dumps(status, indent=1))
    if a.text_ref_eval:
        m = evaluate(trainer, None, val_loader, text_mode=True)
        print("TEXT-RECORD reference on val:", json.dumps({k: v for k, v in m.items() if k != "verdict_confusion"}), flush=True)
        status["text_reference"] = m
    m0 = evaluate(trainer, adapter, val_loader)
    print("untrained adapter on val:", json.dumps({k: v for k, v in m0.items() if k != "verdict_confusion"}), flush=True)
    best, step, t0, seen = -1.0, 0, time.time(), 0
    for epoch in range(a.epochs):
        for batch in loader:
            r = trainer.step(batch, adapter)
            opt.zero_grad(set_to_none=True)
            r["loss"].backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step(); sched.step(); step += 1; seen += r["tokens"]
            if step % 10 == 0 or step == total:
                el = time.time() - t0
                status.update(step=step, epoch=epoch + 1, loss=round(r["loss_value"], 4), lr=sched.get_last_lr()[0], eta_min=round((total - step) * el / step / 60, 1),
                              tokens_per_s=round(seen / el), batch_tok_acc=round(r["tok_correct"] / max(r["n_tok"], 1), 3),
                              batch_verdict_acc=round(r["v_correct"] / max(r["v_total"], 1), 3), head_acc=r["head_acc"], gate=round(float(adapter.gate), 4), updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              mem_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
                status["loss_history"].append([step, round(r["loss_value"], 4)])
                (out / "status.json").write_text(json.dumps(status, indent=1))
                print(f"ep {epoch + 1} step {step}/{total} loss {r['loss_value']:.4f} tok_acc {status['batch_tok_acc']} verdict_acc {status['batch_verdict_acc']} "
                      f"head_acc {status['head_acc']} gate {status['gate']} "
                      f"{el / step:.1f} s/step eta {status['eta_min']} min mem {status['mem_gib']} GiB", flush=True)
            if step % a.eval_every == 0 or step == total:
                m = evaluate(trainer, adapter, val_loader)
                status["metrics"] = {k: v for k, v in m.items() if k != "verdict_confusion"}
                print(f"val @ {step}: {json.dumps(status['metrics'])}", flush=True)
                score = m.get("recon", {}).get("verdict_acc", 0.0) + 0.5 * m.get("best", {}).get("choice_acc", 0.0)
                if score > best:
                    best = score
                    save_adapter(out / "adapter.pt", adapter, {"step": step, "metrics": m, "args": vars(a)})
                    (out / "metrics.json").write_text(json.dumps(m, indent=1))
                save_adapter(out / "adapter_last.pt", adapter, {"step": step, "metrics": m, "args": vars(a)})
                (out / "status.json").write_text(json.dumps(status, indent=1))
    status["state"] = "done"; status["updated"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (out / "status.json").write_text(json.dumps(status, indent=1))
    print("done; best score", best, flush=True)


if __name__ == "__main__":
    main()
