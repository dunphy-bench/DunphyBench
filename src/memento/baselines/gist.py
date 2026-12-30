#!/usr/bin/env python3
"""Baseline: task-agnostic soft compression in the style of gist tokens / ICAE, with the soft-record encoder's design.

Input   = the frozen backbone's states at 8 GENERIC cues ([rooms] [kitchen] [bedrooms] [bathrooms] [living room] [objects]
          [floors and walls] [map]) after reading one house WITHOUT the requirements (memento.integrate --gist).
Adapter = memento.adapter.SoftRecAdapter in 'free' mode: 8 soft tokens per house in the LM input space (no verdict head).
Target  = task-agnostic: reconstruct the agent's own notes of that house (deduplicated observation lines), nothing about requirements.
Stage A (no LM): bag-of-words warm start, each soft token's similarity to the LM's input embeddings should cover the notes' words
         (IDF-weighted), so the tokens start legible.
Stage B (frozen LM in the loop): from "Env K (12 steps): <8 soft tokens>" the frozen LM must write the notes; CE on the notes.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m memento.baselines.gist --data $MEMENTO_WORK/gist \
      --out results/memento_train/gist_adapter
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memento.config import BACKBONE, HF_HUB_CACHE, MEMENTO_WORK  # noqa: E402
from memento.prompts import PLACEHOLDER_TOKEN  # noqa: E402
from memento.memory_prompts import sr_env_label  # noqa: E402
from memento.adapter import SoftRecAdapter, load_sessions, save_adapter, split_sessions  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", HF_HUB_CACHE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
GIST_SYS = ("You are an embodied agent that explored several candidate houses. The message holds a compressed memory of one house you "
            "visited: learned memory tokens that encode what you observed there.")
GIST_ASK = "Write out your observations in this house, one per line, in visit order."
N_SLOTS = 8


def notes_text(ex: dict, max_chars: int = 700) -> str:
    return "\n".join(ex["notes"])[:max_chars] or "(no observation)"


def examples_of(sessions: list[dict]) -> list[dict]:
    out = []
    for s in sessions:
        for e in s["examples"]:
            out.append({"cues": e["cues"], "env": e["env"], "n": e["n"], "target": notes_text(e)})
    return out


def run_adapter(ad: SoftRecAdapter, cues: torch.Tensor, dev) -> torch.Tensor:
    """cues (B, 8, L, H) -> soft tokens (B, 8*T, H); all 8 slots kept (use_seen=True keeps the last slot)."""
    B = cues.shape[0]
    slot_ids = torch.arange(N_SLOTS, device=dev).unsqueeze(0).expand(B, -1)
    return ad(cues.to(dev), None, slot_ids)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(MEMENTO_WORK / "gist"))
    p.add_argument("--out", required=True)
    p.add_argument("--bow-epochs", type=int, default=10)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr-bow", type=float, default=3e-4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-target-tokens", type=int, default=160)
    p.add_argument("--max-val", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    torch.manual_seed(a.seed); random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(BACKBONE)
    sessions = load_sessions(Path(a.data))
    tr_s, va_s = split_sessions(sessions, 0.1, a.seed)
    train, val = examples_of(tr_s), examples_of(va_s)
    random.Random(a.seed).shuffle(train); random.Random(a.seed + 1).shuffle(val)
    val = val[: a.max_val]
    print(f"examples train {len(train)} val {len(val)}", flush=True)
    print("loading backbone …", flush=True)
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(BACKBONE, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    for prm in lm.parameters():
        prm.requires_grad_(False)
    E = lm.get_input_embeddings().weight                                   # (V, H) bf16
    row_norm = float(E.float().norm(dim=1).mean())
    H = E.shape[1]
    ad = SoftRecAdapter(H, (0, 1, 2, 3), 1024, 2, 8, 1, 12, False, row_norm, 0.1, mode="free", use_seen=True).to(dev)
    print(f"adapter params {sum(x.numel() for x in ad.parameters()) / 1e6:.1f}M", flush=True)
    # ── stage A: IDF-weighted bag-of-words warm start (no LM forward) ──
    def bag(text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"][: a.max_target_tokens]
    df = torch.zeros(E.shape[0])
    bags_tr = [bag(x["target"]) for x in train]
    for b in bags_tr:
        df[torch.tensor(sorted(set(b)), dtype=torch.long)] += 1
    idf = torch.log((1 + len(bags_tr)) / (1 + df)).to(dev)
    E_f = F.normalize(E.float(), dim=-1)
    opt = torch.optim.AdamW(ad.parameters(), lr=a.lr_bow, weight_decay=0.01)
    t0 = time.time()
    for ep in range(a.bow_epochs):
        perm = list(range(len(train)))
        random.shuffle(perm)
        tot = 0.0
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            cues = torch.stack([train[j]["cues"] for j in idx])
            soft = F.normalize(run_adapter(ad, cues, dev).float(), dim=-1)          # (B, 8, H)
            scores = torch.logsumexp(soft @ E_f.T / 0.05, dim=1)                   # (B, V)
            logp = F.log_softmax(scores, -1)
            loss = 0.0
            for r, j in enumerate(idx):
                ids = torch.tensor(sorted(set(bags_tr[j])), device=dev)
                w = idf[ids]
                loss = loss - (logp[r, ids] * w).sum() / w.sum().clamp_min(1e-6)
            loss = loss / len(idx)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        print(f"bow epoch {ep + 1}/{a.bow_epochs} loss {tot / len(train):.4f} ({time.time() - t0:.0f} s)", flush=True)
    save_adapter(out / "adapter_bow.pt", ad, {"stage": "bow"})
    # ── stage B: reconstruction through the frozen LM ──
    lm.gradient_checkpointing_enable()
    lm.train()   # checkpointing needs train mode; the model has no dropout
    ph_id = tok.convert_tokens_to_ids(PLACEHOLDER_TOKEN)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    def build(ex: dict) -> tuple[list[int], int]:
        user = sr_env_label(ex["env"], ex["n"]).lstrip("\n") + PLACEHOLDER_TOKEN * N_SLOTS + "\n" + GIST_ASK
        prompt = tok.apply_chat_template([{"role": "system", "content": GIST_SYS}, {"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(ex["target"], add_special_tokens=False)["input_ids"][: a.max_target_tokens] + [im_end]
        return p_ids + t_ids, len(p_ids)

    def step(batch: list[dict]) -> tuple[torch.Tensor, int, int]:
        seqs = [build(ex) for ex in batch]
        L = max(len(s) for s, _ in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long, device=dev)
        att = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        for i, (s, _) in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, device=dev); att[i, :len(s)] = 1
        soft = run_adapter(ad, torch.stack([ex["cues"] for ex in batch]), dev)       # (B, 8, H)
        emb = lm.get_input_embeddings()(ids)
        emb = emb.masked_scatter((ids == ph_id).unsqueeze(-1), soft.reshape(-1, H).to(emb.dtype))
        h = lm.model(input_ids=ids, inputs_embeds=emb, attention_mask=att, use_cache=False).last_hidden_state
        sel_h, sel_t = [], []
        for i, (s, n_p) in enumerate(seqs):
            sel_h.append(h[i, n_p - 1:len(s) - 1]); sel_t.append(ids[i, n_p:len(s)])
        logits = lm.lm_head(torch.cat(sel_h)).float()
        tgt = torch.cat(sel_t)
        loss = F.cross_entropy(logits, tgt)
        return loss, int((logits.argmax(-1) == tgt).sum()), int(tgt.numel())

    @torch.no_grad()
    def evaluate() -> dict:
        ad.eval()
        ls, c, n = [], 0, 0
        for i in range(0, len(val), a.batch):
            l, cc, nn_ = step(val[i:i + a.batch]); ls.append(float(l)); c += cc; n += nn_
        ad.train()
        return {"val_loss": round(sum(ls) / len(ls), 4), "val_token_acc": round(c / max(n, 1), 4)}

    m0 = evaluate()
    print("after bow warm start:", json.dumps(m0), flush=True)
    opt = torch.optim.AdamW(ad.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * math.ceil(len(train) / a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(st, total) / max(total, 1))))
    best, k, t0 = m0["val_loss"], 0, time.time()
    save_adapter(out / "adapter.pt", ad, {"stage": "bow", "metrics": m0})
    for ep in range(a.epochs):
        random.shuffle(train)
        for i in range(0, len(train), a.batch):
            loss, c, n = step(train[i:i + a.batch])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
            opt.step(); sched.step(); k += 1
            if k % 10 == 0:
                el = time.time() - t0
                print(f"ep {ep + 1} step {k}/{total} loss {float(loss):.4f} tok_acc {c / max(n, 1):.3f} {el / k:.2f} s/step eta {(total - k) * el / k / 60:.0f} min", flush=True)
            if k % a.eval_every == 0 or k == total:
                m = evaluate()
                print(f"val @ {k}: {json.dumps(m)}", flush=True)
                if m["val_loss"] < best:
                    best = m["val_loss"]
                    save_adapter(out / "adapter.pt", ad, {"stage": "recon", "step": k, "metrics": m})
                    (out / "metrics.json").write_text(json.dumps({"step": k, **m}, indent=1))
    print("done; best val loss", best, flush=True)


if __name__ == "__main__":
    main()
