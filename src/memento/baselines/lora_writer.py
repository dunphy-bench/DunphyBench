#!/usr/bin/env python3
"""Baseline: a TEXT record writer fine-tuned (LoRA) on the same oracle records the soft-record adapter is trained on.

Input  = exactly the house-reading prompt of the soft-record encoder (memento.integrate.encoder_messages: requirements, the
         house's observation lines, the Stage-1-attention key frames, the last map), rebuilt from the cached examples' key steps.
Target = the oracle record of that visit prefix as text, per requirement with its evidence note, then what was seen:
         "r01 confirmed (4 rooms on map); r02 excluded (kitchen 16 m² on map); r03 unchecked; ...; seen: kitchen, bedroom; fridge"
LoRA (rank 16) on the language model's attention and MLP projections; the frozen Qwen3.8-27B otherwise.  Same instance split as the
soft-record adapter (memento.adapter.split_sessions, seed 17, 10% validation).  The adapter is saved in PEFT format so vLLM can
serve it next to the base model (--enable-lora --lora-modules srwriter=<out>/lora).

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m memento.baselines.lora_writer --out results/memento_train/writer_lora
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
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memento.config import BACKBONE, HF_HUB_CACHE, REPO_ROOT, MEMENTO_WORK  # noqa: E402
from memento.integrate import encoder_messages  # noqa: E402
from memento.adapter import load_sessions, split_sessions  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", HF_HUB_CACHE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
WORD_FIX = (" ruled out", " excluded")
TIMING = bool(os.environ.get("WRITER_TIMING"))
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_items(sessions: list[dict], instances: dict, max_obs: int = 60) -> list[dict]:
    """One item per cached house-visit example: session dir, env, prefix n, key steps, target record text, oracle codes."""
    items = []
    for s in sessions:
        meta = s["meta"]
        for e in s["examples"]:
            items.append({"session_dir": meta["session_dir"], "instance_id": meta["instance_id"], "env": e["env"], "n": e["n"],
                          "key_steps": e["key_steps"], "target": e["record"].replace(*WORD_FIX), "verdict": e["verdict"]})
    return items


class PromptBuilder:
    def __init__(self, processor, instances: dict, max_obs: int = 60):
        from memento.data import load_session
        self.processor, self.instances, self.max_obs = processor, instances, max_obs
        self._load_session = load_session
        self._cache: dict[str, object] = {}

    def session(self, sd: str):
        if sd not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[sd] = self._load_session(sd, self.instances)
        return self._cache[sd]

    def messages(self, it: dict):
        sess = self.session(it["session_dir"])
        steps = sess.steps_by_env()[it["env"]][: it["n"]]
        n = len(steps)
        lo = max(0, n - self.max_obs)
        lines = [f"[step {i + 1}] {s.observation.strip() or '(no observation)'} (action: {s.action_text})" for i, s in enumerate(steps) if i >= lo]
        frames = [(i, Image.open(steps[i].ego_path).convert("RGB")) for i in it["key_steps"] if i < n and steps[i].ego_path]
        map_img = Image.open(steps[-1].map_path).convert("RGB") if steps[-1].map_path else None
        return encoder_messages(sess.instance["requirements"], it["env"], lines, frames, map_img)

    def encode(self, it: dict) -> dict:
        msgs, images = self.messages(it)
        prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = prompt + it["target"] + "<|im_end|>"
        enc = self.processor(text=[full], images=images or None, return_tensors="pt")
        p_enc = self.processor(text=[prompt], images=images or None, return_tensors="pt")
        n_prompt = p_enc["input_ids"].shape[1]
        assert torch.equal(enc["input_ids"][0, :n_prompt], p_enc["input_ids"][0]), "prompt tokenisation changed with the target appended"
        return {"input_ids": enc["input_ids"][0], "mm_token_type_ids": enc.get("mm_token_type_ids", None),
                "pixel_values": enc.get("pixel_values"), "image_grid_thw": enc.get("image_grid_thw"), "n_prompt": n_prompt}


def verdict_positions(tok, target: str, ids: torch.Tensor, n_prompt: int, req_ids: list[str]) -> list[tuple[int, int]]:
    """(absolute token position of the verdict word, oracle code) for teacher-forced verdict accuracy."""
    code_of = {"unchecked": 0, "confirmed": 1, "excluded": 2, "doubtful": 3}
    out = []
    enc = tok(target, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    for rid in req_ids:
        i = target.find(f"{rid} ")
        if i < 0:
            continue
        start = i + len(rid) + 1
        word = target[start:].split(" ")[0].rstrip(";")
        if word not in code_of:
            continue
        for ti, (s0, s1) in enumerate(offs):
            if s0 <= start < max(s1, s0 + 1) or (s0 == start - 1 and target[s0] == " "):
                out.append((n_prompt + ti, code_of[word]))
                break
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(MEMENTO_WORK / "readings"))
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "train"))
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--max-val", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=100, help="optimizer steps")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lora-layers", default="48-63", help="decoder layers (inclusive range) that get LoRA")
    p.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (not needed with top-layer LoRA)")
    a = p.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from memento.data import load_instances
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    instances = load_instances(a.data_dir)
    sessions = load_sessions(Path(a.data))
    tr_s, va_s = split_sessions(sessions, 0.1, a.seed)
    train, val = build_items(tr_s, instances), build_items(va_s, instances)
    random.Random(a.seed).shuffle(train); random.Random(a.seed + 1).shuffle(val)
    if a.limit:
        train = train[: a.limit]
    val = val[: a.max_val]
    print(f"items train {len(train)} val {len(val)}", flush=True)
    dev = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(BACKBONE)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    builder = PromptBuilder(processor, instances)
    print("loading backbone …", flush=True)
    lm = Qwen3_5ForConditionalGeneration.from_pretrained(BACKBONE, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
    for prm in lm.parameters():
        prm.requires_grad_(False)
    lo_l, hi_l = (int(x) for x in a.lora_layers.split("-"))
    layer_alt = "|".join(str(i) for i in range(lo_l, hi_l + 1))
    # LoRA only on the top layers: the frozen lower layers then build no autograd graph (inference-speed prefix), and the
    # top layers fit without gradient checkpointing (no forward recomputation)
    lcfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none",
                      target_modules=rf".*language_model\.layers\.({layer_alt})\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$")
    lm = get_peft_model(lm, lcfg)
    lm.print_trainable_parameters()
    if a.checkpointing:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.train()
    params = [prm for prm in lm.parameters() if prm.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / (a.micro_batch * a.accum))
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(st, total) / max(total, 1))))
    status = {"state": "running", "step": 0, "total_steps": total, "args": vars(a), "n_train": len(train), "n_val": len(val), "history": []}

    inner = lm.base_model.model                     # Qwen3_5ForConditionalGeneration with the LoRA layers injected
    v_ids = torch.tensor([tok(" " + w, add_special_tokens=False)["input_ids"][0] for w in ("unchecked", "confirmed", "excluded", "doubtful")], device=dev)

    def batch_forward(batch: dict, need_logits: bool = False):
        """Hidden states of the whole sequence, lm_head only on the target positions (a full-vocabulary logits tensor over 4k-token
        prompts would be ~10 GB per step)."""
        encs, items = batch["encs"], batch["items"]
        L = max(e["input_ids"].shape[0] for e in encs)
        ids = torch.full((len(encs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(encs), L), dtype=torch.long)
        mm = torch.zeros((len(encs), L), dtype=torch.long)
        pv, grids = [], []
        for i, e in enumerate(encs):
            n = e["input_ids"].shape[0]
            ids[i, :n] = e["input_ids"]; att[i, :n] = 1
            if e["mm_token_type_ids"] is not None:
                mm[i, :n] = e["mm_token_type_ids"][0]
            if e["pixel_values"] is not None:
                pv.append(e["pixel_values"]); grids.append(e["image_grid_thw"])
        kw = {}
        if pv:
            kw = {"pixel_values": torch.cat(pv, 0).to(dev, torch.bfloat16), "image_grid_thw": torch.cat(grids, 0).to(dev), "mm_token_type_ids": mm.to(dev)}
        ids_d = ids.to(dev)
        h = inner.model(input_ids=ids_d, attention_mask=att.to(dev), use_cache=False, **kw).last_hidden_state
        sel_h, sel_t, spans = [], [], []
        for i, e in enumerate(encs):
            n, n_p = e["input_ids"].shape[0], e["n_prompt"]
            spans.append((sum(x.shape[0] for x in sel_t), n_p))
            sel_h.append(h[i, n_p - 1:n - 1]); sel_t.append(ids_d[i, n_p:n])
        logits = inner.lm_head(torch.cat(sel_h)).float()
        tgt = torch.cat(sel_t)
        loss = F.cross_entropy(logits, tgt)
        res = {"loss": loss, "tokens": int(att.sum())}
        if need_logits:
            corr = tot = 0
            for i, (it, e) in enumerate(zip(items, encs)):
                off, n_p = spans[i]
                req_ids = [f"r{j + 1:02d}" for j in range(len(it["verdict"]))]
                for pos, code in verdict_positions(tok, it["target"], e["input_ids"], n_p, req_ids):
                    pred = int(logits[off + (pos - n_p), v_ids].argmax())   # row (pos - n_p) predicts the token at pos
                    corr += int(pred == code); tot += 1
            res["v_correct"], res["v_total"] = corr, tot
        return res

    class Items(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, k): return {"enc": builder.encode(self.items[k]), "item": self.items[k]}

    def collate(xs):
        return {"encs": [x["enc"] for x in xs], "items": [x["item"] for x in xs]}

    val_loader = torch.utils.data.DataLoader(Items(val), batch_size=a.micro_batch, shuffle=False, collate_fn=collate, num_workers=4)

    @torch.no_grad()
    def evaluate() -> dict:
        lm.eval()
        losses, corr, tot = [], 0, 0
        for vb in val_loader:
            r = batch_forward(vb, need_logits=True)
            losses.append(float(r["loss"])); corr += r["v_correct"]; tot += r["v_total"]
        lm.train()
        return {"val_loss": round(sum(losses) / max(len(losses), 1), 4), "val_verdict_acc_teacher_forced": round(corr / max(tot, 1), 4), "n_verdicts": tot}

    m0 = evaluate()
    print("before training:", json.dumps(m0), flush=True)
    status["metrics_before"] = m0
    step, t0, seen_tok, best = 0, time.time(), 0, -1.0
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(train)
        loader = torch.utils.data.DataLoader(Items(train), batch_size=a.micro_batch, shuffle=False, collate_fn=collate, num_workers=6,
                                             prefetch_factor=4, persistent_workers=False)
        micro = iter(loader)
        n_micro = len(loader)
        done_micro = 0
        while done_micro < n_micro:
            opt.zero_grad(set_to_none=True)
            loss_acc, k = 0.0, min(a.accum, n_micro - done_micro)
            for _ in range(k):
                t_a = time.time(); mb = next(micro); t_b = time.time()
                r = batch_forward(mb)
                if TIMING: torch.cuda.synchronize(); t_c = time.time()
                (r["loss"] / k).backward()
                if TIMING:
                    torch.cuda.synchronize(); t_d = time.time()
                    print(f"  timing: data {t_b - t_a:.2f}s fwd {t_c - t_b:.2f}s bwd {t_d - t_c:.2f}s tokens {r['tokens']}", flush=True)
                loss_acc += float(r["loss"].detach()) / k; seen_tok += r["tokens"]; done_micro += 1
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); step += 1
            if step % 5 == 0 or step == total:
                el = time.time() - t0
                print(f"ep {ep + 1} step {step}/{total} loss {loss_acc:.4f} {el / step:.1f} s/step {seen_tok / el:.0f} tok/s eta {(total - step) * el / step / 60:.0f} min "
                      f"mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB", flush=True)
                status.update(step=step, loss=round(loss_acc, 4), updated=datetime.datetime.now(datetime.timezone.utc).isoformat())
                status["history"].append([step, round(loss_acc, 4)])
                (out / "status.json").write_text(json.dumps(status, indent=1))
            if step % a.eval_every == 0 or step == total:
                m = evaluate()
                print(f"val @ {step}: {json.dumps(m)}", flush=True)
                status["metrics"] = m
                if m["val_verdict_acc_teacher_forced"] > best:
                    best = m["val_verdict_acc_teacher_forced"]
                    lm.save_pretrained(str(out / "lora"))
                    (out / "metrics.json").write_text(json.dumps({"step": step, **m}, indent=1))
                (out / "status.json").write_text(json.dumps(status, indent=1))
    status["state"] = "done"
    (out / "status.json").write_text(json.dumps(status, indent=1))
    print("done; best teacher-forced verdict acc", best, flush=True)


if __name__ == "__main__":
    main()
