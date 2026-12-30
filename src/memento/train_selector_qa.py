#!/usr/bin/env python3
"""Stage 2: alignment training through the frozen backbone (paper Sec. 5.4).

Each example: a session prefix (its visited environments, compressed into one memory block each by the trainable
compressor), the agent's system prompt (requirements), the memory section and a probing question; the frozen
Qwen3.8-27B must answer yes / no / unknown.  Loss = LM cross-entropy on the answer tokens only (+ a small Stage-1
relevance term so the attention stays grounded).  Gradients flow through the frozen LM into the adapter and the
compressor.  Run with LD_LIBRARY_PATH unset, one GPU:

  python -m memento.train_selector_qa --features $MEMENTO_WORK/features --init results/memento_train/stage1_full/compressor.pt \
      --out results/memento_train/stage2_full [--variant full|P|T|U] [--epochs 2] [--batch 16]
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
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memento.config import ANSWERS, BACKBONE, HF_HUB_CACHE, CompressorConfig, MementoConfig  # noqa: E402
from memento.encoders import load_session_features  # noqa: E402
from memento.selector import MementoCompressor, load_checkpoint, save_checkpoint  # noqa: E402
from memento.prompts import PLACEHOLDER_TOKEN, qa_system_prompt, qa_user_text, system_prompt  # noqa: E402
import zlib  # noqa: E402
from memento.train_selector import read_index, split_rows  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", HF_HUB_CACHE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")


class QAExamples(Dataset):
    """One item = (session prefix memory inputs, prompt text, answer)."""

    def __init__(self, rows: list[dict], variant: str, max_steps: int, max_envs: int, max_qa_per_prefix: int, seed: int):
        self.rows, self.variant, self.max_steps, self.max_envs = rows, variant, max_steps, max_envs
        self.items: list[tuple[int, dict]] = []
        rng = random.Random(seed)
        for i, r in enumerate(rows):
            qa_path = Path(r["cache_dir"]) / "qa.json"
            if not qa_path.exists():
                continue
            qas = json.loads(qa_path.read_text())
            by_prefix: dict[int, list[dict]] = {}
            for q in qas:
                by_prefix.setdefault(int(q["prefix_turn"]), []).append(q)
            for pt, lst in by_prefix.items():
                rng.shuffle(lst)
                # decision-relevant first: one requirement-level question per prefix when available, the rest mixed
                req = [q for q in lst if q.get("kind") == "requirement"]
                rest = [q for q in lst if q.get("kind") != "requirement"]
                picked = req[:1] + rest
                self.items += [(i, q) for q in picked[:max_qa_per_prefix]]
        self._cache: dict[int, dict] = {}

    def _feat(self, i: int) -> dict:
        if i not in self._cache:
            if len(self._cache) > 32:
                self._cache.clear()
            self._cache[i] = load_session_features(Path(self.rows[i]["cache_dir"]))
        return self._cache[i]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> dict:
        i, q = self.items[k]
        f = self._feat(i)
        meta = f["meta"]
        turns = torch.tensor(meta["turns"])
        keep = turns <= int(q["prefix_turn"])
        env_idx_all = f["env_idx"].long()
        envs = sorted(set(env_idx_all[keep].tolist()))[-self.max_envs:]
        groups = []
        for e in envs:
            idx = ((env_idx_all == e) & keep).nonzero().flatten()
            if idx.numel() > self.max_steps:
                idx = idx[-self.max_steps:]
            img, txt, txt_mask = f["img"][idx], f["txt"][idx], f["txt_mask"][idx]
            if self.variant == "T":
                img = torch.zeros_like(img)
                img_mask = torch.zeros(img.shape[:2], dtype=torch.bool)
            else:
                img_mask = torch.ones(img.shape[:2], dtype=torch.bool)
            groups.append({"tokens": torch.cat([img, txt], 1), "mask": torch.cat([img_mask, txt_mask], 1),
                           "step_idx": f["step_idx"][idx].long(), "env_idx": env_idx_all[idx], "labels": f["label"][idx].long()})
        if self.variant == "U":  # one group with every step of the prefix
            idx = keep.nonzero().flatten()[-1024:]
            img = f["img"][idx]
            groups = [{"tokens": torch.cat([img, f["txt"][idx]], 1),
                       "mask": torch.cat([torch.ones(img.shape[:2], dtype=torch.bool), f["txt_mask"][idx]], 1),
                       "step_idx": torch.arange(idx.numel()), "env_idx": env_idx_all[idx], "labels": f["label"][idx].long()}]
        pref = f["pref_raw"] if self.variant == "P" else f["pref_kw"]
        env_labels = ["All environments"] if self.variant == "U" else [meta["env_order"][e] for e in envs]
        return {"groups": groups, "pref": pref, "env_labels": env_labels,
                "requirements": None, "instance_id": meta["instance_id"], "question": q["question"], "answer": q["answer"],
                "n_envs_pool": len(meta["env_order"]), "kind": q.get("kind", "")}


def collate_groups(batch: list[dict]) -> dict:
    """Pad every env group of every example into one tensor batch for the compressor."""
    groups = [g for b in batch for g in b["groups"]]
    owner = torch.tensor([bi for bi, b in enumerate(batch) for _ in b["groups"]])
    G = len(groups)
    S = max(g["tokens"].shape[0] for g in groups)
    K, H = groups[0]["tokens"].shape[1:]
    P = max(b["pref"].shape[0] for b in batch)
    tokens = torch.zeros(G, S, K, H, dtype=torch.float16)
    mask = torch.zeros(G, S, K, dtype=torch.bool)
    step_valid = torch.zeros(G, S, dtype=torch.bool)
    step_idx = torch.zeros(G, S, dtype=torch.long)
    env_idx = torch.zeros(G, S, dtype=torch.long)
    labels = torch.zeros(G, S, dtype=torch.long)
    pref = torch.zeros(G, P, H, dtype=torch.float16)
    pref_mask = torch.zeros(G, P, dtype=torch.bool)
    for gi, g in enumerate(groups):
        n = g["tokens"].shape[0]
        tokens[gi, :n], mask[gi, :n], step_valid[gi, :n] = g["tokens"], g["mask"], True
        step_idx[gi, :n], env_idx[gi, :n], labels[gi, :n] = g["step_idx"], g["env_idx"], g["labels"]
        p = batch[owner[gi]]["pref"]
        pref[gi, :p.shape[0]], pref_mask[gi, :p.shape[0]] = p, True
    return {"step_tokens": tokens, "step_mask": mask, "step_valid": step_valid, "step_idx": step_idx, "env_idx": env_idx,
            "labels": labels, "pref_tokens": pref, "pref_mask": pref_mask, "owner": owner, "examples": batch}


class Stage2Trainer:
    def __init__(self, a, cfg: MementoConfig, comp_cfg: CompressorConfig, instances: dict[str, dict]):
        from transformers import AutoTokenizer
        from memento.backbones import lm_class, prepare_tokenizer, spec
        self.spec = spec()
        self.a, self.cfg, self.instances = a, cfg, instances
        self.device = torch.device("cuda")
        self.tok = prepare_tokenizer(AutoTokenizer.from_pretrained(BACKBONE))
        self.ph_id = self.tok.convert_tokens_to_ids(PLACEHOLDER_TOKEN)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        print("loading backbone …", flush=True)
        self.lm = lm_class().from_pretrained(BACKBONE, dtype=torch.bfloat16, attn_implementation="sdpa")
        self.lm.to(self.device)
        for p in self.lm.parameters():
            p.requires_grad_(False)
        if cfg.stage2.gradient_checkpointing:
            self.lm.gradient_checkpointing_enable()
            self.lm.train()   # checkpointing only runs in training mode; the model has no dropout
        else:
            self.lm.eval()
        self.embed = self.lm.get_input_embeddings()
        self.answer_ids = {ans: self.tok(ans, add_special_tokens=False)["input_ids"][0] for ans in ANSWERS}
        print("answer first-token ids", self.answer_ids, flush=True)
        self.comp_cfg = comp_cfg

    def build_text(self, ex: dict, with_answer: bool) -> tuple[list[int], int]:
        """Token ids of the full example and the number of prompt tokens (answer tokens follow)."""
        inst = self.instances[ex["instance_id"]]
        # alternate the agents' action-format system prompt and the neutral QA prompt (deterministic per example), so the
        # memory tokens stay readable under both the live-agent prompt and the probing prompt
        use_qa = zlib.crc32(f"{ex['instance_id']}|{ex['question']}|{ex['env_labels']}".encode()) % 2 == 0
        sys_text = qa_system_prompt(inst["requirements"]) if use_qa else system_prompt(inst["requirements"], int(inst.get("M", 9)) + 1)
        msgs = [{"role": "system", "content": sys_text},
                {"role": "user", "content": qa_user_text(ex["env_labels"], self.comp_cfg.tokens_per_env, ex["question"])}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        p_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        if not with_answer:
            return p_ids, len(p_ids)
        full = self.tok(prompt + ex["answer"], add_special_tokens=False)["input_ids"]
        assert full[: len(p_ids)] == p_ids, "tokenisation of the prompt changed when the answer was appended"
        return full, len(p_ids)

    def step(self, batch: dict, comp: MementoCompressor, lambda_rel: float, cw: torch.Tensor, train: bool = True) -> dict:
        b = {k: v.to(self.device, non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
        out = comp(b["step_tokens"], b["step_mask"], b["step_idx"], b["env_idx"], b["pref_tokens"], b["pref_mask"], b["step_valid"])
        memory = out["memory"].to(torch.bfloat16)                       # (G, M, H)
        owner = b["owner"]
        examples = batch["examples"]
        seqs, n_prompt = [], []
        for ex in examples:
            ids, n_p = self.build_text(ex, with_answer=True)
            seqs.append(ids); n_prompt.append(n_p)
        L = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long, device=self.device)
        attn = torch.zeros((len(seqs), L), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            input_ids[i, :len(s)] = torch.tensor(s, device=self.device)
            attn[i, :len(s)] = 1
        emb = self.embed(input_ids)
        # splice memory blocks (in env order) into the placeholder spans of their example
        ph = input_ids == self.ph_id
        for i in range(len(seqs)):   # groups are ordered by example, envs in visit order: same order as the placeholders
            n_ph = int(ph[i].sum())
            assert n_ph == int((owner == i).sum()) * memory.shape[1], (n_ph, int((owner == i).sum()), memory.shape)
        emb = emb.masked_scatter(ph.unsqueeze(-1), memory.reshape(-1, memory.shape[-1]))   # out-of-place: keeps the graph
        if self.spec.family == "qwen3_5":   # the paper's call (Qwen3.8 takes both)
            hidden = self.lm.model(input_ids=input_ids, inputs_embeds=emb, attention_mask=attn, use_cache=False).last_hidden_state
        else:                               # other backbones take exactly one of input_ids / inputs_embeds (text-only prompts here)
            hidden = self.lm.model(inputs_embeds=emb, attention_mask=attn, use_cache=False).last_hidden_state
        # answer positions: logits at position n_prompt-1+j predict answer token j
        losses, correct, preds = [], 0, []
        for i, s in enumerate(seqs):
            n_a = len(s) - n_prompt[i]
            pos = torch.arange(n_prompt[i] - 1, n_prompt[i] - 1 + n_a, device=self.device)
            logits = self.lm.lm_head(hidden[i, pos]).float()             # (n_a, V)
            if self.spec.logit_softcap:                                   # what the model's forward applies (Gemma)
                logits = self.spec.logit_softcap * torch.tanh(logits / self.spec.logit_softcap)
            tgt = input_ids[i, n_prompt[i]:n_prompt[i] + n_a]
            losses.append(F.cross_entropy(logits, tgt))
            cand = torch.stack([logits[0, self.answer_ids[x]] for x in ANSWERS])
            pred = ANSWERS[int(cand.argmax())]
            preds.append(pred)
            correct += int(pred == examples[i]["answer"])
        lm_loss = torch.stack(losses).mean()
        rel = comp.stage1_losses(out, b["labels"], b["step_valid"], cw, self.cfg.stage1.lambda_attn)
        loss = lm_loss + lambda_rel * rel["loss"]
        return {"loss": loss, "lm_loss": lm_loss.detach(), "rel_loss": rel["loss"].detach(), "correct": correct, "n": len(seqs),
                "preds": preds, "tokens": int(attn.sum())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default=None, help="Stage-1 compressor checkpoint (recommended)")
    p.add_argument("--data-dir", default=None, help="benchmark dir with the instances (default: data/train)")
    p.add_argument("--variant", default="full", choices=["full", "P", "T", "U"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-qa-per-prefix", type=int, default=None)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--max-val", type=int, default=400)
    p.add_argument("--limit", type=int, default=None, help="cap the number of training examples (smoke tests)")
    a = p.parse_args()

    from memento.config import REPO_ROOT
    from memento.data import load_instances
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # per-run switch: results/memento_train<TAG>/skip_stage2 -> no Stage-2 training; the Stage-1 compressor (same checkpoint
    # format) is used as the Stage-2 output, i.e. Stage-1 attention picks MeMento's key frames
    skip = out.parent / "skip_stage2"
    if skip.exists():
        import shutil
        if not a.init or not Path(a.init).exists():
            raise SystemExit(f"{skip} is set but there is no Stage-1 checkpoint (--init {a.init})")
        shutil.copyfile(a.init, out / "compressor.pt")
        (out / "SKIPPED_STAGE2.txt").write_text(f"Stage 2 skipped ({skip}); compressor.pt is a copy of {a.init}\n")
        print(f"stage 2 skipped ({skip}): {a.init} -> {out / 'compressor.pt'}", flush=True)
        return
    cfg = MementoConfig()
    s2 = cfg.stage2
    if a.epochs: s2.epochs = a.epochs
    # per-run override without touching the drivers: results/memento_train<TAG>/stage2_epochs (e.g. "1"; the paper used 2)
    override = Path(a.out).parent / "stage2_epochs"
    if not a.epochs and override.exists():
        s2.epochs = int(override.read_text().strip())
        print(f"stage-2 epochs from {override}: {s2.epochs}", flush=True)
    if a.batch: s2.batch_size = a.batch
    if a.lr: s2.lr = a.lr
    if a.max_qa_per_prefix: s2.max_qa_per_prefix = a.max_qa_per_prefix
    instances = load_instances(a.data_dir or REPO_ROOT / "data" / "train")
    rows = read_index(Path(a.features))
    train_rows, val_rows = split_rows(rows, a.val_fraction, a.seed)
    if a.init:
        comp_cfg, comp, extra = load_checkpoint(a.init)
        print(f"init from {a.init}: {extra.get('metrics', {})}", flush=True)
    else:
        comp_cfg = cfg.compressor
        comp_cfg.d_in = cfg.encoder.hidden
        comp_cfg.max_step_tokens = max(comp_cfg.max_step_tokens, cfg.encoder.tokens_per_step)
        comp = MementoCompressor(comp_cfg)
    comp_cfg.use_keywords, comp_cfg.use_images, comp_cfg.group_by_env = a.variant != "P", a.variant != "T", a.variant != "U"
    max_steps = 1024 if a.variant == "U" else comp_cfg.max_steps_per_env
    train_ds = QAExamples(train_rows, a.variant, max_steps, s2.max_envs_per_example, s2.max_qa_per_prefix, a.seed)
    val_ds = QAExamples(val_rows, a.variant, max_steps, s2.max_envs_per_example, s2.max_qa_per_prefix, a.seed + 1)
    if a.limit:
        train_ds.items = train_ds.items[: a.limit]
    val_ds.items = val_ds.items[: a.max_val]
    print(f"examples train/val {len(train_ds)}/{len(val_ds)} from {len(train_rows)}/{len(val_rows)} sessions", flush=True)
    device = torch.device("cuda")
    trainer = Stage2Trainer(a, cfg, comp_cfg, instances)
    comp.to(device).train()
    opt = torch.optim.AdamW(comp.parameters(), lr=s2.lr, weight_decay=s2.weight_decay)
    loader = DataLoader(train_ds, batch_size=s2.batch_size, shuffle=True, collate_fn=collate_groups, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=s2.batch_size, shuffle=False, collate_fn=collate_groups, num_workers=2)
    total = s2.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / s2.warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(st, total) / max(total, 1))))
    cw = torch.tensor(cfg.stage1.class_weights, device=device)
    status = {"run": out.name, "stage": 2, "state": "running", "variant": a.variant, "step": 0, "total_steps": total, "epoch": 0,
              "loss": None, "loss_history": [], "lr": s2.lr, "eta_min": None, "metrics": {}, "init": a.init,
              "config": cfg.to_dict(), "compressor": comp_cfg.to_dict(), "updated": datetime.datetime.utcnow().isoformat()}
    (out / "status.json").write_text(json.dumps(status, indent=1))
    cfg.save(out / "memento_config.json")

    def evaluate() -> dict:
        comp.eval()
        tot, corr, per = 0, 0, {x: [0, 0] for x in ANSWERS}
        conf = {x: {y: 0 for y in ANSWERS} for x in ANSWERS}
        with torch.no_grad():
            for vb in val_loader:
                r = trainer.step(vb, comp, 0.0, cw, train=False)
                tot += r["n"]; corr += r["correct"]
                for ex, pr in zip(vb["examples"], r["preds"]):
                    per[ex["answer"]][1] += 1; per[ex["answer"]][0] += int(pr == ex["answer"]); conf[ex["answer"]][pr] += 1
        comp.train()
        f1 = []
        for x in ANSWERS:
            tp = conf[x][x]; fp = sum(conf[y][x] for y in ANSWERS if y != x); fn = sum(conf[x][y] for y in ANSWERS if y != x)
            f1.append(2 * tp / max(2 * tp + fp + fn, 1))
        return {"qa_accuracy": round(corr / max(tot, 1), 4), "qa_macro_f1": round(sum(f1) / 3, 4),
                "per_answer_acc": {x: round(v[0] / max(v[1], 1), 3) for x, v in per.items()}, "n_val": tot, "confusion": conf}

    best, step, t0, seen_tokens = -1.0, 0, time.time(), 0
    for epoch in range(s2.epochs):
        for batch in loader:
            r = trainer.step(batch, comp, s2.lambda_relevance, cw)
            opt.zero_grad(set_to_none=True)
            r["loss"].backward()
            torch.nn.utils.clip_grad_norm_(comp.parameters(), s2.grad_clip)
            opt.step(); sched.step(); step += 1; seen_tokens += r["tokens"]
            if step % 5 == 0 or step == total:
                el = time.time() - t0
                status.update(step=step, epoch=epoch + 1, loss=round(float(r["loss"]), 4), lr=sched.get_last_lr()[0],
                              eta_min=round((total - step) * el / step / 60, 1), updated=datetime.datetime.utcnow().isoformat(),
                              tokens_per_s=round(seen_tokens / el, 1), batch_acc=round(r["correct"] / r["n"], 3))
                status["loss_history"].append([step, round(float(r["loss"]), 4), round(float(r["lm_loss"]), 4), round(float(r["rel_loss"]), 4)])
                (out / "status.json").write_text(json.dumps(status, indent=1))
                print(f"ep {epoch + 1} step {step}/{total} loss {float(r['loss']):.4f} lm {float(r['lm_loss']):.4f} rel {float(r['rel_loss']):.4f} "
                      f"acc {r['correct']}/{r['n']} {el / step:.1f} s/step eta {status['eta_min']} min", flush=True)
            if step % s2.eval_every == 0 or step == total:
                m = evaluate()
                status["metrics"] = {k: v for k, v in m.items() if k != "confusion"}
                print(f"val @ {step}: {json.dumps(status['metrics'])}", flush=True)
                score = m["qa_macro_f1"]
                if score > best:
                    best = score
                    save_checkpoint(out / "compressor.pt", comp, comp_cfg, {"step": step, "metrics": m, "variant": a.variant,
                                                                               "memento_config": cfg.to_dict()})
                    (out / "metrics.json").write_text(json.dumps(m, indent=1))
                save_checkpoint(out / "compressor_last.pt", comp, comp_cfg, {"step": step, "variant": a.variant})
                (out / "status.json").write_text(json.dumps(status, indent=1))
    status["state"] = "done"; status["updated"] = datetime.datetime.utcnow().isoformat()
    (out / "status.json").write_text(json.dumps(status, indent=1))
    print("done; best macro-F1", best, flush=True)


if __name__ == "__main__":
    main()
