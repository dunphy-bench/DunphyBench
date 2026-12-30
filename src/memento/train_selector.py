#!/usr/bin/env python3
"""Stage 1: preference-guided compression training (paper Sec. 5.4).

Each training example is one environment group of a session: its cached step tokens, the session's preference
tokens and the 4-class step labels.  Loss = weighted CE of the relevance head + lambda * CE between the step-level
cross-attention mass and the normalised evidence (positive / negative) labels.  Validation reports the head's
macro-F1 and, for the attention, average precision / precision@5 of evidence steps against a recency baseline.

  python -m memento.train_selector --features $MEMENTO_WORK/features --out results/memento_train/stage1_full \
      [--variant full|P|T|U] [--epochs 8] [--batch 64]
Writes <out>/status.json (progress), <out>/compressor.pt (best validation), <out>/metrics.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memento.config import LABEL_CLASSES, CompressorConfig, MementoConfig, Stage1Config  # noqa: E402
from memento.encoders import load_session_features  # noqa: E402
from memento.selector import MementoCompressor, save_checkpoint  # noqa: E402


def read_index(features_root: Path) -> list[dict]:
    rows, seen = [], set()
    for line in (features_root / "index.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r["session_dir"] in seen or not (Path(r["cache_dir"]) / "meta.json").exists():
            continue
        seen.add(r["session_dir"])
        rows.append(r)
    return rows


def split_rows(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    ids = sorted({r["instance_id"] for r in rows})
    random.Random(seed).shuffle(ids)
    val = set(ids[: max(1, int(round(len(ids) * val_fraction)))])
    return [r for r in rows if r["instance_id"] not in val], [r for r in rows if r["instance_id"] in val]


class EnvGroups(Dataset):
    """Every (session, environment) group; features are memory-mapped lazily per session."""

    def __init__(self, rows: list[dict], variant: str, max_steps: int):
        self.variant, self.max_steps = variant, max_steps
        self.items: list[tuple[int, int]] = []     # (row index, env index)
        self.rows = rows
        self._cache: dict[int, dict] = {}
        for i, r in enumerate(rows):
            n_envs = int(r.get("n_envs") or 1)
            if variant == "U":
                self.items.append((i, -1))
            else:
                self.items += [(i, e) for e in range(n_envs)]

    def _feat(self, i: int) -> dict:
        if i not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[i] = load_session_features(Path(self.rows[i]["cache_dir"]))
        return self._cache[i]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k: int) -> dict:
        i, e = self.items[k]
        f = self._feat(i)
        sel = torch.ones_like(f["env_idx"], dtype=torch.bool) if e < 0 else (f["env_idx"] == e)
        idx = sel.nonzero().flatten()
        if idx.numel() > self.max_steps:   # keep the most recent steps of a long group
            idx = idx[-self.max_steps:]
        img, txt, txt_mask = f["img"][idx], f["txt"][idx], f["txt_mask"][idx]
        if self.variant == "T":
            img = torch.zeros_like(img)
            img_mask = torch.zeros(img.shape[:2], dtype=torch.bool)
        else:
            img_mask = torch.ones(img.shape[:2], dtype=torch.bool)
        tokens = torch.cat([img, txt], dim=1)
        mask = torch.cat([img_mask, txt_mask], dim=1)
        pref = f["pref_raw"] if self.variant == "P" else f["pref_kw"]
        return {"tokens": tokens, "mask": mask, "step_idx": f["step_idx"][idx].long() if e >= 0 else torch.arange(idx.numel()),
                "env_idx": f["env_idx"][idx].long(), "labels": f["label"][idx].long(), "pref": pref}


def collate(batch: list[dict]) -> dict:
    B = len(batch)
    S = max(b["tokens"].shape[0] for b in batch)
    K, H = batch[0]["tokens"].shape[1:]
    P = max(b["pref"].shape[0] for b in batch)
    tokens = torch.zeros(B, S, K, H, dtype=torch.float16)
    mask = torch.zeros(B, S, K, dtype=torch.bool)
    step_valid = torch.zeros(B, S, dtype=torch.bool)
    step_idx = torch.zeros(B, S, dtype=torch.long)
    env_idx = torch.zeros(B, S, dtype=torch.long)
    labels = torch.zeros(B, S, dtype=torch.long)
    pref = torch.zeros(B, P, H, dtype=torch.float16)
    pref_mask = torch.zeros(B, P, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["tokens"].shape[0]
        tokens[i, :n], mask[i, :n], step_valid[i, :n] = b["tokens"], b["mask"], True
        step_idx[i, :n], env_idx[i, :n], labels[i, :n] = b["step_idx"], b["env_idx"], b["labels"]
        p = b["pref"].shape[0]
        pref[i, :p], pref_mask[i, :p] = b["pref"], True
    return {"step_tokens": tokens, "step_mask": mask, "step_valid": step_valid, "step_idx": step_idx,
            "env_idx": env_idx, "labels": labels, "pref_tokens": pref, "pref_mask": pref_mask}


def average_precision(scores: torch.Tensor, targets: torch.Tensor) -> float | None:
    if targets.sum() == 0:
        return None
    order = scores.argsort(descending=True)
    t = targets[order].float()
    hits = t.cumsum(0)
    prec = hits / torch.arange(1, t.numel() + 1)
    return float((prec * t).sum() / t.sum())


@torch.no_grad()
def evaluate(model: MementoCompressor, loader: DataLoader, device) -> dict:
    model.eval()
    conf = torch.zeros(len(LABEL_CLASSES), len(LABEL_CLASSES), dtype=torch.long)
    ap_attn, ap_recency, ap_random, p5_attn, p5_recency = [], [], [], [], []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        out = model(b["step_tokens"], b["step_mask"], b["step_idx"], b["env_idx"], b["pref_tokens"], b["pref_mask"], b["step_valid"])
        pred = out["logits"].argmax(-1)
        v = b["step_valid"]
        for t, p_ in zip(b["labels"][v].tolist(), pred[v].tolist()):
            conf[t, p_] += 1
        for i in range(v.shape[0]):
            n = int(v[i].sum())
            if n < 2:
                continue
            target = (b["labels"][i, :n] >= 2).cpu()
            if target.sum() == 0:
                continue
            attn = out["attn"][i, :n].float().cpu()
            recency = torch.arange(n).float()
            rnd = torch.rand(n)
            ap_attn.append(average_precision(attn, target)); ap_recency.append(average_precision(recency, target))
            ap_random.append(average_precision(rnd, target))
            k = min(5, n)
            p5_attn.append(float(target[attn.topk(k).indices].float().mean()))
            p5_recency.append(float(target[recency.topk(k).indices].float().mean()))
    f1s = []
    for c in range(len(LABEL_CLASSES)):
        tp, fp, fn = conf[c, c].item(), conf[:, c].sum().item() - conf[c, c].item(), conf[c].sum().item() - conf[c, c].item()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    model.train()
    return {"macro_f1": round(sum(f1s) / len(f1s), 4), "f1_per_class": dict(zip(LABEL_CLASSES, [round(x, 4) for x in f1s])),
            "accuracy": round(conf.diag().sum().item() / max(conf.sum().item(), 1), 4),
            "confusion": conf.tolist(), "n_steps": int(conf.sum()),
            "attn_ap": mean(ap_attn), "recency_ap": mean(ap_recency), "random_ap": mean(ap_random),
            "attn_p5": mean(p5_attn), "recency_p5": mean(p5_recency), "n_groups_with_evidence": len(ap_attn)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variant", default="full", choices=["full", "P", "T", "U"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--tokens-per-env", type=int, default=None)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = MementoConfig()
    s1: Stage1Config = cfg.stage1
    if a.epochs: s1.epochs = a.epochs
    if a.batch: s1.batch_envs = a.batch
    if a.lr: s1.lr = a.lr
    s1.seed, s1.val_fraction = a.seed, a.val_fraction
    comp: CompressorConfig = cfg.compressor
    comp.d_in = cfg.encoder.hidden
    comp.max_step_tokens = max(comp.max_step_tokens, cfg.encoder.tokens_per_step)
    comp.use_keywords, comp.use_images, comp.group_by_env = a.variant != "P", a.variant != "T", a.variant != "U"
    if a.tokens_per_env:
        comp.tokens_per_env = a.tokens_per_env
    if a.variant == "U":
        comp.tokens_per_env = comp.tokens_per_env * 4   # one block for the whole session, 4x an env block
        comp.max_steps_per_env = 1024
    rows = read_index(Path(a.features))
    train_rows, val_rows = split_rows(rows, s1.val_fraction, s1.seed)
    max_steps = 1024 if a.variant == "U" else comp.max_steps_per_env
    train_ds, val_ds = EnvGroups(train_rows, a.variant, max_steps), EnvGroups(val_rows, a.variant, max_steps)
    print(f"sessions train/val {len(train_rows)}/{len(val_rows)}; groups {len(train_ds)}/{len(val_ds)}", flush=True)
    torch.manual_seed(s1.seed)
    device = torch.device(a.device)
    # adapter scale from the embedding table statistics (mean row norm) if available
    try:
        from memento.backbone import Backbone
        bb = Backbone(device="cpu", load_vision=False)
        comp.adapter_norm_target = bb.embed_row_norm
        # the backbone's embedding width (EncoderConfig's default is Qwen3.8-27B's 5120); saved with the checkpoint
        comp.d_in = cfg.encoder.hidden = bb.hidden
    except Exception as exc:  # the trainer still works without it
        print("adapter scale: using default (", exc, ")")
    model = MementoCompressor(comp).to(device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=s1.lr, weight_decay=s1.weight_decay)
    loader = DataLoader(train_ds, batch_size=s1.batch_envs, shuffle=True, collate_fn=collate, num_workers=4, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=s1.batch_envs, shuffle=False, collate_fn=collate, num_workers=2)
    total = s1.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(st, total) / max(total, 1))))
    cw = torch.tensor(s1.class_weights, device=device)
    status = {"run": out.name, "stage": 1, "state": "running", "variant": a.variant, "step": 0, "total_steps": total, "epoch": 0,
              "loss": None, "loss_history": [], "lr": s1.lr, "eta_min": None, "metrics": {}, "n_params": n_params,
              "config": cfg.to_dict(), "updated": datetime.datetime.utcnow().isoformat()}
    (out / "status.json").write_text(json.dumps(status, indent=1))
    cfg.save(out / "memento_config.json")
    best, step, t0 = -1.0, 0, time.time()
    for epoch in range(s1.epochs):
        for batch in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            outp = model(b["step_tokens"], b["step_mask"], b["step_idx"], b["env_idx"], b["pref_tokens"], b["pref_mask"], b["step_valid"])
            losses = model.stage1_losses(outp, b["labels"], b["step_valid"], cw, s1.lambda_attn)
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), s1.grad_clip)
            opt.step(); sched.step(); step += 1
            if step % 10 == 0 or step == total:
                el = time.time() - t0
                status.update(step=step, epoch=epoch + 1, loss=round(float(losses["loss"]), 4), lr=sched.get_last_lr()[0],
                              eta_min=round((total - step) * el / step / 60, 1), updated=datetime.datetime.utcnow().isoformat())
                status["loss_history"].append([step, round(float(losses["loss"]), 4), round(float(losses["loss_ce"]), 4), round(float(losses["loss_attn"]), 4)])
                (out / "status.json").write_text(json.dumps(status, indent=1))
                print(f"ep {epoch + 1} step {step}/{total} loss {float(losses['loss']):.4f} ce {float(losses['loss_ce']):.4f} attn {float(losses['loss_attn']):.4f} eta {status['eta_min']} min", flush=True)
        metrics = evaluate(model, val_loader, device)
        status["metrics"] = {k: v for k, v in metrics.items() if k != "confusion"}
        print(f"epoch {epoch + 1} val: {json.dumps(status['metrics'])}", flush=True)
        score = (metrics["attn_ap"] or 0) + metrics["macro_f1"]
        if score > best:
            best = score
            save_checkpoint(out / "compressor.pt", model, comp, {"epoch": epoch + 1, "metrics": metrics, "variant": a.variant,
                                                                  "memento_config": cfg.to_dict()})
            (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        (out / "status.json").write_text(json.dumps(status, indent=1))
    status["state"] = "done"
    status["updated"] = datetime.datetime.utcnow().isoformat()
    (out / "status.json").write_text(json.dumps(status, indent=1))
    print("done; best score", best, flush=True)


if __name__ == "__main__":
    main()
