#!/usr/bin/env python3
"""Reader-free MeMento, step 2: a preference-conditioned multimodal compressor that replaces the LM reader + adapter.

One query per requirement (its text embedding) cross-attends over the house visit's evidence tokens - the observation lines
(frozen input embeddings), the vision tower's tokens of the key frames and of the last map (memento.baselines.student_data) - after two
self-attention layers over the evidence; a verdict head per requirement gives p(unchecked, confirmed, excluded, doubtful), and
the memory token is sum_c p_c * E[verdict word c], exactly the evaluated adapter's output form.  No language-model pass.
Loss = CE on the oracle verdicts + lambda_kd * KL(teacher || student) with the teacher = the evaluated adapter on the reader's
probe states.  Calibration: per-class logit biases chosen on held-out training sessions (decision rule accuracy, excluded recall
>= 0.7), as in memento.train_adapter; reported on the validation sessions next to the reader-based adapter.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src python -m memento.baselines.student --out results/student/v1
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memento.config import MEMENTO_WORK  # noqa: E402
from memento.train_adapter import decision_acc, f1s  # noqa: E402

TEXT, EGO, MAP = 0, 1, 2


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.nq, self.nk = nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ns = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.nf = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_pad: torch.Tensor) -> torch.Tensor:
        k = self.nk(kv)
        q = q + self.cross(self.nq(q), k, k, key_padding_mask=kv_pad, need_weights=False)[0]
        s = self.ns(q)
        q = q + self.self_attn(s, s, s, need_weights=False)[0]
        return q + self.ff(self.nf(q))


class StudentReader(nn.Module):
    def __init__(self, hidden: int = 5120, d: int = 1024, depth: int = 6, enc_layers: int = 2, heads: int = 8, dropout: float = 0.1,
                 use: str = "text,ego,map"):
        super().__init__()
        self.cfg = {"hidden": hidden, "d": d, "depth": depth, "enc_layers": enc_layers, "heads": heads, "dropout": dropout, "use": use}
        self.use = set(use.split(","))
        self.norm_in = nn.LayerNorm(hidden)
        self.proj_in = nn.Linear(hidden, d)
        self.kind_emb = nn.Embedding(3, d)
        self.step_emb = nn.Embedding(64, d)
        self.slot_emb = nn.Embedding(8, d)
        self.row_emb = nn.Embedding(16, d)
        self.col_emb = nn.Embedding(24, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.req_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, d))
        self.req_slot = nn.Embedding(12, d)
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))
        self.register_buffer("verdict_bias", torch.zeros(4))
        self.n_cue_layers = 4
        self.cue_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, self.n_cue_layers * hidden))
        self.vlog_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))
        self.last_q = None

    def forward(self, x, pad, kind, step, slot, row, col, req, req_pad):
        h = self.proj_in(self.norm_in(x.float())) + self.kind_emb(kind) + self.step_emb(step.clamp(0, 63)) + self.slot_emb(slot.clamp(0, 7)) + \
            self.row_emb(row.clamp(0, 15)) + self.col_emb(col.clamp(0, 23))
        h = self.enc(h, src_key_padding_mask=pad)
        q = self.req_proj(req.float()) + self.req_slot.weight[: req.shape[1]].unsqueeze(0)
        for b in self.blocks:
            q = b(q, h, pad)
        self.last_q = q
        return self.head(q)                                                            # (B, R, 4)

    def distill_preds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicted reader probe states (B, R, 4, H) and pass-2 verdict logits (B, R, 4) for the last forward."""
        q = self.last_q
        return self.cue_head(q).reshape(q.shape[0], q.shape[1], self.n_cue_layers, -1), self.vlog_head(q)


class Batcher:
    def __init__(self, files: list[Path], embed: torch.Tensor, dev, use: set[str], max_text: int, readings: Path | None = None):
        self.embed, self.dev, self.use, self.max_text = embed, dev, use, max_text
        self.items = []   # (file index, example index)
        self.data = []
        self.cues = []    # per file: [(R+1, 4, H) reader probe states, (R, 4) pass-2 logits] per example (same order as the student data)
        for fi, f in enumerate(files):
            d = torch.load(f, weights_only=False, map_location="cpu", mmap=True)
            self.data.append(d)
            if readings is not None:
                sr = torch.load(readings / f.name, weights_only=False, map_location="cpu")
                assert [(e["env"], e["n"]) for e in sr["examples"]] == [(e["env"], e["n"]) for e in d["examples"]], f.name
                self.cues.append([(e["cues"], e["vlogits2"]) for e in sr["examples"]])
            for ei in range(len(d["examples"])):
                self.items.append((fi, ei))

    def req_embeddings(self, d: dict) -> torch.Tensor:
        return torch.stack([self.embed[torch.tensor(ids, device=self.dev)].float().mean(0) for ids in d["meta"]["req_text_ids"]])

    def batch(self, idx: list[int]):
        exs, reqs = [], []
        for i in idx:
            fi, ei = self.items[i]
            exs.append(self.data[fi]["examples"][ei]); reqs.append(self.req_embeddings(self.data[fi]))
        parts = []
        for e in exs:
            seg_x, seg = [], {k: [] for k in ("kind", "step", "slot", "row", "col")}
            if "text" in self.use and e["text_ids"].numel():
                ids = e["text_ids"][-self.max_text:].long().to(self.dev)
                seg_x.append(self.embed[ids]); n = ids.numel()
                seg["kind"].append(torch.full((n,), TEXT)); seg["step"].append(e["text_step"][-self.max_text:].long())
                for k in ("slot", "row", "col"):
                    seg[k].append(torch.zeros(n, dtype=torch.long))
            if "ego" in self.use and e["ego"].shape[0]:
                n = e["ego"].shape[0]
                seg_x.append(e["ego"].to(self.dev))
                ks = e["key_steps"]
                seg["kind"].append(torch.full((n,), EGO)); seg["step"].append(torch.tensor([ks[int(j)] + 1 for j in e["ego_slot"].tolist()]))
                seg["slot"].append(e["ego_slot"].long()); seg["row"].append(e["ego_row"].long()); seg["col"].append(e["ego_col"].long())
            if "map" in self.use:
                n = e["map"].shape[0]
                rr, cc = e["map_hw"]
                seg_x.append(e["map"].to(self.dev))
                seg["kind"].append(torch.full((n,), MAP)); seg["step"].append(torch.full((n,), min(e["n"], 63)))
                seg["slot"].append(torch.full((n,), 7)); seg["row"].append(torch.arange(rr).repeat_interleave(cc)); seg["col"].append(torch.arange(cc).repeat(rr))
            parts.append((torch.cat(seg_x).to(torch.bfloat16), {k: torch.cat(v) for k, v in seg.items()}))
        P = max(p[0].shape[0] for p in parts)
        B, H = len(parts), parts[0][0].shape[1]
        x = torch.zeros(B, P, H, dtype=torch.bfloat16, device=self.dev)
        pad = torch.ones(B, P, dtype=torch.bool, device=self.dev)
        tags = {k: torch.zeros(B, P, dtype=torch.long) for k in ("kind", "step", "slot", "row", "col")}
        for i, (xi, ti) in enumerate(parts):
            n = xi.shape[0]
            x[i, :n] = xi; pad[i, :n] = False
            for k in tags:
                tags[k][i, :n] = ti[k]
        R = max(r.shape[0] for r in reqs)
        req = torch.zeros(B, R, H, device=self.dev); req_pad = torch.ones(B, R, dtype=torch.bool, device=self.dev)
        codes = torch.full((B, R), -100, dtype=torch.long); teacher = torch.zeros(B, R, 4)
        for i, (r, e) in enumerate(zip(reqs, exs)):
            req[i, : r.shape[0]] = r; req_pad[i, : r.shape[0]] = False
            codes[i, : e["verdict"].shape[0]] = e["verdict"]; teacher[i, : e["teacher"].shape[0]] = e["teacher"]
        out = {"x": x, "pad": pad, **{k: v.to(self.dev) for k, v in tags.items()}, "req": req, "req_pad": req_pad,
               "codes": codes.to(self.dev), "teacher": teacher.to(self.dev)}
        if self.cues:
            cues = torch.zeros(B, R, 4, H, dtype=torch.float16); vl = torch.zeros(B, R, 4)
            for k, i in enumerate(idx):
                fi, ei = self.items[i]
                c, v = self.cues[fi][ei]
                cues[k, : v.shape[0]] = c[: v.shape[0]]; vl[k, : v.shape[0]] = v
            out["cues"], out["vlog2"] = cues.to(self.dev), vl.to(self.dev)
        return out


@torch.no_grad()
def predict(model: StudentReader, bt: Batcher, idx: list[int], bs: int) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        b = bt.batch(idx[i:i + bs])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(b["x"], b["pad"], b["kind"], b["step"], b["slot"], b["row"], b["col"], b["req"], b["req_pad"])
        out += [lg[j, : int((~b["req_pad"][j]).sum())].float().cpu() for j in range(lg.shape[0])]
    return out


def as_sessions(bt: Batcher, idx: list[int]):
    """train_adapter.decision_acc wants sessions with examples + (session, example) ids."""
    fis = sorted({bt.items[i][0] for i in idx})
    pos = {fi: k for k, fi in enumerate(fis)}
    sessions = [bt.data[fi] for fi in fis]
    ids = [(pos[bt.items[i][0]], bt.items[i][1]) for i in idx]
    return sessions, ids


def scores(bt: Batcher, idx: list[int], logits: list[torch.Tensor], bias: torch.Tensor) -> dict:
    R = max(l.shape[0] for l in logits)
    pred = torch.full((len(idx), R), 0, dtype=torch.long); y = torch.full((len(idx), R), -1, dtype=torch.long)
    for k, (i, l) in enumerate(zip(idx, logits)):
        fi, ei = bt.items[i]
        pred[k, : l.shape[0]] = (l + bias).argmax(-1); y[k, : l.shape[0]] = bt.data[fi]["examples"][ei]["verdict"]
    m = y >= 0
    sessions, ids = as_sessions(bt, idx)
    dacc, n = decision_acc(sessions, ids, pred)
    return {"verdict_acc": round(float((pred[m] == y[m]).float().mean()), 4), "decision_acc": round(dacc, 4), "n_sessions": n,
            "f1": f1s(pred[m], y[m])}


def calibrate(bt: Batcher, idx: list[int], logits: list[torch.Tensor], min_exc: float) -> tuple[torch.Tensor, float]:
    best = (scores(bt, idx, logits, torch.zeros(4))["decision_acc"], torch.zeros(4))
    y = torch.cat([bt.data[bt.items[i][0]]["examples"][bt.items[i][1]]["verdict"] for i in idx])
    L = torch.cat(logits)
    for bc, bx, bd in itertools.product([-1.0, -0.5, 0.0, 0.5, 1.0], [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5], [-1.0, 0.0, 1.0, 2.0]):
        b = torch.tensor([0.0, bc, bx, bd])
        if float(((L + b).argmax(-1)[y == 2] == 2).float().mean()) < min_exc:
            continue
        acc = scores(bt, idx, logits, b)["decision_acc"]
        if acc > best[0] + 1e-9:
            best = (acc, b)
    return best[1], best[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(MEMENTO_WORK / "student"))
    p.add_argument("--out", required=True)
    p.add_argument("--use", default="text,ego,map")
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--enc-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lambda-kd", type=float, default=1.0)
    p.add_argument("--lambda-cue", type=float, default=0.0, help="v2: distil the reader's probe states (1 - cos, 4 layers)")
    p.add_argument("--lambda-vlog", type=float, default=0.0, help="v2: distil the reader's pass-2 verdict logits (MSE)")
    p.add_argument("--readings", default=str(MEMENTO_WORK / "readings"))
    p.add_argument("--max-text", type=int, default=2048)
    p.add_argument("--calib-frac", type=float, default=0.15)
    p.add_argument("--min-excluded-recall", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    from memento.backbone import Backbone
    from memento.adapter import split_sessions
    bb = Backbone(device=dev, load_vision=False)
    embed = bb.embed.weight.detach()
    files = sorted(Path(a.data).glob("*.pt"))
    bt = Batcher(files, embed, dev, set(a.use.split(",")), a.max_text,
                 Path(a.readings) if (a.lambda_cue > 0 or a.lambda_vlog > 0) else None)
    # the adapter's instance split (10% val, seed 17); calibration sessions held out from the training part
    sess = [{"meta": d["meta"], "fi": fi} for fi, d in enumerate(bt.data)]
    tr_s, va_s = split_sessions(sess, 0.1, a.seed)
    rng = random.Random(a.seed)
    tr_ids = sorted({s["meta"]["instance_id"] for s in tr_s}); rng.shuffle(tr_ids)
    cal_inst = set(tr_ids[: int(len(tr_ids) * a.calib_frac)])
    fi_split = {s["fi"]: "val" for s in va_s} | {s["fi"]: ("cal" if s["meta"]["instance_id"] in cal_inst else "train") for s in tr_s}
    split = {k: [i for i, (fi, _) in enumerate(bt.items) if fi_split[fi] == k] for k in ("train", "cal", "val")}
    print({k: len(v) for k, v in split.items()}, "examples", flush=True)
    model = StudentReader(embed.shape[1], a.d, a.depth, a.enc_layers, dropout=a.dropout, use=a.use).to(dev)
    print(f"student: {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M params, inputs {a.use}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps = a.epochs * math.ceil(len(split["train"]) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        model.train()
        order = split["train"][:]; rng.shuffle(order)
        for i in range(0, len(order), a.batch):
            b = bt.batch(order[i:i + a.batch])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(b["x"], b["pad"], b["kind"], b["step"], b["slot"], b["row"], b["col"], b["req"], b["req_pad"]).float()
            m = b["codes"] >= 0
            ce = F.cross_entropy(lg[m], b["codes"][m], label_smoothing=0.05)
            kd = F.kl_div(F.log_softmax(lg[m], -1), F.softmax(b["teacher"][m], -1), reduction="batchmean")
            loss = ce + a.lambda_kd * kd
            cue_l = vlog_l = torch.zeros((), device=dev)
            if a.lambda_cue > 0 or a.lambda_vlog > 0:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pc, pv = model.distill_preds()
                cue_l = (1 - F.cosine_similarity(pc.float()[m], b["cues"].float()[m], dim=-1)).mean()
                vlog_l = F.mse_loss(pv.float()[m], b["vlog2"][m] / 5.0)
                loss = loss + a.lambda_cue * cue_l + a.lambda_vlog * vlog_l
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                acc = float((lg[m].argmax(-1) == b["codes"][m]).float().mean())
                print(json.dumps({"ep": ep, "step": step, "ce": round(float(ce), 4), "kd": round(float(kd), 4), "cue": round(float(cue_l), 4),
                                  "vlog": round(float(vlog_l), 4), "acc": round(acc, 3),
                                  "min": round((time.time() - t0) / 60, 1), "gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
        lv = predict(model, bt, split["val"], 64)
        s = scores(bt, split["val"], lv, torch.zeros(4))
        print(f"epoch {ep + 1} VAL unbiased: verdict {s['verdict_acc']} decision {s['decision_acc']}", flush=True)
    # calibration on the held-out training sessions, then the validation report
    lc = predict(model, bt, split["cal"], 64)
    bias, cal_acc = calibrate(bt, split["cal"], lc, a.min_excluded_recall)
    model.verdict_bias.copy_(bias.to(dev))
    lv = predict(model, bt, split["val"], 64)
    tv = [bt.data[bt.items[i][0]]["examples"][bt.items[i][1]]["teacher"] for i in split["val"]]
    tb = bt.data[0]["calib_bias"]
    report = {"args": vars(a), "calibration": {"bias": bias.tolist(), "cal_decision_acc": round(cal_acc, 4)},
              "val_unbiased": scores(bt, split["val"], lv, torch.zeros(4)), "val_biased": scores(bt, split["val"], lv, bias),
              "teacher_val_unbiased": scores(bt, split["val"], tv, torch.zeros(4)), "teacher_val_biased": scores(bt, split["val"], tv, tb)}
    for k in ("val_unbiased", "val_biased", "teacher_val_unbiased", "teacher_val_biased"):
        print(k, json.dumps({x: report[k][x] for x in ("verdict_acc", "decision_acc", "n_sessions")}), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    torch.save({"config": model.cfg, "state_dict": model.state_dict(), "report": report}, out / "student.pt")
    print("saved", out / "student.pt", flush=True)


if __name__ == "__main__":
    main()
