#!/usr/bin/env python3
"""MeMento adapter training (stage A, the evaluated adapter): the soft-record adapter WITHOUT the LM.

The adapter (mixture mode) reads the frozen backbone's probe states of one house visit (requirement slots, layers 16/32/48/64,
plus the LM's restricted verdict logits) and its verdict head is trained with cross-entropy on the oracle verdicts.  Its soft
token per requirement is then sum_c p_c * E[verdict word c]: legible to the frozen LM from the start.

Decision calibration: K-fold out-of-fold predictions on the training sessions; additive logit biases per verdict class are chosen
to maximise decision accuracy (house picked by "most confirmed, none excluded, fewest doubtful" == golden house), then stored in
the adapter (buffer verdict_bias).  Reports verdict accuracy / F1 and decision accuracy on the validation sessions.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m memento.train_adapter --out results/memento_train/adapter
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memento.backbone import Backbone  # noqa: E402
from memento.config import MEMENTO_WORK  # noqa: E402
from memento.memory_prompts import VERDICT_TEXT  # noqa: E402
from memento.adapter import SoftRecAdapter, load_sessions, save_adapter, split_sessions  # noqa: E402

NAMES = ["unchecked", "confirmed", "excluded", "doubtful"]


def house_tensors(sessions: list[dict]):
    """Per house-visit example: cues (S, L, H) fp16, vlog (S, 4), codes (R,), and (session, example) ids."""
    cues, vlog, codes, ids = [], [], [], []
    for si, s in enumerate(sessions):
        for ei, e in enumerate(s["examples"]):
            S = e["cues"].shape[0]
            v = torch.zeros(S, 4)
            v[: S - 1] = e["vlogits2"]
            cues.append(e["cues"]); vlog.append(v); codes.append(torch.tensor(e["verdict"])); ids.append((si, ei))
    return torch.stack(cues), torch.stack(vlog), torch.stack(codes), ids


def decide(verdicts: dict[str, list[int]]) -> list[str]:
    scored = [(-v.count(1), v.count(2) > 0, v.count(3), e) for e, v in verdicts.items()]
    ok = sorted(x for x in scored if not x[1])
    if not ok:
        return []
    return [x[3] for x in ok if x[0] == ok[0][0] and x[2] == ok[0][2]]


def decision_acc(sessions: list[dict], ids: list[tuple[int, int]], preds: torch.Tensor) -> tuple[float, int]:
    by = {(si, ei): preds[k].tolist() for k, (si, ei) in enumerate(ids)}
    score, n = 0.0, 0
    for si, s in enumerate(sessions):
        full = {e["env"]: ei for ei, e in enumerate(s["examples"]) if e["n"] == e["N"]}
        golden = [env for env, ei in full.items() if s["examples"][ei]["is_golden"]]
        if not golden:
            continue
        top = decide({env: by[(si, ei)] for env, ei in full.items() if (si, ei) in by})
        n += 1
        if golden[0] in top:
            score += 1.0 / len(top)
    return score / max(n, 1), n


def f1s(pred: torch.Tensor, y: torch.Tensor) -> dict:
    out = {}
    for c in range(4):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum()); fn = int(((pred != c) & (y == c)).sum())
        out[NAMES[c]] = {"P": round(tp / max(tp + fp, 1), 3), "R": round(tp / max(tp + fn, 1), 3), "F1": round(2 * tp / max(2 * tp + fp + fn, 1), 3)}
    return out


def train_adapter(a, verdict_emb: torch.Tensor, row_norm: float, tr: tuple, va: tuple | None, dev, log_prefix: str = "") -> SoftRecAdapter:
    cues, vlog, codes, _ = tr
    H = cues.shape[-1]
    ad = SoftRecAdapter(H, tuple(int(x) for x in a.layers.split(",")), a.d, a.depth, 8, a.tokens_per_slot, 12, True, row_norm, a.dropout,
                        mode="mixture", use_seen=a.seen, verdict_emb=verdict_emb).to(dev)
    opt = torch.optim.AdamW(ad.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    n = cues.shape[0]
    steps = a.epochs * ((n + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    S = cues.shape[1]
    slot_ids = torch.tensor(list(range(S - 1)) + [11], device=dev)
    for ep in range(a.epochs):
        ad.train()
        perm = torch.randperm(n)
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            x = cues[b].to(dev, non_blocking=True)
            ad(x, vlog[b].to(dev), slot_ids.expand(len(b), -1))
            loss = F.cross_entropy(ad.last_logits.reshape(-1, 4).float(), codes[b].to(dev).reshape(-1), label_smoothing=a.label_smoothing)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if va is not None and (ep % 5 == 4 or ep == a.epochs - 1):
            p = predict(ad, va, dev)
            acc = float((p.argmax(-1) == va[2]).float().mean())
            print(f"{log_prefix}epoch {ep + 1}: val verdict acc {acc:.3f}", flush=True)
    return ad


@torch.no_grad()
def predict(ad: SoftRecAdapter, data: tuple, dev) -> torch.Tensor:
    """Verdict logits (N, R, 4) without the calibration bias."""
    cues, vlog, _, _ = data
    ad.eval()
    S = cues.shape[1]
    slot_ids = torch.tensor(list(range(S - 1)) + [11], device=dev)
    out = []
    saved = ad.verdict_bias.clone(); ad.verdict_bias.zero_()
    for i in range(0, cues.shape[0], 512):
        ad(cues[i:i + 512].to(dev), vlog[i:i + 512].to(dev), slot_ids.expand(min(512, cues.shape[0] - i), -1))
        out.append(ad.last_logits.float().cpu())
    ad.verdict_bias.copy_(saved)
    return torch.cat(out)


def subset(data: tuple, idx: list[int]) -> tuple:
    cues, vlog, codes, ids = data
    t = torch.tensor(idx, dtype=torch.long)   # an empty index list would otherwise be a float tensor
    return cues[t], vlog[t], codes[t], [ids[i] for i in idx]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(MEMENTO_WORK / "readings"))
    p.add_argument("--out", required=True)
    p.add_argument("--layers", default="0,1,2,3")
    p.add_argument("--d", type=int, default=1024)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--tokens-per-slot", type=int, default=1)
    p.add_argument("--seen", action="store_true", help="keep the 'seen' slot (free token)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--folds", type=int, default=5, help="K for the out-of-fold decision calibration (0 = no calibration)")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--min-excluded-recall", type=float, default=0.7, help="calibration constraint on the OOF recall of 'excluded'")
    a = p.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    bb = Backbone(device="cpu", load_vision=False)
    v_ids = [bb.tokenizer(" " + VERDICT_TEXT[c], add_special_tokens=False)["input_ids"] for c in range(4)]
    assert all(len(v) == 1 for v in v_ids), v_ids
    verdict_emb = bb.embed.weight[torch.tensor([v[0] for v in v_ids])].float()
    row_norm = bb.embed_row_norm
    del bb
    sessions = load_sessions(Path(a.data))
    tr_s, va_s = split_sessions(sessions, 0.1, a.seed)
    tr, va = house_tensors(tr_s), house_tensors(va_s)
    print(f"houses train {tr[0].shape[0]} val {va[0].shape[0]}; cues {tuple(tr[0].shape[1:])}", flush=True)
    report = {"args": vars(a)}
    # ── out-of-fold calibration on the training sessions ──
    bias = torch.zeros(4)
    if a.folds:
        sess_ids = list(range(len(tr_s)))
        random.Random(a.seed).shuffle(sess_ids)
        fold_of = {si: k % a.folds for k, si in enumerate(sess_ids)}
        oof = torch.zeros(tr[2].shape[0], tr[2].shape[1], 4)
        for k in range(a.folds):
            tr_idx = [i for i, (si, _) in enumerate(tr[3]) if fold_of[si] != k]
            ho_idx = [i for i, (si, _) in enumerate(tr[3]) if fold_of[si] == k]
            ad_k = train_adapter(a, verdict_emb, row_norm, subset(tr, tr_idx), None, dev)
            oof[torch.tensor(ho_idx)] = predict(ad_k, subset(tr, ho_idx), dev)
            print(f"fold {k + 1}/{a.folds}: held-out verdict acc {float((oof[torch.tensor(ho_idx)].argmax(-1) == tr[2][torch.tensor(ho_idx)]).float().mean()):.3f}", flush=True)
            del ad_k
        base_acc, n_dec = decision_acc(tr_s, tr[3], oof.argmax(-1))
        best = (base_acc, (0.0, 0.0, 0.0))
        grid_c, grid_x, grid_d = [-1.0, -0.5, 0.0, 0.5, 1.0], [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5], [-1.0, 0.0, 1.0, 2.0]
        torch.save({"oof": oof, "codes": tr[2]}, out / "oof_logits.pt")
        for bc, bx, bd in itertools.product(grid_c, grid_x, grid_d):
            b = torch.tensor([0.0, bc, bx, bd])
            pred = (oof + b).argmax(-1)
            # keep 'excluded' usable for the policy: a calibration that turns (almost) every exclusion into 'doubtful' can maximise the
            # rule's decision accuracy but leaves the policy unable to rule anything out
            exc = tr[2] == 2
            if float((pred[exc] == 2).float().mean()) < a.min_excluded_recall:
                continue
            acc, _ = decision_acc(tr_s, tr[3], pred)
            if acc > best[0] + 1e-9:
                best = (acc, (bc, bx, bd))
        bias = torch.tensor([0.0, *best[1]])
        report["oof"] = {"verdict_acc": round(float((oof.argmax(-1) == tr[2]).float().mean()), 4), "decision_acc_unbiased": round(base_acc, 4),
                         "decision_acc_biased": round(best[0], 4), "bias": bias.tolist(), "n_sessions": n_dec,
                         "f1_unbiased": f1s(oof.argmax(-1), tr[2]), "f1_biased": f1s((oof + bias).argmax(-1), tr[2])}
        print("OOF:", json.dumps(report["oof"]), flush=True)
    # ── final adapter on all training sessions ──
    ad = train_adapter(a, verdict_emb, row_norm, tr, va, dev, log_prefix="final ")
    ad.verdict_bias.copy_(bias.to(dev))
    lv = predict(ad, va, dev)
    for tag, logits in (("unbiased", lv), ("biased", lv + bias)):
        pv = logits.argmax(-1)
        dacc, n = decision_acc(va_s, va[3], pv)
        report[f"val_{tag}"] = {"verdict_acc": round(float((pv == va[2]).float().mean()), 4), "decision_acc": round(dacc, 4), "n_sessions": n, "f1": f1s(pv, va[2])}
        print(f"VAL {tag}:", json.dumps(report[f"val_{tag}"]), flush=True)
    d_or, _ = decision_acc(va_s, va[3], va[2])
    lm = torch.stack([torch.tensor([int(c) for c in s["examples"][ei]["vlogits2"].argmax(-1)]) for si, ei in va[3] for s in [va_s[si]]])
    d_lm, _ = decision_acc(va_s, va[3], lm)
    report["val_reference"] = {"oracle_decision_acc": round(d_or, 4), "lm_pass2_decision_acc": round(d_lm, 4),
                               "lm_pass2_verdict_acc": round(float((lm == va[2]).float().mean()), 4)}
    print("VAL reference:", json.dumps(report["val_reference"]), flush=True)
    # how far are the soft tokens from the verdict words? (cosine to the nearest of the four verdict embeddings)
    with torch.no_grad():
        S = va[0].shape[1]
        toks = ad(va[0][:512].to(dev), va[1][:512].to(dev), torch.tensor(list(range(S - 1)) + [11], device=dev).expand(min(512, va[0].shape[0]), -1))
        R = S - 1
        assert toks.shape[1] == ad.n_slots(R) * a.tokens_per_slot, (toks.shape, ad.use_seen)
        req_toks = toks.reshape(toks.shape[0], -1, a.tokens_per_slot, toks.shape[-1])[:, :R, 0].reshape(-1, toks.shape[-1]).float()
        cos = F.cosine_similarity(req_toks.unsqueeze(1), verdict_emb.to(dev).unsqueeze(0), dim=-1).max(-1).values
        report["token_geometry"] = {"cos_to_nearest_verdict_word_mean": round(float(cos.mean()), 4), "p10": round(float(cos.quantile(0.1)), 4),
                                    "token_norm_mean": round(float(req_toks.norm(dim=-1).mean()), 4), "word_norm_mean": round(float(verdict_emb.norm(dim=-1).mean()), 4)}
    print("token geometry:", json.dumps(report["token_geometry"]), flush=True)
    save_adapter(out / "adapter.pt", ad, {"step": 0, "stage": "A", "metrics": report})
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("saved", out / "adapter.pt", flush=True)


if __name__ == "__main__":
    main()
