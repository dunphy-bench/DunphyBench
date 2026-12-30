#!/usr/bin/env python3
"""Reader-free MeMento, step 1: the student's inputs for every house visit of the soft-record cache, WITHOUT the LM reader.

Per example (env, prefix n) of $MEMENTO_WORK/readings/<session>.pt (the same examples the evaluated adapter was trained on):
  text   token ids of the visit's observation lines "[step i] <observation> (action: ...)" (last 60 steps, <= 48 tokens each),
         with their step numbers; embedded at training time with the frozen input-embedding table (no contextualisation)
  ego    the frozen vision tower's merged tokens of the SAME key frames the reader saw, 2x2 pooled (15x20 -> 8x10)
  map    the last map frame at full merged resolution (15x15)
  teacher the evaluated adapter's verdict logits (uncalibrated) on the reader's probe states, and the oracle verdicts
Written to OUT/<session>.pt: {"examples": [{env, n, N, is_golden, text_ids, text_step, ego (F*80, H) fp16, ego_slot, ego_row, ego_col,
map (225, H) fp16, teacher (R, 4), verdict (R,)}], "meta": {...}}

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m memento.baselines.student_data --shard 0/2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from memento.config import MEMENTO_WORK, REPO_ROOT  # noqa: E402

MAX_OBS, MAX_LINE = 60, 48


def pool2(grid: torch.Tensor) -> torch.Tensor:
    """(rows, cols, H) -> (ceil(rows/2), ceil(cols/2), H) average pooling."""
    x = grid.permute(2, 0, 1).unsqueeze(0).float()
    y = F.avg_pool2d(x, 2, 2, ceil_mode=True)
    return y.squeeze(0).permute(1, 2, 0)


def line_ids(tok, lines: list[str]) -> tuple[list[int], list[int]]:
    ids, steps = [], []
    for st, line in lines:
        t = tok(line + "\n", add_special_tokens=False)["input_ids"][:MAX_LINE]
        ids += t; steps += [st] * len(t)
    return ids, steps


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--readings", default=str(MEMENTO_WORK / "readings"))
    p.add_argument("--out", default=str(MEMENTO_WORK / "student"))
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "train"))
    p.add_argument("--adapter", default=str(REPO_ROOT / "results/memento_train/adapter/adapter.pt"))
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    from memento.backbone import Backbone
    from memento.data import load_instances, load_session
    from memento.adapter import load_adapter
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    bb = Backbone(device=dev, load_vision=True)
    ad, _ = load_adapter(a.adapter)
    ad = ad.to(dev).eval()
    bias = ad.verdict_bias.clone(); ad.verdict_bias.zero_()
    instances = load_instances(a.data_dir)
    files = sorted(Path(a.readings).glob("*.pt"))
    si, sn = (int(x) for x in a.shard.split("/"))
    files = files[si::sn]
    t0, n_ex = time.time(), 0
    for fi, f in enumerate(files):
        dst = out / f.name
        if dst.exists():
            continue
        d = torch.load(f, weights_only=False)
        meta = d["meta"]
        sess = load_session(meta["session_dir"], instances)
        by_env = sess.steps_by_env()
        exs = []
        for e in d["examples"]:
            env, n, ks = e["env"], e["n"], e["key_steps"]
            sub = by_env[env][:n]
            lo = max(0, n - MAX_OBS)
            lines = [(i + 1, f"[step {i + 1}] {s.observation.strip() or '(no observation)'} (action: {s.action_text})") for i, s in enumerate(sub) if i >= lo]
            ids, steps = line_ids(bb.tokenizer, lines)
            frames = [(j, i, Image.open(sub[i].ego_path).convert("RGB")) for j, i in enumerate(ks) if sub[i].ego_path]
            imgs = [im for _, _, im in frames] + ([Image.open(sub[-1].map_path).convert("RGB")] if sub[-1].map_path else [])
            grids = bb.image_grids(imgs) if imgs else []
            ego, eslot, erow, ecol = [], [], [], []
            for (j, i, _), g in zip(frames, grids):
                pg = pool2(g.float())
                pr, pc = pg.shape[:2]
                ego.append(pg.reshape(pr * pc, -1)); eslot += [j] * (pr * pc)
                erow += [r for r in range(pr) for _ in range(pc)]; ecol += [c for _ in range(pr) for c in range(pc)]
            mp = grids[-1].float() if sub[-1].map_path else torch.zeros(15, 15, bb.hidden, device=dev)
            S = e["cues"].shape[0]
            vlog = torch.zeros(1, S, 4, device=dev); vlog[0, : S - 1] = e["vlogits2"].to(dev)
            ad(e["cues"].unsqueeze(0).to(dev), vlog, torch.tensor([list(range(S - 1)) + [11]], device=dev))
            exs.append({"env": env, "n": n, "N": e["N"], "is_golden": e["is_golden"], "key_steps": ks,
                        "text_ids": torch.tensor(ids, dtype=torch.int32), "text_step": torch.tensor(steps, dtype=torch.int16),
                        "ego": torch.cat(ego).to(torch.float16).cpu() if ego else torch.zeros(0, bb.hidden, dtype=torch.float16),
                        "ego_slot": torch.tensor(eslot, dtype=torch.int8), "ego_row": torch.tensor(erow, dtype=torch.int8),
                        "ego_col": torch.tensor(ecol, dtype=torch.int8),
                        "map": mp.reshape(-1, bb.hidden).to(torch.float16).cpu(), "map_hw": tuple(mp.shape[:2]),
                        "teacher": ad.last_logits[0].float().cpu(), "verdict": torch.tensor(e["verdict"])})
            n_ex += 1
        req = sess.instance["requirements"]
        torch.save({"examples": exs, "meta": {**meta, "req_ids": [r["id"] for r in req],
                    "req_text_ids": [bb.tokenizer(r["text"], add_special_tokens=False)["input_ids"] for r in req],
                    "keywords": meta.get("keywords")}, "calib_bias": bias.cpu()}, dst)
        el = time.time() - t0
        print(f"[{fi + 1}/{len(files)}] {meta['instance_id']} {len(exs)} ex | {n_ex} total, {el / max(n_ex, 1):.2f} s/ex", flush=True)
    print("done", n_ex, flush=True)


if __name__ == "__main__":
    main()
