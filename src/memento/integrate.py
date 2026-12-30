#!/usr/bin/env python3
"""MeMento feature extraction: the frozen backbone reads one environment visit and we keep its hidden states at the
probe positions (one per requirement + "seen").  Prefill only, no free generation.

Per (session, environment, prefix n) example:
  prompt  = verdict instruction + requirements + the first n observation texts of the environment + key ego frames
            (Stage-1 compressor attention top-k + last step) + the map frame of step n                    -> KV cache
  pass 1  = assistant skeleton "Assessment:\n[r01]:\n[r02]:\n...\n[seen]:\n" on the cache; at every "[rXX]:" the logits
            restricted to the four verdict words give the LM's draft verdict
  pass 2  = the skeleton with every line filled with its draft ("[r01]: confirmed\n[r02]: ruled out\n…[seen]:") on a copy
            of the cache; hidden states (layers LAYERS) at the last token of every "[rXX]:" / "[seen]:" cue are kept
            -> (R+1, len(LAYERS), H) fp16, plus the verdict logits of both passes (R, 4)
In pass 2, each cue state is conditioned on the evidence and the preceding draft verdicts.

Examples per environment: the full visit, plus one random shorter prefix when the visit has >= 4 steps.
Written per session to OUT/<cache hash>.pt: {"examples": [{"env", "n", "cues", "vlogits1", "vlogits2", ...}], "meta"}.

  env -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m memento.integrate --out $MEMENTO_WORK/readings
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memento.config import BACKBONE, HF_HUB_CACHE, REPO_ROOT, MEMENTO_WORK  # noqa: E402
from memento.encoders import load_session_features  # noqa: E402
from memento.selector import load_checkpoint  # noqa: E402
from memento.oracle import CODES, oracle_record  # noqa: E402
from memento.train_selector import read_index  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", HF_HUB_CACHE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

def _probe_layers() -> tuple[int, ...]:
    from transformers import AutoConfig
    from memento.backbones import probe_layers, text_config
    return probe_layers(int(text_config(AutoConfig.from_pretrained(BACKBONE)).num_hidden_layers))


LAYERS = _probe_layers()   # Qwen3.8-27B (64 layers): (16, 32, 48, 64) as in the paper
VERDICT_FILL = {0: " unchecked", 1: " confirmed", 2: " ruled out", 3: " doubtful"}   # oracle code -> words written in pass 2
VERDICT_FIRST = {0: " unchecked", 1: " confirmed", 2: " ruled", 3: " doubtful"}      # first token of each verdict
ENCODER_SYSTEM = (
    "You review what an embodied agent observed in ONE candidate house for a home buyer and give one verdict per requirement. "
    "Be strictly factual: only what the listed observations and frames support. Verdicts:\n"
    "- confirmed: the evidence clearly shows the requirement is met (room counts, types, areas and adjacency can be read from the map; "
    "a material / colour counts as confirmed when the observed surface is compatible with it).\n"
    "- ruled out: ONLY when reliable map facts make the requirement impossible (room counts, room types, areas, adjacency, door counts, "
    "or a count already exceeded).\n"
    "- doubtful: the agent looked at the relevant room, surface or object and the evidence speaks against the requirement without being "
    "conclusive (a material or colour that looked different, an object not found in an explored room, a count still below the target).\n"
    "- unchecked: the relevant room, surface or object has not been visited or looked at.\n"
    "After the verdicts, summarise what was seen: room types visited and notable objects.")
ENCODER_HEAD = """Buyer requirements:
{block}

Environment {label}, visited for {n} step{s}. The agent's observations in visit order:
{lines}"""
ENCODER_TAIL = "Give one verdict per requirement (confirmed / ruled out / doubtful / unchecked) with a short evidence note, then what was seen."


def corrected_grouping(sess, feats: dict) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """Environment order, per-row environment index and step-in-environment index of the feature cache rows, using the session's
    corrected attribution (data.observed_env_labels); the cache itself was written with the engine's post-action labels."""
    assert [int(t) for t in feats["meta"]["turns"]] == [s.turn for s in sess.steps], "feature cache rows do not match the session steps"
    order = sess.env_order()
    env_idx = torch.tensor([order.index(s.env_label) for s in sess.steps], dtype=torch.long)
    counts: dict[str, int] = {}
    step_idx = []
    for s in sess.steps:
        step_idx.append(counts.get(s.env_label, 0))
        counts[s.env_label] = counts.get(s.env_label, 0) + 1
    return order, env_idx, torch.tensor(step_idx, dtype=torch.long)


GIST_CUES = ("rooms", "kitchen", "bedrooms", "bathrooms", "living room", "objects", "floors and walls", "map")
GIST_SYSTEM = ("You read what an embodied agent observed in ONE house and keep a general memory of it: rooms and their sizes, what is in "
               "each room, surfaces and materials, and the layout on the map. Be strictly factual.")
GIST_HEAD = """Environment {label}, visited for {n} step{s}. The agent's observations in visit order:
{lines}"""
GIST_TAIL = "Summarise this house for later, one line per aspect."


def gist_messages(label: str, obs_lines: list[str], frames: list[tuple[int, Image.Image]], map_img: Image.Image | None):
    """Requirement-FREE house-reading prompt of the task-agnostic (gist) baseline: no requirements, generic aspects only."""
    n = len(obs_lines)
    user = [{"type": "text", "text": GIST_HEAD.format(label=label, n=n, s="" if n == 1 else "s", lines="\n".join(obs_lines))}]
    images = []
    if frames:
        user.append({"type": "text", "text": "Ego-view frames (evenly spaced over the visit):"})
        for i, im in frames:
            user.append({"type": "text", "text": f"frame of step {i + 1}:"})
            user.append({"type": "image", "image": im})
            images.append(im)
    if map_img is not None:
        user.append({"type": "text", "text": f"Map at step {n}:"})
        user.append({"type": "image", "image": map_img})
        images.append(map_img)
    user.append({"type": "text", "text": GIST_TAIL})
    return [{"role": "system", "content": [{"type": "text", "text": GIST_SYSTEM}]}, {"role": "user", "content": user}], images


def uniform_steps(n: int, k: int = 4) -> list[int]:
    """k evenly spaced steps + the last one (task-agnostic frame choice)."""
    if n <= k + 1:
        return list(range(n))
    picks = {round(i * (n - 1) / k) for i in range(k)} | {n - 1}
    return sorted(picks)


def encoder_messages(requirements: list[dict], label: str, obs_lines: list[str], frames: list[tuple[int, Image.Image]],
                     map_img: Image.Image | None) -> tuple[list[dict], list[Image.Image]]:
    """The house-reading prompt (HF chat messages with PIL images) shared by the soft-record encoder, the supervised record writer
    (training and serving) and the replays: verdict instruction, requirements, the house's observation lines, key frames, last map."""
    block = "\n".join(f"  [{r['id']}] {r['text']}" for r in requirements)
    n = len(obs_lines)
    user = [{"type": "text", "text": ENCODER_HEAD.format(block=block, label=label, n=n, s="" if n == 1 else "s", lines="\n".join(obs_lines))}]
    images = []
    if frames:
        user.append({"type": "text", "text": "Ego-view frames of the most informative steps (selected automatically):"})
        for i, im in frames:
            user.append({"type": "text", "text": f"frame of step {i + 1}:"})
            user.append({"type": "image", "image": im})
            images.append(im)
    if map_img is not None:
        user.append({"type": "text", "text": f"Map at step {n}:"})
        user.append({"type": "image", "image": map_img})
        images.append(map_img)
    user.append({"type": "text", "text": ENCODER_TAIL})
    return [{"role": "system", "content": [{"type": "text", "text": ENCODER_SYSTEM}]}, {"role": "user", "content": user}], images


def key_steps(comp, comp_cfg, feats: dict, env_pos: int, n: int, k: int, device, env_idx_all: torch.Tensor | None = None,
              step_idx_all: torch.Tensor | None = None) -> list[int]:
    """Stage-1 compressor attention over the environment's first n steps: top-k steps + the last one (0-based, sorted)."""
    env_idx_all = feats["env_idx"].long() if env_idx_all is None else env_idx_all
    step_idx_all = feats["step_idx"].long() if step_idx_all is None else step_idx_all
    idx = (env_idx_all == env_pos).nonzero().flatten()[:n]
    lo = max(0, idx.numel() - comp_cfg.max_steps_per_env)
    idx = idx[lo:]
    img, txt, tmask = feats["img"][idx], feats["txt"][idx], feats["txt_mask"][idx]
    tokens = torch.cat([img, txt], 1).unsqueeze(0).to(device)
    mask = torch.cat([torch.ones(img.shape[:2], dtype=torch.bool), tmask], 1).unsqueeze(0).to(device)
    pref = feats["pref_kw"].unsqueeze(0).to(device)
    with torch.no_grad():
        out = comp(tokens, mask, step_idx_all[idx].long().unsqueeze(0).to(device), torch.full((1, idx.numel()), env_pos, device=device),
                   pref, torch.ones(pref.shape[:2], dtype=torch.bool, device=device), need_head=False)
    attn = out["attn"][0].float().cpu()
    top = [lo + int(i) for i in attn.topk(min(k, attn.numel())).indices]
    if n - 1 not in top:
        top.append(n - 1)
    return sorted(set(i for i in top if 0 <= i < n))


class Extractor:
    def __init__(self, device: str = "cuda", layers: tuple[int, ...] = LAYERS):
        from transformers import AutoProcessor
        from memento.backbones import lm_class, spec
        self.family = spec().family
        self.device = torch.device(device)
        self.layers = layers
        self.processor = AutoProcessor.from_pretrained(BACKBONE)
        self.tok = self.processor.tokenizer
        print("loading backbone …", flush=True)
        self.lm = lm_class().from_pretrained(BACKBONE, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)
        self.nl = self.tok("\n", add_special_tokens=False)["input_ids"]
        self.head = self.tok("Assessment:\n", add_special_tokens=False)["input_ids"]
        self.vid = torch.tensor([self.tok(VERDICT_FIRST[c], add_special_tokens=False)["input_ids"][0] for c in range(4)], device=self.device)
        self.debug, self.last_debug = False, None

    def skeleton(self, req_ids: list[str], fills: list[int] | None) -> tuple[list[int], list[int]]:
        """Token ids of the assistant skeleton and the cue positions (index of the last token of every "[rXX]:" / "[seen]:")."""
        ids, cues = list(self.head), []
        for j, rid in enumerate(req_ids + ["seen"]):
            cue = self.tok(f"[{rid}]:", add_special_tokens=False)["input_ids"]
            ids += cue
            cues.append(len(ids) - 1)
            if fills is not None and j < len(req_ids):
                ids += self.tok(VERDICT_FILL[fills[j]], add_special_tokens=False)["input_ids"]
            if j < len(req_ids):
                ids += self.nl
        return ids, cues

    def build_prompt(self, requirements: list[dict], label: str, obs_lines: list[str], frames: list[tuple[int, Image.Image]],
                     map_img: Image.Image | None) -> tuple[dict, list[Image.Image]]:
        msgs, images = encoder_messages(requirements, label, obs_lines, frames, map_img)
        prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.processor(text=[prompt], images=images or None, return_tensors="pt"), images

    @torch.no_grad()
    def run_gist(self, label: str, obs_lines: list[str], frames: list[tuple[int, Image.Image]], map_img: Image.Image | None) -> dict:
        """Requirement-free reading: hidden states (layers self.layers) at the 8 generic cues '[rooms]:' ... '[map]:'."""
        msgs, images = gist_messages(label, obs_lines, frames, map_img)
        prompt = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = self.processor(text=[prompt], images=images or None, return_tensors="pt")
        skel, cues = list(self.tok("Memory:\n", add_special_tokens=False)["input_ids"]), []
        for j, cue in enumerate(GIST_CUES):
            skel += self.tok(f"[{cue}]:", add_special_tokens=False)["input_ids"]
            cues.append(len(skel) - 1)
            if j < len(GIST_CUES) - 1:
                skel += self.nl
        ids = torch.cat([enc["input_ids"][0], torch.tensor(skel)], 0).unsqueeze(0).to(self.device)
        L_p = enc["input_ids"].shape[1]
        kwargs = {}
        if "mm_token_type_ids" in enc:
            kwargs["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"][0], torch.zeros(len(skel), dtype=enc["mm_token_type_ids"].dtype)], 0).unsqueeze(0).to(self.device)
        if images:
            kwargs["pixel_values"] = enc["pixel_values"].to(self.device, torch.bfloat16)
            kwargs["image_grid_thw"] = enc["image_grid_thw"].to(self.device)
        out = self.lm(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False, logits_to_keep=1, **kwargs)
        pos = torch.tensor([L_p + c for c in cues], device=self.device)
        cues_t = torch.stack([out.hidden_states[l][0, pos] for l in self.layers], 1)          # (8, len(LAYERS), H)
        return {"cues": cues_t.to(torch.float16).cpu(), "n_tokens": int(ids.shape[1])}

    @torch.no_grad()
    def run(self, requirements: list[dict], label: str, obs_lines: list[str], frames: list[tuple[int, Image.Image]], map_img: Image.Image | None,
            req_ids: list[str], hidden_layer: int | None = None) -> dict:
        enc, images = self.build_prompt(requirements, label, obs_lines, frames, map_img)
        ids = enc["input_ids"].to(self.device)
        L_p = int(ids.shape[1])
        kwargs = {}
        if self.family != "qwen3_5":   # other backbones: every image input their processor produced that forward() takes
            import inspect
            accepted = set(inspect.signature(self.lm.forward).parameters)
            for k, v in enc.items():
                if k not in ("input_ids", "attention_mask") and k in accepted and torch.is_tensor(v):
                    kwargs[k] = v.to(self.device, torch.bfloat16) if k == "pixel_values" else v.to(self.device)
        if self.family == "qwen3_5" and "mm_token_type_ids" in enc:
            kwargs["mm_token_type_ids"] = enc["mm_token_type_ids"].to(self.device)
        if self.family == "qwen3_5" and images:
            kwargs["pixel_values"] = enc["pixel_values"].to(self.device, torch.bfloat16)
            kwargs["image_grid_thw"] = enc["image_grid_thw"].to(self.device)
        pre = self.lm(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1,
                      output_hidden_states=hidden_layer is not None, **kwargs)
        cache = pre.past_key_values
        prefill = None if hidden_layer is None else {"enc": enc, "ids": ids, "hs": pre.hidden_states[hidden_layer][0], "n_images": len(images)}
        pre = None
        R = len(req_ids)

        def continuation(skel: list[int], cache_obj, hidden: bool):
            x = torch.tensor([skel], device=self.device)
            # no attention_mask / mm_token_type_ids here: with a cache, HF then derives the 3-D positions from the cache length and
            # the prefill's rope_deltas (a full-length mask would make it build positions for the whole sequence)
            out = self.lm(input_ids=x, past_key_values=cache_obj, use_cache=True, output_hidden_states=hidden, logits_to_keep=0)
            return out

        # pass 1: empty skeleton -> draft verdicts from the restricted logits
        skel1, cues1 = self.skeleton(req_ids, None)
        o1 = continuation(skel1, copy.deepcopy(cache), hidden=False)
        pos1 = torch.tensor(cues1[:R], device=self.device)
        vlog1 = o1.logits[0, pos1][:, self.vid].float()                               # (R, 4)
        drafts = [int(c) for c in vlog1.argmax(-1)]
        # pass 2: skeleton filled with the drafts -> probe states
        skel2, cues2 = self.skeleton(req_ids, drafts)
        o2 = continuation(skel2, cache, hidden=True)
        pos2 = torch.tensor(cues2, device=self.device)
        vlog2 = o2.logits[0, pos2[:R]][:, self.vid].float()
        cues_t = torch.stack([o2.hidden_states[l][0, pos2] for l in self.layers], 1)   # (R+1, len(LAYERS), H)
        if self.debug:
            top = o2.logits[0, pos2].float().topk(4, dim=-1)
            self.last_debug = [[(self.tok.decode([int(t)]), round(float(v), 1)) for t, v in zip(ti, vi)] for ti, vi in zip(top.indices, top.values)]
        return {"cues": cues_t.to(torch.float16).cpu(), "vlogits1": vlog1.cpu(), "vlogits2": vlog2.cpu(), "drafts": drafts,
                "n_tokens": L_p + len(skel2), "prefill": prefill}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", default=str(MEMENTO_WORK / "features"))
    p.add_argument("--out", default=str(MEMENTO_WORK / "readings"))
    p.add_argument("--checkpoint", default=str(REPO_ROOT / "results/memento_train/stage2_full/compressor.pt"))
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "train"))
    p.add_argument("--k", type=int, default=4, help="key frames per environment (attention top-k) + the last step")
    p.add_argument("--max-obs", type=int, default=60)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard", default="0/1", help="i/n: process every n-th session starting at i")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--reverse", action="store_true", help="process the shard's sessions in reverse order")
    p.add_argument("--gist", action="store_true", help="task-agnostic baseline: requirement-free prompt, uniform frames, 8 generic cues")
    p.add_argument("--debug", action="store_true", help="print the LM's top next tokens at every probe position next to the oracle verdict")
    a = p.parse_args()
    from memento.data import load_instances, load_session
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    instances = load_instances(a.data_dir)
    rows = read_index(Path(a.features))
    si, sn = (int(x) for x in a.shard.split("/"))
    rows = rows[si::sn][: a.limit]
    if a.reverse:   # a second worker on the same shard from the other end (finished sessions are skipped)
        rows = rows[::-1]
    device = torch.device("cuda")
    comp_cfg, comp, _ = load_checkpoint(a.checkpoint)
    comp = comp.to(device).eval()
    ex = Extractor()
    ex.debug = a.debug
    t0, n_done, n_tok = time.time(), 0, 0
    agree1 = agree2 = n_v = 0
    for ri, r in enumerate(rows):
        cache = Path(r["cache_dir"])
        dst = out / (cache.name + ".pt")
        if dst.exists() and dst.stat().st_mtime_ns >= Path(a.checkpoint).stat().st_mtime_ns:
            continue
        oracle = json.loads((cache / "oracle.json").read_text())
        feats = load_session_features(cache)
        meta = feats["meta"]
        sess = load_session(r["session_dir"], instances)
        steps_by_env = sess.steps_by_env()
        reqs = sess.instance["requirements"]
        req_ids = oracle["req_ids"]
        rng = random.Random(f"{a.seed}|{meta['instance_id']}|{r['session_dir']}")
        examples = []
        env_order, env_idx_c, step_idx_c = corrected_grouping(sess, feats)
        assert env_order == oracle["env_order"], (env_order, oracle["env_order"])
        for env_pos, env in enumerate(env_order):
            steps = steps_by_env.get(env, [])
            N = min(len(steps), oracle["envs"][env]["n"])
            if N == 0:
                continue
            prefixes = [N] + ([rng.randint(1, N - 1)] if N >= 4 else [])
            for n in prefixes:
                ks = uniform_steps(n, a.k) if a.gist else key_steps(comp, comp_cfg, feats, env_pos, n, a.k, device, env_idx_c, step_idx_c)
                sub = steps[:n]
                lo = max(0, n - a.max_obs)
                lines = [f"[step {i + 1}] {s.observation.strip() or '(no observation)'} (action: {s.action_text})" for i, s in enumerate(sub) if i >= lo]
                frames = [(i, Image.open(sub[i].ego_path).convert("RGB")) for i in ks if sub[i].ego_path]
                map_img = Image.open(sub[-1].map_path).convert("RGB") if sub[-1].map_path else None
                if a.gist:   # task-agnostic baseline: requirement-free reading; target = the agent's own notes (deduplicated)
                    res = ex.run_gist(env, lines, frames, map_img)
                    notes, seen_l = [], set()
                    for s_ in sub:
                        o = s_.observation.strip()
                        if o and o not in seen_l:
                            seen_l.add(o); notes.append(o)
                    examples.append({"env": env, "env_pos": env_pos, "n": n, "N": N, "cues": res["cues"], "key_steps": ks, "n_tokens": res["n_tokens"],
                                     "notes": notes, "is_golden": oracle["envs"][env]["is_golden"]})
                    n_done += 1; n_tok += res["n_tokens"]
                    continue
                res = ex.run(reqs, env, lines, frames, map_img, req_ids)
                text, codes = oracle_record(oracle, env, n)
                d2 = [int(c) for c in res["vlogits2"].argmax(-1)]
                agree1 += sum(int(x == y) for x, y in zip(res["drafts"], codes)); agree2 += sum(int(x == y) for x, y in zip(d2, codes)); n_v += len(codes)
                if a.debug:
                    print(f"  {env} n={n}/{N} key={ks} tokens={res['n_tokens']}\n    oracle: {text}", flush=True)
                    for rid, c, d1, dd2, tops in zip(req_ids + ["seen"], codes + [-1], res["drafts"] + [-1], d2 + [-1], ex.last_debug):
                        name = lambda k: "" if k < 0 else CODES[k]
                        print(f"    [{rid}] {name(c):>10} draft1 {name(d1):>10} pass2 {name(dd2):>10} <- {tops}", flush=True)
                examples.append({"env": env, "env_pos": env_pos, "n": n, "N": N, "cues": res["cues"], "vlogits1": res["vlogits1"], "vlogits2": res["vlogits2"],
                                 "drafts": res["drafts"], "key_steps": ks, "n_tokens": res["n_tokens"], "record": text, "verdict": codes,
                                 "is_golden": oracle["envs"][env]["is_golden"]})
                n_done += 1; n_tok += res["n_tokens"]
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"examples": examples, "meta": {"instance_id": meta["instance_id"], "session_dir": r["session_dir"], "cache_dir": str(cache),
                                                   "env_order": env_order, "req_ids": req_ids, "layers": list(LAYERS), "track": meta["track"],
                                                   "tier": meta["tier"], "is_correct": meta.get("is_correct"), "chosen": meta.get("chosen_env_label")}}, tmp)
        tmp.replace(dst)
        el = time.time() - t0
        print(f"[{ri + 1}/{len(rows)}] {meta['instance_id']} {len(examples)} ex | total {n_done} ex, {n_tok / 1e6:.1f}M tok, {el / max(n_done, 1):.2f} s/ex, "
              f"{n_tok / max(el, 1e-6):.0f} tok/s | LM verdict agreement with oracle: pass1 {agree1 / max(n_v, 1):.3f} pass2 {agree2 / max(n_v, 1):.3f}", flush=True)
    print("done", n_done, flush=True)


if __name__ == "__main__":
    main()
