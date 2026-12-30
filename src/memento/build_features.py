#!/usr/bin/env python3
"""Build the per-session feature caches (step tokens, preference tokens, labels) for a results root.

  python -m memento.build_features --roots results/memento_collect --data-dir data/train \
      --out $MEMENTO_WORK/features --api-base http://127.0.0.1:8510/v1 [--shard i/n] [--pattern '*_full']

Keywords come from the backbone through vLLM (cached in <out>/keywords.json); labels from sim_labels; tokens from
the frozen backbone pieces on the local GPU (set CUDA_VISIBLE_DEVICES; LD_LIBRARY_PATH must be unset).  Sessions
already cached (meta.json present, same encoder settings) are skipped, so the command can be re-run as collection
proceeds.  Writes <out>/index.jsonl (one line per cached session) for the trainers.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memento.backbone import Backbone  # noqa: E402
from memento.config import FEATURE_ROOT, EncoderConfig  # noqa: E402
from memento.data import load_features, load_sessions  # noqa: E402
from memento.encoders import StepEncoder, generate_keywords, session_cache_dir, write_session_features  # noqa: E402
from memento.sim_labels import label_counts, label_session  # noqa: E402
from memento.qa import question_rng, session_questions  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default=str(FEATURE_ROOT))
    p.add_argument("--api-base", default="http://127.0.0.1:8510/v1")
    p.add_argument("--pattern", default="*_full")
    p.add_argument("--shard", default="0/1", help="i/n: process sessions with index %% n == i")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-keywords", action="store_true", help="skip the vLLM keyword step (MeMento-P only)")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    i_shard, n_shard = map(int, a.shard.split("/"))
    sessions = load_sessions(a.roots, a.data_dir, pattern=a.pattern)
    sessions = [s for i, s in enumerate(sessions) if i % n_shard == i_shard]
    if a.limit:
        sessions = sessions[: a.limit]
    print(f"{len(sessions)} sessions in shard {a.shard}", flush=True)
    feats = load_features(a.data_dir)
    enc_cfg = EncoderConfig()
    bb = Backbone(load_vision=True)
    enc = StepEncoder(bb, enc_cfg)
    kw_cache = out / "keywords.json"
    index_path = out / "index.jsonl"
    done = set()
    if index_path.exists():
        for line in index_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["session_dir"])
            except (ValueError, KeyError):
                pass
    t0, n_new, totals = time.time(), 0, {}
    with open(index_path, "a") as idx:
        for k, s in enumerate(sessions):
            if s.key in done and (session_cache_dir(s.key, out) / "meta.json").exists():
                continue
            labels = label_session(s, feats)
            kws = None if a.no_keywords else generate_keywords(s.instance["requirements"], a.api_base, cache_file=kw_cache)
            cdir = write_session_features(s, enc, kws, labels, root=out)
            qas = session_questions(s, feats, question_rng(s))
            (cdir / "qa.json").write_text(json.dumps([q.to_dict() for q in qas]))
            counts = label_counts(labels)
            for c, n in counts.items():
                totals[c] = totals.get(c, 0) + n
            idx.write(json.dumps({"session_dir": s.key, "cache_dir": str(cdir), "instance_id": s.instance_id, "track": s.track,
                                  "tier": s.tier, "agent_class": s.agent_class, "n_steps": len(s.steps), "n_envs": len(s.env_order()),
                                  "labels": counts, "is_correct": s.is_correct, "n_qa": len(qas),
                                  "qa_answers": {a: sum(1 for q in qas if q.answer == a) for a in ("yes", "no", "unknown")}}) + "\n")
            idx.flush()
            n_new += 1
            if n_new % 10 == 0 or k == len(sessions) - 1:
                el = time.time() - t0
                print(f"[{n_new} new / {k + 1}/{len(sessions)}] {el / max(n_new, 1):.1f} s/session; labels so far {totals}", flush=True)
    print(f"done: {n_new} new sessions cached under {out} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
