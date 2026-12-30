"""Frozen pieces of the backbone used by the encoders: tokenizer, input-embedding table, vision tower (+ merger).

Only ~3.5 GB of the 52 GB checkpoint is loaded (the embedding table and `model.visual.*`), straight from the
safetensors shards, so feature extraction and the inference service never hold the full language model: at
inference the LM runs inside vLLM, at training inside the Stage-2 trainer.

Run every process that uses this module with LD_LIBRARY_PATH unset: the login profile puts the system CUDA
13.2 libraries first and torch's cuBLASLt then aborts without a traceback ("Cannot load symbol cublasLtGetVersion").
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from .backbones import embed_scale, spec, text_config
from .config import BACKBONE, HF_HUB_CACHE

os.environ.setdefault("HF_HUB_CACHE", HF_HUB_CACHE)
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def snapshot_dir(model_name: str = BACKBONE) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model_name, local_files_only=True))


class Backbone:
    """Tokenizer + embedding table (+ optional vision tower) of the frozen VLM, on one device."""

    def __init__(self, model_name: str = BACKBONE, device: str | torch.device = "cuda", dtype: torch.dtype = torch.bfloat16,
                 load_vision: bool = True):
        from safetensors import safe_open
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer

        self.model_name, self.device, self.dtype = model_name, torch.device(device), dtype
        self.config = AutoConfig.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.processor = AutoProcessor.from_pretrained(model_name)
        snap = snapshot_dir(model_name)
        index = json.loads((snap / "model.safetensors.index.json").read_text())["weight_map"]
        emb_key = next(k for k in index if k.endswith("embed_tokens.weight"))
        with safe_open(str(snap / index[emb_key]), framework="pt") as f:
            table = f.get_tensor(emb_key)
        self.family = spec(model_name).family
        scale = embed_scale(int(table.shape[1]), model_name)
        if scale != 1.0:   # Gemma scales its input embeddings: keep every embedding (and soft token) in the LM's input space
            table = table.float() * scale
        self.embed = torch.nn.Embedding.from_pretrained(table.to(dtype), freeze=True).to(self.device)
        self.hidden = int(table.shape[1])
        self.embed_rms = float(table.float().pow(2).mean().sqrt())      # per-coordinate RMS of the table
        self.embed_row_norm = float(table.float().norm(dim=1).mean())   # mean row norm (soft-token scale target)
        self.visual = None
        if load_vision and self.family != "qwen3_5":
            self._load_vision_generic(snap, index, dtype)
        elif load_vision:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
            vis = Qwen3_5VisionModel._from_config(self.config.vision_config, dtype=dtype)
            state = {}
            shards = sorted({index[k] for k in index if k.startswith("model.visual.")})
            for shard in shards:
                with safe_open(str(snap / shard), framework="pt") as f:
                    for k in f.keys():
                        if k.startswith("model.visual."):
                            state[k[len("model.visual."):]] = f.get_tensor(k)
            missing, unexpected = vis.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"vision tower weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
            self.visual = vis.to(self.device).eval()
            for p in self.visual.parameters():
                p.requires_grad_(False)
        self.merge = int(getattr(self.config.vision_config, "spatial_merge_size", 2))

    def _load_vision_generic(self, snap: Path, index: dict, dtype: torch.dtype) -> None:
        """Vision tower (+ Gemma's projector into the LM space) of a non-Qwen3.8 backbone, from its safetensors shards."""
        from safetensors import safe_open

        def load(module, prefix: str):
            state = {}
            for shard in sorted({index[k] for k in index if k.startswith(prefix)}):
                with safe_open(str(snap / shard), framework="pt") as f:
                    for k in f.keys():
                        if k.startswith(prefix):
                            state[k[len(prefix):]] = f.get_tensor(k)
            missing, unexpected = module.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"{prefix} weights mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
            module = module.to(self.device).eval()
            for prm in module.parameters():
                prm.requires_grad_(False)
            return module

        if self.family == "qwen3_vl":
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
            self.visual = load(Qwen3VLVisionModel._from_config(self.config.vision_config, dtype=dtype), "model.visual.")
        elif self.family == "gemma4":
            from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel
            self.visual = load(Gemma4VisionModel._from_config(self.config.vision_config, dtype=dtype), "model.vision_tower.")
            self.vision_proj = load(Gemma4MultimodalEmbedder(self.config.vision_config, text_config(self.config)).to(dtype),
                                    "model.embed_vision.")
        else:
            raise ValueError(f"no vision loader for family {self.family!r}")

    @torch.no_grad()
    def _gemma_image_grids(self, images: list[Image.Image], batch_size: int = 32) -> list[torch.Tensor]:
        """Gemma 4: soft tokens per image in the LM input space, laid out as their (rows, cols) grid. The vision tower
        pools patches k x k and returns the valid tokens of a batch concatenated in image order (as get_image_features
        splits them: valid patches // k^2 per image); a token's grid cell is its patches' (y, x) position // k, row-major,
        which the layout check below verifies."""
        k = int(self.config.vision_config.pooling_kernel_size)
        grids = []
        for i in range(0, len(images), batch_size):
            chunk = [im.convert("RGB") for im in images[i:i + batch_size]]
            enc = self.processor.image_processor(images=chunk, return_tensors="pt")
            pv = enc["pixel_values"].to(self.device, self.dtype)
            pos = enc["image_position_ids"].to(self.device)
            feats = self.vision_proj(inputs_embeds=self.visual(pixel_values=pv, pixel_position_ids=pos).last_hidden_state)
            feats = feats.reshape(-1, self.hidden)
            valid = (pos != -1).all(-1)                                    # (B, patches)
            sizes = (valid.sum(-1) // (k * k)).tolist()
            for b, g in enumerate(torch.split(feats, sizes, dim=0)):
                vp = pos[b][valid[b]]
                cols = int(vp[:, 0].max()) // k + 1
                rows = int(vp[:, 1].max()) // k + 1
                if rows * cols != g.shape[0]:
                    raise RuntimeError(f"Gemma soft-token layout: {g.shape[0]} tokens for a {rows}x{cols} grid")
                grids.append(g.reshape(rows, cols, self.hidden))
        return grids

    # ── text ────────────────────────────────────────────────────────────────────────────────────────
    def token_ids(self, text: str, max_tokens: int | None = None) -> list[int]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return ids[:max_tokens] if max_tokens else ids

    @torch.no_grad()
    def text_embeddings(self, texts: list[str], max_tokens: int | None = None) -> list[torch.Tensor]:
        """Input-embedding rows for each text, (n_tokens, hidden) on self.device (no contextualisation)."""
        out = []
        for t in texts:
            ids = self.token_ids(t, max_tokens)
            if not ids:
                out.append(torch.zeros(0, self.hidden, dtype=self.dtype, device=self.device))
                continue
            out.append(self.embed(torch.tensor(ids, device=self.device)))
        return out

    @torch.no_grad()
    def image_grids(self, images: list[Image.Image], batch_size: int = 64) -> list[torch.Tensor]:
        """Merged vision tokens per image as (rows, cols, hidden) grids in the LM input space
        (640x480 -> 15x20, 480x480 -> 15x15 with patch 16 and merge 2)."""
        assert self.visual is not None, "Backbone loaded without the vision tower"
        if self.family == "gemma4":
            return self._gemma_image_grids(images)
        grids: list[torch.Tensor] = []
        for i in range(0, len(images), batch_size):
            chunk = [im.convert("RGB") for im in images[i:i + batch_size]]
            enc = self.processor.image_processor(images=chunk, return_tensors="pt")
            pv = enc["pixel_values"].to(self.device, self.dtype)
            thw = enc["image_grid_thw"].to(self.device)
            out = self.visual(pv, grid_thw=thw, return_dict=True)
            feats = out.pooler_output if hasattr(out, "pooler_output") else out
            if isinstance(feats, (tuple, list)):
                feats = torch.cat(list(feats), dim=0)
            sizes = (thw.prod(-1) // (self.merge ** 2)).tolist()
            for g, (t, h, w) in zip(torch.split(feats, sizes, dim=0), thw.tolist()):
                grids.append(g.reshape(t * h // self.merge, w // self.merge, self.hidden))
        return grids

    @staticmethod
    def pool_grid(grid: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        """(rows, cols, hidden) -> (out_rows*out_cols, hidden) by adaptive average pooling (row-major)."""
        x = grid.permute(2, 0, 1).unsqueeze(0).float()                # (1, H, rows, cols)
        y = F.adaptive_avg_pool2d(x, out_hw)                           # (1, H, r, c)
        return y.squeeze(0).permute(1, 2, 0).reshape(-1, grid.shape[-1]).to(grid.dtype)
