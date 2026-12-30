"""MementoCompressor: preference-conditioned Perceiver-style compression of one environment's step tokens into
M memory tokens in the backbone's input-embedding space (paper Sec. 5.2-5.3), plus the training-only relevance
head (Sec. 5.4 Stage 1).

Inputs per environment group (batch element):
  step_tokens (S, K, d_in)   K tokens per step (pooled ego cells, map cells, text tokens), fp16/bf16/f32
  step_mask   (S, K)         valid token slots (text tokens are padded)
  step_idx    (S,)           step index within the environment
  env_idx     scalar / (S,)  environment index in visit order
  pref_tokens (P, d_in), pref_mask (P,)
Outputs: memory (M, d_in) after the adapter, step attention mass (S,), relevance logits (S, n_classes).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CompressorConfig


class AttnPool(nn.Module):
    """One learned query attending over a token set -> one vector."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:  # x (B, P, d); mask (B, P) True = valid
        B = x.shape[0]
        kpm = None if mask is None else ~mask
        if kpm is not None:  # a fully-masked row would give NaNs
            empty = kpm.all(dim=1)
            if empty.any():
                kpm = kpm.clone()
                kpm[empty, 0] = False
        out, _ = self.attn(self.q.expand(B, -1, -1), x, x, key_padding_mask=kpm)
        return out[:, 0]


class MementoCompressor(nn.Module):
    def __init__(self, cfg: CompressorConfig):
        super().__init__()
        self.cfg = cfg
        d, d_in = cfg.d_model, cfg.d_in
        self.in_proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.pref_proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.pref_pool = AttnPool(d, cfg.n_heads)
        self.slot_embed = nn.Embedding(cfg.max_step_tokens, d)
        self.step_embed = nn.Embedding(cfg.max_steps_per_env, d)
        self.env_embed = nn.Embedding(cfg.max_envs, d)
        self.queries = nn.Parameter(torch.randn(cfg.tokens_per_env, d) * 0.02)
        self.pref_to_query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.cross_norm_q = nn.LayerNorm(d)
        self.cross_norm_kv = nn.LayerNorm(d)
        self.cross_ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(4 * d, d))
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, dim_feedforward=4 * d, dropout=cfg.dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.self_attn = nn.TransformerEncoder(layer, num_layers=cfg.n_self_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.adapter = nn.Linear(d, d_in)
        self.adapter_norm = nn.LayerNorm(d_in)
        # relevance head over [step summary ; preference]
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, cfg.n_classes))
        self.reset_adapter_scale(cfg.adapter_norm_target)

    def reset_adapter_scale(self, row_norm_target: float | None) -> None:
        """Make the adapter's LayerNorm emit vectors with the embedding table's mean row norm, so soft tokens start in
        the range the LM is used to (LayerNorm output has norm sqrt(d_in) by default)."""
        if row_norm_target:
            with torch.no_grad():
                self.adapter_norm.weight.fill_(row_norm_target / math.sqrt(self.cfg.d_in))
                self.adapter_norm.bias.zero_()

    # ── helpers ─────────────────────────────────────────────────────────────────────────────────────
    def encode_preference(self, pref_tokens: torch.Tensor, pref_mask: torch.Tensor | None) -> torch.Tensor:
        """(B, P, d_in) -> (B, d)"""
        return self.pref_pool(self.pref_proj(pref_tokens.float()), pref_mask)

    def encode_steps(self, step_tokens: torch.Tensor, step_mask: torch.Tensor, step_idx: torch.Tensor,
                     env_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, S, K, d_in) -> token features (B, S*K, d) and flat validity mask (B, S*K)."""
        B, S, K, _ = step_tokens.shape
        x = self.in_proj(step_tokens.float())                                   # (B, S, K, d)
        slots = self.slot_embed(torch.arange(K, device=x.device).clamp_max(self.cfg.max_step_tokens - 1))
        steps = self.step_embed(step_idx.long().clamp(0, self.cfg.max_steps_per_env - 1))  # (B, S, d)
        envs = self.env_embed(env_idx.long().clamp(0, self.cfg.max_envs - 1))             # (B, S, d) or (B, d)
        if envs.dim() == 2:
            envs = envs.unsqueeze(1).expand(-1, S, -1)
        x = x + slots.view(1, 1, K, -1) + (steps + envs).unsqueeze(2)
        return x.reshape(B, S * K, -1), step_mask.reshape(B, S * K)

    # ── forward ─────────────────────────────────────────────────────────────────────────────────────
    def forward(self, step_tokens: torch.Tensor, step_mask: torch.Tensor, step_idx: torch.Tensor, env_idx: torch.Tensor,
                pref_tokens: torch.Tensor, pref_mask: torch.Tensor | None = None, step_valid: torch.Tensor | None = None,
                need_head: bool = True) -> dict[str, Any]:
        """step_valid (B, S): which steps exist (padding over the step axis).  Returns dict with
        memory (B, M, d_in), attn (B, S), logits (B, S, n_classes), pref (B, d)."""
        B, S, K, _ = step_tokens.shape
        if step_valid is None:
            step_valid = step_mask.any(dim=-1)
        step_mask = step_mask & step_valid.unsqueeze(-1)
        z = self.encode_preference(pref_tokens, pref_mask)                          # (B, d)
        x, flat_mask = self.encode_steps(step_tokens, step_mask, step_idx, env_idx)  # (B, S*K, d)
        kpm = ~flat_mask
        empty = kpm.all(dim=1)
        if empty.any():
            kpm = kpm.clone()
            kpm[empty, 0] = False
        q = self.queries.unsqueeze(0) + self.pref_to_query(z).unsqueeze(1)          # (B, M, d)
        kv = self.cross_norm_kv(x)
        h, attn = self.cross_attn(self.cross_norm_q(q), kv, kv, key_padding_mask=kpm, need_weights=True, average_attn_weights=True)
        h = q + h
        h = h + self.cross_ff(h)
        h = self.self_attn(h)
        memory = self.adapter_norm(self.adapter(self.out_norm(h)))                   # (B, M, d_in)
        # step-level attention mass: average over queries, sum over the step's token slots
        attn_step = attn.mean(dim=1).reshape(B, S, K).sum(dim=-1)                   # (B, S)
        attn_step = attn_step * step_valid.float()
        out = {"memory": memory, "attn": attn_step, "pref": z}
        if need_head:
            tok = x.reshape(B, S, K, -1)
            m = step_mask.unsqueeze(-1).float()
            summary = (tok * m).sum(2) / m.sum(2).clamp_min(1.0)                       # (B, S, d)
            out["logits"] = self.head(torch.cat([summary, z.unsqueeze(1).expand(-1, S, -1)], dim=-1))
        return out

    # ── losses (Stage 1) ────────────────────────────────────────────────────────────────────────────
    def stage1_losses(self, out: dict[str, Any], labels: torch.Tensor, step_valid: torch.Tensor,
                      class_weights: torch.Tensor | None, lambda_attn: float) -> dict[str, torch.Tensor]:
        """labels (B, S) int in [0, n_classes); evidence classes (negative=2, positive=3) define the attention target."""
        logits = out["logits"]
        ce = F.cross_entropy(logits[step_valid], labels[step_valid].long(), weight=class_weights)
        target = ((labels >= 2) & step_valid).float()
        has_evidence = target.sum(dim=1) > 0
        if has_evidence.any():
            t = target[has_evidence] / target[has_evidence].sum(dim=1, keepdim=True)
            a = out["attn"][has_evidence].clamp_min(1e-8)
            attn_loss = -(t * a.log()).sum(dim=1).mean()
        else:
            attn_loss = logits.new_zeros(())
        return {"loss": ce + lambda_attn * attn_loss, "loss_ce": ce, "loss_attn": attn_loss}


def save_checkpoint(path, model: MementoCompressor, cfg: CompressorConfig, extra: dict | None = None) -> None:
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path, map_location="cpu") -> tuple[CompressorConfig, MementoCompressor, dict]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    cfg = CompressorConfig.from_dict(payload["config"])
    model = MementoCompressor(cfg)
    model.load_state_dict(payload["state_dict"])
    extra = {k: v for k, v in payload.items() if k not in ("config", "state_dict")}
    return cfg, model, extra
