"""MagiNet (Melchior, Balthasar & Casper) model definition and hardened safetensors-only loader.

Security invariants:
  - Strictly `.safetensors` only — NEVER uses `pickle` or `torch.load`.
  - Validates every metadata field and dimension bound before allocating tensors.
  - Verifies finite weights on load.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_ALLOWED_CONFIG_KEYS = frozenset({
    "name",
    "hidden_dim",
    "ffn_dim",
    "num_blocks",
    "num_loops",
    "num_bins",
    "grad_checkpoint",
})


@dataclass(frozen=True)
class MagiConfig:
    name: str = "full"
    hidden_dim: int = 1280
    ffn_dim: int = 2560
    num_blocks: int = 6
    num_loops: int = 2
    num_bins: int = 27
    grad_checkpoint: bool = False


def _validate_config(raw: Any) -> MagiConfig:
    if not isinstance(raw, dict):
        raise ValueError("Invalid checkpoint metadata: 'model_config' must be a JSON object.")
    unknown = set(raw.keys()) - _ALLOWED_CONFIG_KEYS
    if unknown:
        raise ValueError(f"Invalid checkpoint metadata: unexpected config keys {sorted(unknown)}.")

    def _bounded_int(key: str, default: int, lo: int, hi: int) -> int:
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
            raise ValueError(f"Invalid config value {key}={val!r}; expected int in [{lo}, {hi}].")
        return val

    name = str(raw.get("name", "full"))[:32]
    return MagiConfig(
        name=name,
        hidden_dim=_bounded_int("hidden_dim", 1280, 64, 4096),
        ffn_dim=_bounded_int("ffn_dim", 2560, 64, 16384),
        num_blocks=_bounded_int("num_blocks", 6, 1, 32),
        num_loops=_bounded_int("num_loops", 2, 1, 16),
        num_bins=_bounded_int("num_bins", 27, 2, 64),
        grad_checkpoint=False,
    )


def _make_rmsnorm(dim: int) -> nn.Module:
    if hasattr(nn, "RMSNorm"):
        return nn.RMSNorm(dim)
    return _FallbackRMSNorm(dim)


class _FallbackRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, init_scale: float = 0.15):
        super().__init__()
        self.norm = _make_rmsnorm(dim)
        self.w_gate_up = nn.Linear(dim, ffn_dim * 2, bias=False)
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)
        self.gamma = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        return x + self.gamma * self.w_down(F.silu(gate) * up)


class CubeInputEncoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.cubie_bag = nn.EmbeddingBag(20 * 24, hidden_dim, mode="sum")
        self.color_bag = nn.EmbeddingBag(48 * 6, hidden_dim, mode="sum")
        self.parity_emb = nn.Embedding(2, hidden_dim)
        self.out_norm = _make_rmsnorm(hidden_dim)
        self.register_buffer("cubie_offsets", torch.arange(20, dtype=torch.long) * 24, persistent=False)
        self.register_buffer("color_offsets", torch.arange(48, dtype=torch.long) * 6, persistent=False)

    def forward(self, cubies20: torch.Tensor, colors48: torch.Tensor, parity: torch.Tensor) -> torch.Tensor:
        c_idx = cubies20 + self.cubie_offsets.unsqueeze(0)
        f_idx = colors48 + self.color_offsets.unsqueeze(0)
        return self.out_norm(self.cubie_bag(c_idx) + self.color_bag(f_idx) + self.parity_emb(parity.long()))


class WorldModelHead(nn.Module):
    def __init__(self, hidden_dim: int, ffn_dim: int):
        super().__init__()
        self.move_emb = nn.Embedding(12, hidden_dim)
        self.block = SwiGLUBlock(hidden_dim, max(256, ffn_dim // 2), init_scale=0.2)
        self.norm = _make_rmsnorm(hidden_dim)
        self.cubie_head = nn.Linear(hidden_dim, 20 * 24)

    def forward(self, h: torch.Tensor, move_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_next = self.norm(self.block(h + self.move_emb(move_ids.long())))
        return h_next, self.cubie_head(h_next).view(-1, 20, 24)


class MagiNet(nn.Module):
    """Standalone Looped SwiGLU Rubik's Cube backbone (Melchior + Balthasar)."""

    def __init__(self, config: MagiConfig):
        super().__init__()
        self.config = config
        d = config.hidden_dim
        f_dim = config.ffn_dim

        self.encoder = CubeInputEncoder(d)
        self.blocks = nn.ModuleList([SwiGLUBlock(d, f_dim, init_scale=0.15) for _ in range(config.num_blocks)])
        self.loop_emb = nn.Parameter(torch.zeros(config.num_loops, d))
        self.anchor_scale = nn.Parameter(torch.full((config.num_loops,), 0.25))
        self.final_norm = _make_rmsnorm(d)

        # Melchior (distributional V/Q + world model) and Balthasar (policy)
        self.v_head = nn.Linear(d, config.num_bins)
        self.q_head = nn.Linear(d, 12 * config.num_bins)
        self.policy_head = nn.Linear(d, 12)
        self.wm_head = WorldModelHead(d, f_dim)

        bins = torch.arange(config.num_bins, dtype=torch.float32)
        self.register_buffer("bin_values", bins, persistent=False)
        even_mask = (torch.arange(config.num_bins) % 2) == 0
        self.register_buffer("parity_allowed", torch.stack([even_mask, ~even_mask], dim=0), persistent=False)

    def encode_latent(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        x0 = self.encoder(features["cubies20"], features["colors48"], features["parity"])
        h = x0
        for t in range(self.config.num_loops):
            h = h + self.loop_emb[t] + self.anchor_scale[t] * x0
            for block in self.blocks:
                h = block(h)
        return self.final_norm(h)

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self.encode_latent(features)
        b = h.shape[0]
        return {
            "h": h,
            "v_logits": self.v_head(h),
            "q_logits": self.q_head(h).view(b, 12, self.config.num_bins),
            "policy_logits": self.policy_head(h),
        }

    def expected_value(self, v_logits: torch.Tensor, parity: torch.Tensor | None = None) -> torch.Tensor:
        logits = v_logits.float()
        if parity is not None:
            logits = logits.masked_fill(~self.parity_allowed[parity.long()], -1e9)
        return (F.softmax(logits, dim=-1) * self.bin_values).sum(dim=-1)

    def expected_q(self, q_logits: torch.Tensor, parity: torch.Tensor | None = None) -> torch.Tensor:
        logits = q_logits.float()
        if parity is not None:
            logits = logits.masked_fill(~self.parity_allowed[1 - parity.long()].unsqueeze(1), -1e9)
        return (F.softmax(logits, dim=-1) * self.bin_values).sum(dim=-1)


class HistoryAdapter(nn.Module):
    """Casper: 125K-parameter 4-move learned anti-loop history adapter."""

    def __init__(self, num_tokens: int = 13, emb_dim: int = 24, history_len: int = 4):
        super().__init__()
        self.history_len = history_len
        self.padding_token = num_tokens - 1
        self.embedding = nn.Embedding(num_tokens, emb_dim)
        self.network = nn.Sequential(
            nn.Linear(history_len * emb_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 12),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.network(self.embedding(history).flatten(1))


def load_safetensors_checkpoint(
    path: str | os.PathLike[str],
    device: torch.device,
) -> tuple[MagiNet, HistoryAdapter | None, float, dict[str, Any]]:
    """Load a MagiNet `.safetensors` checkpoint strictly without pickle."""
    p = Path(path)
    if p.suffix.lower() != ".safetensors":
        raise ValueError(
            f"Refusing to load {p.name!r}: only `.safetensors` checkpoints are permitted "
            "(pickle/legacy `.pt` loading is disabled for security)."
        )
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")

    from safetensors import safe_open

    raw_tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, Any] = {}
    with safe_open(str(p), framework="pt", device="cpu") as f:
        raw_meta = f.metadata() or {}
        for k in f.keys():
            t = f.get_tensor(k)
            if not torch.isfinite(t).all().item():
                raise ValueError(f"Corrupt checkpoint: non-finite values in tensor {k!r}.")
            raw_tensors[k] = t

    for k, v in raw_meta.items():
        if k == "format":
            continue
        try:
            meta[k] = json.loads(v)
        except Exception:
            meta[k] = v

    cfg = _validate_config(meta.get("model_config"))
    model = MagiNet(cfg)

    if any(k.startswith("backbone.") for k in raw_tensors):
        backbone_state = {
            k[len("backbone.") :]: v
            for k, v in raw_tensors.items()
            if k.startswith("backbone.")
        }
        adapter_state = {
            k[len("adapter.") :]: v
            for k, v in raw_tensors.items()
            if k.startswith("adapter.")
        }
    else:
        backbone_state = raw_tensors
        adapter_state = {}

    model.load_state_dict(backbone_state, strict=True)
    model = model.to(device).eval()
    model.requires_grad_(False)

    adapter: HistoryAdapter | None = None
    penalty_scale = 20.0
    if adapter_state:
        hist_len = int(meta.get("history_length", 4))
        pad_tok = int(meta.get("padding_token", 12))
        if hist_len != 4 or pad_tok != 12:
            raise ValueError(f"Unsupported HistoryAdapter config: history_length={hist_len}, padding_token={pad_tok}.")
        ps = float(meta.get("penalty_scale", 20.0))
        if not math.isfinite(ps) or not (0.0 <= ps <= 1000.0):
            raise ValueError(f"Invalid penalty_scale in checkpoint metadata: {ps!r}.")
        penalty_scale = ps
        adapter = HistoryAdapter(num_tokens=pad_tok + 1, emb_dim=24, history_len=hist_len)
        adapter.load_state_dict(adapter_state, strict=True)
        adapter = adapter.to(device).float().eval()
        adapter.requires_grad_(False)

    return model, adapter, penalty_scale, meta
