"""MagiNet: Standalone Physics-Coupled Looped SwiGLU Rubik's Cube Solver.

Original standalone architecture (zero LLMs, zero external search algorithms):
  1. Exact Group-Relative Repaint Front-End (`rel = inv(target)[current]`):
     Unifies scrambled->solved, solved->scrambled, and random A->B into one problem.
  2. Zero-Allocation Cubie + Color + QTM-Parity Input Encoder via fused EmbeddingBags.
  3. Looped Pre-RMSNorm SwiGLU Thinking Core with LayerScale & input-anchor re-injection
     (achieves 12-16 effective residual layers inside a 4 GB RTX 2050 VRAM budget).
  4. Four Synergistic Heads:
     - `v_head`:      27-bin categorical QTM distance distribution (0..26)
     - `q_head`:      All-12-action post-move distance distributions (12 x 27) in 1 pass
     - `policy_head`: Optimal-move logits (12)
     - `wm_head`:     Decoupled latent cube-physics predictor (20 x 24 next cubies + JEPA)
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class MagiConfig:
    name: str = "fast"
    hidden_dim: int = 384
    ffn_dim: int = 1024
    num_blocks: int = 4
    num_loops: int = 3
    num_bins: int = 27          # QTM distances 0..26
    grad_checkpoint: bool = False


PRESETS: dict[str, MagiConfig] = {
    # ~5.5M params, 12 effective layers, ~0.35 GB VRAM -> fast local iteration & validation
    "fast": MagiConfig(
        name="fast",
        hidden_dim=384,
        ffn_dim=1024,
        num_blocks=4,
        num_loops=3,
        grad_checkpoint=False,
    ),
    # ~24M params, 15 effective layers, ~0.75 GB VRAM -> strong mid-size RTX 2050 solver
    "medium": MagiConfig(
        name="medium",
        hidden_dim=768,
        ffn_dim=1792,
        num_blocks=5,
        num_loops=3,
        grad_checkpoint=True,
    ),
    # ~66M params, 12 effective layers, ~1.3 GB VRAM -> 50-100M target tuned for 4 GB RTX 2050
    "full": MagiConfig(
        name="full",
        hidden_dim=1280,
        ffn_dim=2560,
        num_blocks=6,
        num_loops=2,
        grad_checkpoint=True,
    ),
    # ~92M params, 12 effective layers, ~1.7 GB VRAM -> upper 50-100M scale
    "xl": MagiConfig(
        name="xl",
        hidden_dim=1536,
        ffn_dim=3072,
        num_blocks=6,
        num_loops=2,
        grad_checkpoint=True,
    ),
}


def make_rmsnorm(dim: int) -> nn.Module:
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
    """Pre-RMSNorm SwiGLU residual block with learnable LayerScale for stable looped depth."""

    def __init__(self, dim: int, ffn_dim: int, init_scale: float = 0.15):
        super().__init__()
        self.norm = make_rmsnorm(dim)
        self.w_gate_up = nn.Linear(dim, ffn_dim * 2, bias=False)
        self.w_down = nn.Linear(ffn_dim, dim, bias=False)
        self.gamma = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        out = self.w_down(F.silu(gate) * up)
        return x + self.gamma * out


class CubeInputEncoder(nn.Module):
    """Zero-allocation geometric encoder via fused EmbeddingBags.

    Mathematically identical to Linear(480 + 288 + 2, D) on one-hot features,
    without ever materializing large float one-hot tensors on GPU memory.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        # 20 cubie slots x 24 states = 480 unique (slot, piece+orientation) tokens
        self.cubie_bag = nn.EmbeddingBag(20 * 24, hidden_dim, mode="sum")
        # 48 non-center sticker slots x 6 colors = 288 unique (slot, color) tokens
        self.color_bag = nn.EmbeddingBag(48 * 6, hidden_dim, mode="sum")
        # Exact QTM distance parity bit (0 = even, 1 = odd)
        self.parity_emb = nn.Embedding(2, hidden_dim)
        self.out_norm = make_rmsnorm(hidden_dim)

        self.register_buffer("cubie_offsets", torch.arange(20, dtype=torch.long) * 24, persistent=False)
        self.register_buffer("color_offsets", torch.arange(48, dtype=torch.long) * 6, persistent=False)

        # Clean small init so summed bags start at unit variance
        nn.init.normal_(self.cubie_bag.weight, std=(20.0 ** -0.5) * 0.5)
        nn.init.normal_(self.color_bag.weight, std=(48.0 ** -0.5) * 0.5)
        nn.init.normal_(self.parity_emb.weight, std=0.1)

    def forward(
        self,
        cubies20: torch.Tensor,
        colors48: torch.Tensor,
        parity: torch.Tensor,
    ) -> torch.Tensor:
        c_idx = cubies20 + self.cubie_offsets.unsqueeze(0)
        f_idx = colors48 + self.color_offsets.unsqueeze(0)
        x = self.cubie_bag(c_idx) + self.color_bag(f_idx) + self.parity_emb(parity.long())
        return self.out_norm(x)


class WorldModelHead(nn.Module):
    """Decoupled physics head: predicts next latent state + 20 next cubies given (h, move)."""

    def __init__(self, hidden_dim: int, ffn_dim: int):
        super().__init__()
        self.move_emb = nn.Embedding(12, hidden_dim)
        self.block = SwiGLUBlock(hidden_dim, max(256, ffn_dim // 2), init_scale=0.2)
        self.norm = make_rmsnorm(hidden_dim)
        self.cubie_head = nn.Linear(hidden_dim, 20 * 24)

    def forward(self, h: torch.Tensor, move_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = h + self.move_emb(move_ids.long())
        h_next = self.norm(self.block(z))
        cubie_logits = self.cubie_head(h_next).view(-1, 20, 24)
        return h_next, cubie_logits


class MagiNet(nn.Module):
    """Standalone Looped SwiGLU Rubik's Cube AI with Policy, Value, All-Action Q, and World Model."""

    def __init__(self, config: MagiConfig | None = None):
        super().__init__()
        self.config = config or PRESETS["fast"]
        D = self.config.hidden_dim
        F_dim = self.config.ffn_dim

        self.encoder = CubeInputEncoder(D)

        # Shared thinking core looped K times
        self.blocks = nn.ModuleList(
            [SwiGLUBlock(D, F_dim, init_scale=0.15) for _ in range(self.config.num_blocks)]
        )
        self.loop_emb = nn.Parameter(torch.randn(self.config.num_loops, D) * 0.02)
        self.anchor_scale = nn.Parameter(torch.full((self.config.num_loops,), 0.25))
        self.final_norm = make_rmsnorm(D)

        # Solver heads
        self.v_head = nn.Linear(D, self.config.num_bins)
        self.q_head = nn.Linear(D, 12 * self.config.num_bins)
        self.policy_head = nn.Linear(D, 12)

        # Decoupled cube-physics head
        self.wm_head = WorldModelHead(D, F_dim)

        # Static bin support [0, 1, ..., 26] and even/odd parity masks
        bins = torch.arange(self.config.num_bins, dtype=torch.float32)
        self.register_buffer("bin_values", bins, persistent=False)
        # parity_allowed[p, b] is True iff (b % 2 == p)
        even_mask = (torch.arange(self.config.num_bins) % 2) == 0
        self.register_buffer("parity_allowed", torch.stack([even_mask, ~even_mask], dim=0), persistent=False)

    def _run_one_loop(self, h: torch.Tensor, x0: torch.Tensor, loop_idx: int) -> torch.Tensor:
        h = h + self.loop_emb[loop_idx] + self.anchor_scale[loop_idx] * x0
        for block in self.blocks:
            h = block(h)
        return h

    def encode_latent(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        x0 = self.encoder(features["cubies20"], features["colors48"], features["parity"])
        h = x0
        use_ckpt = self.config.grad_checkpoint and self.training and torch.is_grad_enabled()
        for t in range(self.config.num_loops):
            if use_ckpt:
                h = checkpoint(self._run_one_loop, h, x0, t, use_reentrant=False)
            else:
                h = self._run_one_loop(h, x0, t)
        return self.final_norm(h)

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run a single forward pass returning latent `h` + V/Q/Policy predictions."""
        h = self.encode_latent(features)
        B = h.shape[0]
        v_logits = self.v_head(h)                                        # (B, 27)
        q_logits = self.q_head(h).view(B, 12, self.config.num_bins)      # (B, 12, 27)
        policy_logits = self.policy_head(h)                              # (B, 12)
        return {
            "h": h,
            "v_logits": v_logits,
            "q_logits": q_logits,
            "policy_logits": policy_logits,
        }

    def predict_world(
        self,
        h: torch.Tensor,
        move_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict resulting latent representation & 20 next cubie states after applying `move_ids`."""
        return self.wm_head(h, move_ids)

    def expected_value(self, v_logits: torch.Tensor, parity: torch.Tensor | None = None) -> torch.Tensor:
        """Compute expected QTM distance E[V(s)] from 27-bin logits (with optional parity mask)."""
        logits = v_logits.float()
        if parity is not None:
            allowed = self.parity_allowed[parity.long()]  # (B, 27)
            logits = logits.masked_fill(~allowed, -1e9)
        probs = F.softmax(logits, dim=-1)
        return (probs * self.bin_values).sum(dim=-1)

    def expected_q(self, q_logits: torch.Tensor, parity: torch.Tensor | None = None) -> torch.Tensor:
        """Compute expected post-move QTM distance E[Q(s, a)] for all 12 actions in 1 pass."""
        logits = q_logits.float()
        if parity is not None:
            # Every QTM turn flips parity: next_parity = 1 - parity
            next_parity = 1 - parity.long()
            allowed = self.parity_allowed[next_parity].unsqueeze(1)  # (B, 1, 27)
            logits = logits.masked_fill(~allowed, -1e9)
        probs = F.softmax(logits, dim=-1)
        return (probs * self.bin_values).sum(dim=-1)  # (B, 12)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class HistoryAdapter(nn.Module):
    """123K-parameter 4-move history adapter for unmasked Magi v3.6 1v OPEN inference."""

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
