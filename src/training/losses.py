"""Distributional HL-Gauss, Bellman Q/V/Policy, and World-Model JEPA losses for MagiNet."""

import math
import torch
import torch.nn.functional as F


def hl_gauss_targets(
    values: torch.Tensor,
    num_bins: int = 27,
    sigma: float = 0.65,
) -> torch.Tensor:
    """Convert scalar distance targets (...,) in [0, num_bins-1] to smooth HL-Gauss bin probs.

    From Farebrother et al. (ICML 2024, "Stop Regressing"): categorical HL-Gauss targets
    dramatically outperform MSE for deep RL distance/value learning.
    """
    v = values.float().clamp(0.0, float(num_bins - 1))
    # Bin edges: [-0.5, 0.5, 1.5, ..., num_bins - 0.5]
    edges = torch.arange(num_bins + 1, device=v.device, dtype=torch.float32) - 0.5
    # Broadcast edges against v
    shape = (1,) * v.ndim + (num_bins + 1,)
    cdf = 0.5 * (1.0 + torch.erf((edges.view(shape) - v.unsqueeze(-1)) / (sigma * math.sqrt(2.0))))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=1e-7)
    return probs / probs.sum(dim=-1, keepdim=True)


def distributional_cross_entropy(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    """Cross-entropy between raw logits (..., C) and target probability distribution (..., C)."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


def parity_twohot_targets(
    values: torch.Tensor,
    parity: torch.Tensor,
    num_bins: int = 27,
    smooth_mix: float = 0.10,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Parity-aligned Two-Hot + gentle same-parity HL-Gauss smoothing.

    Eliminates fractional-distance quantization distortion while ensuring zero mass
    ever lands on impossible opposite-parity bins (matching inference parity masking).
    """
    p = parity.long()
    p_f = p.float()
    max_same = float((num_bins - 1) - ((num_bins - 1) % 2))  # 26 for even
    max_valid = torch.where(p == 0, torch.full_like(p_f, max_same), torch.full_like(p_f, float(num_bins - 2)))
    v = values.float().clamp(min=0.0)
    v = torch.maximum(v, p_f)
    v = torch.minimum(v, max_valid)

    # Exact two-hot weights on bracketing same-parity bins (spaced by 2)
    lo = torch.floor((v - p_f) * 0.5) * 2.0 + p_f
    lo = torch.minimum(lo, max_valid)
    hi = torch.minimum(lo + 2.0, max_valid)
    w_hi = torch.where(hi > lo, (v - lo) * 0.5, torch.zeros_like(v)).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi

    probs = torch.zeros(v.shape + (num_bins,), device=v.device, dtype=torch.float32)
    probs.scatter_add_(-1, lo.long().unsqueeze(-1), w_lo.unsqueeze(-1))
    probs.scatter_add_(-1, hi.long().unsqueeze(-1), w_hi.unsqueeze(-1))

    if smooth_mix > 0.0:
        hl = hl_gauss_targets(v, num_bins=num_bins, sigma=sigma)
        bins_mod = torch.arange(num_bins, device=v.device) % 2
        allowed = bins_mod.view((1,) * v.ndim + (num_bins,)) == p.unsqueeze(-1)
        hl = hl.masked_fill(~allowed, 0.0)
        hl = hl / hl.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        probs = (1.0 - smooth_mix) * probs + smooth_mix * hl
    return probs


def parity_distributional_ce(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
    parity: torch.Tensor,
    parity_allowed: torch.Tensor,
) -> torch.Tensor:
    """Parity-masked distributional cross-entropy matching exact inference support."""
    allowed = parity_allowed[parity.long()]
    masked_logits = logits.float().masked_fill(~allowed, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


def compute_world_model_loss(
    h_next_pred: torch.Tensor,
    cubie_logits: torch.Tensor,
    h_next_true: torch.Tensor,
    next_cubies20: torch.Tensor,
    jepa_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute next-cubie classification loss + JEPA latent cosine consistency loss."""
    # Next-cubie cross-entropy across all 20 physical pieces (each 24 orientation-states)
    ce = F.cross_entropy(cubie_logits.float().reshape(-1, 24), next_cubies20.long().reshape(-1))

    # Latent JEPA consistency: align predicted next thought vector with true next thought vector
    cos = F.cosine_similarity(h_next_pred.float(), h_next_true.detach().float(), dim=-1)
    jepa = (1.0 - cos).mean()

    total = ce + jepa_weight * jepa

    with torch.no_grad():
        preds = cubie_logits.argmax(dim=-1)  # (B, 20)
        cubie_acc = (preds == next_cubies20).float().mean().item()
        exact_cube_acc = (preds == next_cubies20).all(dim=-1).float().mean().item()

    return total, {
        "wm_ce": ce.item(),
        "wm_jepa": jepa.item(),
        "wm_cubie_acc": cubie_acc,
        "wm_exact_acc": exact_cube_acc,
    }
