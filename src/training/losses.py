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
