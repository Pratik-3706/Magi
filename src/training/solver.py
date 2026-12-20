"""Strictly zero-search standalone neural solver + fast batched GPU rollout evaluator.

Zero tree search (no A*, MCTS, beam search, Kociemba, or simulator lookahead).
At every step, the model evaluates ONLY the current cube state `s_t` in one forward pass
(optionally averaged across O_h 3D symmetries of `s_t` alone), then picks a move directly
from its internal Q-head + Policy-head with canonical QTM masking and visited-state taboo.
"""

import time
import torch
import torch.nn.functional as F

from src.cube.env import GPUCubeEnv
from src.cube.moves import MOVE_NAMES
from src.models.magi_net import MagiNet


class MagiSolver:
    """Standalone zero-search neural cube solver."""

    def __init__(self, env: GPUCubeEnv, model: MagiNet):
        self.env = env
        self.model = model

    @torch.no_grad()
    def score_single_state(
        self,
        rel_perm: torch.Tensor,
        num_syms: int = 8,
        policy_alpha: float = 0.65,
    ) -> tuple[torch.Tensor, float]:
        """Score all 12 actions for ONE cube state `rel_perm` (54,) via a single forward pass.

        Returns:
            action_scores: (12,) float tensor (lower is better, estimated post-move distance)
            est_dist: float estimated QTM distance E[V(s)]
        """
        was_training = self.model.training
        self.model.eval()

        if num_syms <= 1:
            batch_perms = rel_perm.unsqueeze(0)
            sym_ids = None
        else:
            batch_perms, sym_ids = self.env.conjugate_all(rel_perm, num_syms=num_syms)

        feats = self.env.extract_features(batch_perms)
        use_amp = self.env.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = self.model(feats)

        exp_v = self.model.expected_value(out["v_logits"], feats["parity"])  # (M,)
        exp_q = self.model.expected_q(out["q_logits"], feats["parity"])      # (M, 12)
        log_pi = F.log_softmax(out["policy_logits"].float(), dim=-1)         # (M, 12)

        if sym_ids is not None:
            # Un-permute each symmetry's move axis back to the original cube frame:
            # move `a` in original frame corresponds to `sym_move[g, a]` in conjugated frame
            m_map = self.env.sym_move[sym_ids]  # (M, 12)
            exp_q = torch.gather(exp_q, 1, m_map)
            log_pi = torch.gather(log_pi, 1, m_map)

        mean_q = exp_q.mean(dim=0)        # (12,)
        mean_log_pi = log_pi.mean(dim=0)  # (12,)
        est_dist = float(exp_v.mean().item())

        # Joint Q + Policy score (lower = closer to solved)
        scores = mean_q - policy_alpha * mean_log_pi

        if was_training:
            self.model.train()
        return scores, est_dist

    @torch.no_grad()
    def solve(
        self,
        current_state: torch.Tensor,
        target_state: torch.Tensor | None = None,
        max_steps: int = 50,
        num_syms: int = 8,
        policy_alpha: float = 0.65,
        restarts: int = 1,
        retry_noise: float = 0.12,
    ) -> dict:
        """Solve a single cube (or transform `current_state -> target_state`) with ZERO search.

        Accepts either 0..54 permutation tensors or 0..5 color tensors.
        """
        t0 = time.perf_counter()
        cur_perm = self.env.ensure_perms(current_state)[0]
        if target_state is not None:
            tgt_perm = self.env.ensure_perms(target_state)[0]
            start_rel = self.env.repaint(cur_perm.unsqueeze(0), tgt_perm.unsqueeze(0))[0]
        else:
            tgt_perm = self.env.solved_perm.clone()
            start_rel = cur_perm.clone()

        best_result = None

        for attempt in range(max(1, restarts)):
            rel = start_rel.clone()
            actual = cur_perm.clone()
            prev_m = -1
            prev2_m = -1
            tried_from_hash: dict[int, set[int]] = {}
            moves_taken: list[int] = []
            pred_distances: list[float] = []
            solved = bool(self.env.is_solved(rel).item())

            if solved:
                pred_distances.append(0.0)
            else:
                for _ in range(max_steps):
                    scores, est_d = self.score_single_state(
                        rel, num_syms=num_syms, policy_alpha=policy_alpha
                    )
                    pred_distances.append(round(est_d, 2))

                    # On retry attempts, inject tiny temperature noise to explore a fresh neural path
                    if attempt > 0:
                        scores = scores + torch.randn_like(scores) * retry_noise

                    # 1. Inference-safe mask: ONLY ban immediate undo (R->R') and triple turn (R R->R).
                    #    NEVER ban opposite faces (D->U) during solving, since both orders are valid!
                    valid = torch.ones(12, device=self.env.device, dtype=torch.bool)
                    if prev_m >= 0:
                        valid[prev_m ^ 1] = False
                        if prev2_m == prev_m:
                            valid[prev_m] = False

                    # 2. Single-trajectory visited-state taboo (mathematically prevents infinite loops)
                    h_val = int(self.env.hash_states(rel)[0].item())
                    used = tried_from_hash.get(h_val)
                    if used:
                        for m_used in used:
                            valid[m_used] = False
                        if not valid.any():
                            valid[:] = True
                            for m_used in used:
                                valid[m_used] = False
                            if not valid.any():
                                valid[:] = True

                    masked_scores = scores.masked_fill(~valid, 1e9)
                    action = int(masked_scores.argmin().item())

                    tried_from_hash.setdefault(h_val, set()).add(action)
                    moves_taken.append(action)

                    m_tensor = torch.tensor([action], device=self.env.device, dtype=torch.long)
                    rel = self.env.apply_moves(rel.unsqueeze(0), m_tensor)[0]
                    actual = self.env.apply_moves(actual.unsqueeze(0), m_tensor)[0]
                    prev2_m = prev_m
                    prev_m = action

                    if bool(self.env.is_solved(rel).item()):
                        solved = True
                        pred_distances.append(0.0)
                        break

            result = {
                "solved": solved,
                "steps": len(moves_taken),
                "moves": moves_taken,
                "move_names": [MOVE_NAMES[m] for m in moves_taken],
                "initial_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
                "target_colors": self.env.perm_to_colors(tgt_perm).cpu().tolist(),
                "final_colors": self.env.perm_to_colors(actual).cpu().tolist(),
                "pred_distances": pred_distances,
                "attempts": attempt + 1,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

            if solved:
                return result
            if best_result is None or (
                result["pred_distances"] and result["pred_distances"][-1] < best_result["pred_distances"][-1]
            ):
                best_result = result

        return best_result


@torch.no_grad()
def batch_rollout_eval(
    env: GPUCubeEnv,
    model: MagiNet,
    depths: list[int],
    cubes_per_depth: int = 64,
    max_steps: int = 50,
    policy_alpha: float = 0.65,
    collect_hard_states: bool = True,
) -> dict:
    """Fast vectorized GPU zero-search evaluation across scramble depths.

    Also mines failed/looping trajectory states for On-Policy Loop-Healing!
    """
    was_training = model.training
    model.eval()
    use_amp = env.device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    all_starts = []
    all_depths = []
    max_d = max(depths)
    walks, _ = env.generate_canonical_walks(cubes_per_depth * len(depths), max_d)
    for idx, d in enumerate(depths):
        sl = slice(idx * cubes_per_depth, (idx + 1) * cubes_per_depth)
        all_starts.append(walks[sl, d])
        all_depths.append(torch.full((cubes_per_depth,), d, device=env.device, dtype=torch.long))

    states = torch.cat(all_starts, dim=0)     # (N, 54) uint8
    depth_vec = torch.cat(all_depths, dim=0)  # (N,)
    N = states.shape[0]

    solved_mask = env.is_solved(states)
    solve_steps = torch.zeros(N, device=env.device, dtype=torch.long)
    prev_m = torch.full((N,), -1, device=env.device, dtype=torch.long)
    prev2_m = torch.full((N,), -1, device=env.device, dtype=torch.long)

    # Track visited hashes & taken actions along each trajectory to detect/break loops
    visited_hashes = torch.empty((N, max_steps), device=env.device, dtype=torch.int64)
    visited_actions = torch.full((N, max_steps), -1, device=env.device, dtype=torch.long)
    hard_pool = []

    for step in range(max_steps):
        active_idx = torch.where(~solved_mask)[0]
        if active_idx.numel() == 0:
            break

        active_states = states[active_idx]
        cur_hashes = env.hash_states(active_states)
        visited_hashes[active_idx, step] = cur_hashes

        feats = env.extract_features(active_states)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(feats)

        exp_q = model.expected_q(out["q_logits"], feats["parity"])
        log_pi = F.log_softmax(out["policy_logits"].float(), dim=-1)
        scores = exp_q - policy_alpha * log_pi  # (M, 12)

        # Inference-safe mask: ban immediate undo (m ^ 1) and triple turn (m == prev == prev2) ONLY
        M = active_idx.shape[0]
        valid = torch.ones((M, 12), device=env.device, dtype=torch.bool)
        pm = prev_m[active_idx]
        p2m = prev2_m[active_idx]
        has_prev = pm >= 0
        if has_prev.any():
            rows = torch.where(has_prev)[0]
            valid[rows, pm[rows] ^ 1] = False
            is_dbl = has_prev & (pm == p2m)
            if is_dbl.any():
                d_rows = torch.where(is_dbl)[0]
                valid[d_rows, pm[d_rows]] = False

        # Single-trajectory visited-state taboo (vectorized across active cubes)
        if step > 0:
            prev_h = visited_hashes[active_idx, :step]     # (M, step)
            prev_a = visited_actions[active_idx, :step]    # (M, step)
            revisited = prev_h == cur_hashes.unsqueeze(1)  # (M, step)
            if revisited.any():
                # Mask out any action previously taken from this exact revisited state
                r_rows, r_cols = torch.where(revisited)
                r_acts = prev_a[r_rows, r_cols]
                ok = r_acts >= 0
                valid[r_rows[ok], r_acts[ok]] = False
                # Collect looping cubes for loop-healing training!
                if collect_hard_states:
                    loop_rows = torch.unique(r_rows)
                    hard_pool.append(active_states[loop_rows])
                # Safety fallback if all moves masked
                all_bad = ~valid.any(dim=1)
                if all_bad.any():
                    valid[all_bad] = True

        actions = scores.masked_fill(~valid, 1e9).argmin(dim=1)
        visited_actions[active_idx, step] = actions

        next_states = env.apply_moves(active_states, actions)
        states[active_idx] = next_states
        prev2_m[active_idx] = pm
        prev_m[active_idx] = actions

        newly_solved = env.is_solved(next_states)
        if newly_solved.any():
            ns_global = active_idx[newly_solved]
            solved_mask[ns_global] = True
            solve_steps[ns_global] = step + 1

    # Also mine unsolved end-states & mid-trajectory failures
    if collect_hard_states:
        unsolved_idx = torch.where(~solved_mask)[0]
        if unsolved_idx.numel() > 0:
            hard_pool.append(states[unsolved_idx])

    hard_states = torch.cat(hard_pool, dim=0) if hard_pool else torch.empty((0, 54), device=env.device, dtype=torch.uint8)

    by_depth = {}
    for d in depths:
        m = depth_vec == d
        s_m = solved_mask[m]
        rate = float(s_m.float().mean().item())
        avg_len = float(solve_steps[m][s_m].float().mean().item()) if s_m.any() else 0.0
        by_depth[int(d)] = {"solve_rate": round(rate * 100.0, 1), "avg_moves": round(avg_len, 2)}

    overall_rate = float(solved_mask.float().mean().item()) * 100.0

    if was_training:
        model.train()

    return {
        "overall_solve_rate": round(overall_rate, 1),
        "by_depth": by_depth,
        "hard_states": hard_states,
    }
