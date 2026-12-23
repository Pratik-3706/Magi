"""Strictly zero-search standalone neural solver + sub-90ms CUDA-Graph RTX inference engine.

Zero tree search (no A*, MCTS, beam search, Kociemba, or simulator lookahead).
At every step, the model evaluates ONLY the current cube state `s_t` in one forward pass
(optionally averaged across balanced O_h 3D symmetries of `s_t` alone), then picks a move
directly from its internal Q-head + Policy-head with exact Abelian same-axis non-cancellation
masking and exact visited-state trajectory taboo.
"""

import math
import time
import torch
import torch.nn.functional as F

from src.cube.env import GPUCubeEnv
from src.cube.moves import MOVE_NAMES
from src.cube.symmetries import CUBIE_TO_COLOR_TOKENS
from src.models.magi_net import HistoryAdapter, MagiNet


# Move metadata for exact Abelian opposite-face non-cancellation (U/D=0, R/L=1, F/B=2)
# MOVE_NAMES order: U(0), U'(1), R(2), R'(3), F(4), F'(5), D(6), D'(7), L(8), L'(9), B(10), B'(11)
_MOVE_AXIS_LIST = [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
_MOVE_IS_HI_LIST = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
_MOVE_DELTA_LIST = [1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3]
_NORM4_LIST = [0, 1, 2, 1]


def _rms_norm_fast(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight, eps)
    rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return x * rms * weight


def _abelian_valid_mask_single(cur_axis: int, cur_q0: int, cur_q1: int, device: torch.device) -> torch.Tensor:
    """Exact Abelian non-cancellation mask (12,) bool banning R->R', R^3, U D U', U2 D U, etc.

    Allows BOTH U->D and D->U (never blocks valid commuting moves), while banning 100%
    of redundant same-axis cancellations.
    """
    valid = torch.ones(12, device=device, dtype=torch.bool)
    if cur_axis < 0:
        return valid
    old_steps = _NORM4_LIST[cur_q0] + _NORM4_LIST[cur_q1]
    for m in range(12):
        if _MOVE_AXIS_LIST[m] != cur_axis:
            continue
        hi = _MOVE_IS_HI_LIST[m]
        delta = _MOVE_DELTA_LIST[m]
        nq0 = (cur_q0 + (delta if hi == 0 else 0)) & 3
        nq1 = (cur_q1 + (delta if hi == 1 else 0)) & 3
        if (_NORM4_LIST[nq0] + _NORM4_LIST[nq1]) != (old_steps + 1):
            valid[m] = False
    return valid


def _abelian_update_single(cur_axis: int, cur_q0: int, cur_q1: int, action: int) -> tuple[int, int, int]:
    ax = _MOVE_AXIS_LIST[action]
    hi = _MOVE_IS_HI_LIST[action]
    delta = _MOVE_DELTA_LIST[action]
    if ax == cur_axis:
        nq0 = (cur_q0 + (delta if hi == 0 else 0)) & 3
        nq1 = (cur_q1 + (delta if hi == 1 else 0)) & 3
        return ax, nq0, nq1
    return ax, (delta if hi == 0 else 0) & 3, (delta if hi == 1 else 0) & 3


class FastMagiEngine:
    """Sub-90ms static-FP16/BF16 CUDA-Graph zero-search inference engine for MagiNet.

    Lossless algebraic & systems optimizations:
      1. Static FP16/BF16 weights (zero per-step FP32->FP16 dynamic autocast).
      2. Exact algebraic folding of `color_bag` (48x6) into `cubie_bag` (20x24) at load time.
      3. Single fused `[v_head, q_head, policy_head]` Linear GEMM.
      4. Collision-free 1-kernel `(max_steps, 54) uint8` GPU tensor taboo (zero Python loops).
      5. Exact branchless Abelian same-axis non-cancellation mask.
      6. `K_chunk = 4`-step `torch.cuda.CUDAGraph` replay (1 CPU sync every 4 moves).
    """

    def __init__(
        self,
        env: GPUCubeEnv,
        model: MagiNet,
        dtype: torch.dtype | None = None,
        chunk_steps: int = 4,
    ):
        self.env = env
        self.device = env.device
        self.chunk_steps = max(1, int(chunk_steps))
        self.num_bins = model.config.num_bins
        self.num_loops = model.config.num_loops
        self.hidden_dim = model.config.hidden_dim
        self.use_cuda_graph = self.device.type == "cuda"

        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype

        # 1. Exact algebraic fold of color_bag into cubie_bag: 0.000000 mathematical error
        w_folded = model.encoder.cubie_bag.weight.detach().to(self.device, dtype=torch.float32).clone()
        c_w = model.encoder.color_bag.weight.detach().to(self.device, dtype=torch.float32)
        toks = torch.from_numpy(CUBIE_TO_COLOR_TOKENS).to(self.device, dtype=torch.long)  # (480, 3)
        for col in range(3):
            valid = toks[:, col] >= 0
            w_folded[valid] += c_w[toks[valid, col]]
        self.folded_cubie_w = w_folded.to(self.dtype).contiguous()
        self.parity_emb_w = model.encoder.parity_emb.weight.detach().to(self.device, dtype=self.dtype).contiguous()
        self.out_norm_w = model.encoder.out_norm.weight.detach().to(self.device, dtype=self.dtype).contiguous()
        self.out_norm_eps = float(getattr(model.encoder.out_norm, "eps", 1e-6) or 1e-6)
        self.cubie_offsets = (torch.arange(20, device=self.device, dtype=torch.long) * 24).unsqueeze(0)

        # 2. Static looped SwiGLU weights in self.dtype
        self.loop_emb = model.loop_emb.detach().to(self.device, dtype=self.dtype).contiguous()
        self.anchor_scale = model.anchor_scale.detach().to(self.device, dtype=self.dtype).contiguous()
        self.blocks = []
        for blk in model.blocks:
            eps = float(getattr(blk.norm, "eps", 1e-6) or 1e-6)
            self.blocks.append((
                blk.norm.weight.detach().to(self.device, dtype=self.dtype).contiguous(),
                eps,
                blk.w_gate_up.weight.detach().to(self.device, dtype=self.dtype).contiguous(),
                blk.w_down.weight.detach().to(self.device, dtype=self.dtype).contiguous(),
                blk.gamma.detach().to(self.device, dtype=self.dtype).contiguous(),
            ))
        self.final_norm_w = model.final_norm.weight.detach().to(self.device, dtype=self.dtype).contiguous()
        self.final_norm_eps = float(getattr(model.final_norm, "eps", 1e-6) or 1e-6)

        # 3. Fused [v_head (27), q_head (12*27), policy_head (12)] -> single GEMM (363, D)
        self.fused_head_w = torch.cat([
            model.v_head.weight.detach(),
            model.q_head.weight.detach(),
            model.policy_head.weight.detach(),
        ], dim=0).to(self.device, dtype=self.dtype).contiguous()
        self.fused_head_b = torch.cat([
            model.v_head.bias.detach(),
            model.q_head.bias.detach(),
            model.policy_head.bias.detach(),
        ], dim=0).to(self.device, dtype=self.dtype).contiguous()

        # Constants for branchless scoring & Abelian masking
        self.bin_values = model.bin_values.detach().to(self.device, dtype=torch.float32).contiguous()
        self.parity_allowed = model.parity_allowed.detach().to(self.device).contiguous()
        self.move_axis = torch.tensor(_MOVE_AXIS_LIST, device=self.device, dtype=torch.long)
        self.move_is_hi = torch.tensor(_MOVE_IS_HI_LIST, device=self.device, dtype=torch.long)
        self.move_delta = torch.tensor(_MOVE_DELTA_LIST, device=self.device, dtype=torch.long)
        self.norm4 = torch.tensor(_NORM4_LIST, device=self.device, dtype=torch.long)
        self.ones12 = torch.ones(12, device=self.device, dtype=torch.bool)
        self.zeros13 = torch.zeros(13, device=self.device, dtype=torch.bool)
        self.twelve_const = torch.tensor(12, device=self.device, dtype=torch.long)

        # Cache of captured CUDAGraph bundles keyed by (num_syms, max_steps)
        self._graph_cache: dict[tuple[int, int], dict] = {}

    @torch.no_grad()
    def forward_folded(self, perms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact fast forward pass on (M, 54) uint8 perms -> (v_logits, q_logits, pi_logits, parity)."""
        corners, edges = self.env.extract_cubies(perms)
        cubies20 = torch.cat([corners, edges], dim=1)  # (M, 20)
        parity = self.env.corner_parity(corners)       # (M,)

        c_idx = cubies20 + self.cubie_offsets
        x0 = self.folded_cubie_w[c_idx].sum(dim=1) + self.parity_emb_w[parity]
        x0 = _rms_norm_fast(x0, self.out_norm_w, self.out_norm_eps)
        h = x0
        for t in range(self.num_loops):
            h = h + self.loop_emb[t] + self.anchor_scale[t] * x0
            for nw, eps, w_gu, w_dn, gam in self.blocks:
                z = _rms_norm_fast(h, nw, eps)
                gate, up = F.linear(z, w_gu).chunk(2, dim=-1)
                h = h + gam * F.linear(F.silu(gate) * up, w_dn)
        h = _rms_norm_fast(h, self.final_norm_w, self.final_norm_eps)

        fused = F.linear(h, self.fused_head_w, self.fused_head_b).float()
        B = perms.shape[0]
        nb = self.num_bins
        v_logits = fused[:, :nb]
        q_logits = fused[:, nb : nb + 12 * nb].view(B, 12, nb)
        pi_logits = fused[:, nb + 12 * nb :]
        return v_logits, q_logits, pi_logits, parity

    def _build_bundle(self, num_syms: int, max_steps: int) -> dict:
        """Allocate static GPU tensors and capture a `chunk_steps`-step CUDA Graph."""
        M = max(1, int(num_syms))
        sym_ids = self.env.get_sym_subset(M)
        sym_inv_m = self.env.sym_inv[sym_ids].contiguous()    # (M, 54) long
        sym_perm_m = self.env.sym_perm[sym_ids].contiguous()  # (M, 54) uint8
        sym_move_m = self.env.sym_move[sym_ids].contiguous()  # (M, 12) long
        log_m = math.log(M)

        buf = {
            "M": M,
            "max_steps": max_steps,
            "sym_inv_m": sym_inv_m,
            "sym_perm_m": sym_perm_m,
            "sym_move_m": sym_move_m,
            "log_m": log_m,
            "step_range": torch.arange(max_steps, device=self.device, dtype=torch.long),
            "cur_perm": torch.zeros(54, device=self.device, dtype=torch.uint8),
            "solved_flag": torch.zeros((), device=self.device, dtype=torch.bool),
            "step_idx": torch.zeros((), device=self.device, dtype=torch.long),
            "solve_step_out": torch.zeros((), device=self.device, dtype=torch.long),
            "cur_axis": torch.full((), -1, device=self.device, dtype=torch.long),
            "cur_q0": torch.zeros((), device=self.device, dtype=torch.long),
            "cur_q1": torch.zeros((), device=self.device, dtype=torch.long),
            "visited_perms": torch.full((max_steps, 54), 255, device=self.device, dtype=torch.uint8),
            "visited_actions": torch.full((max_steps,), 12, device=self.device, dtype=torch.long),
            "moves_out": torch.zeros(max_steps, device=self.device, dtype=torch.long),
            "est_d_out": torch.zeros(max_steps, device=self.device, dtype=torch.float32),
            "noise_table": torch.zeros((max_steps, 12), device=self.device, dtype=torch.float32),
            "stall_noise_table": torch.zeros((max_steps, 12), device=self.device, dtype=torch.float32),
            "policy_alpha": torch.tensor(0.65, device=self.device, dtype=torch.float32),
            "moe_mix": torch.tensor(0.5, device=self.device, dtype=torch.float32),
            "stall_enable": torch.tensor(0.0, device=self.device, dtype=torch.float32),
            "best_est_d": torch.tensor(99.0, device=self.device, dtype=torch.float32),
            "stall_cnt": torch.zeros((), device=self.device, dtype=torch.long),
            "zero_long": torch.zeros((), device=self.device, dtype=torch.long),
            "taboo_pad": torch.zeros(13, device=self.device, dtype=torch.bool),
        }

        def one_step():
            cur_perm = buf["cur_perm"]
            solved_flag = buf["solved_flag"]
            step_idx = buf["step_idx"]
            cur_axis = buf["cur_axis"]
            cur_q0 = buf["cur_q0"]
            cur_q1 = buf["cur_q1"]
            visited_perms = buf["visited_perms"]
            visited_actions = buf["visited_actions"]

            # 1. Build M balanced O_h views of cur_perm
            if M == 1:
                perms_m = cur_perm.unsqueeze(0)
            else:
                s_inv = cur_perm[sym_inv_m]
                perms_m = torch.gather(sym_perm_m, 1, s_inv.long())

            # 2. Fast folded static-dtype forward pass
            v_logits, q_logits, pi_logits, parity = self.forward_folded(perms_m)

            # 3. Parity-masked E[V], E[Q], and outlier-proof MoE Policy pooling
            v_mask = self.parity_allowed[parity]
            exp_v = (F.softmax(v_logits.masked_fill(~v_mask, -1e9), dim=-1) * self.bin_values).sum(dim=-1)
            q_mask = self.parity_allowed[1 - parity].unsqueeze(1)
            exp_q = (F.softmax(q_logits.masked_fill(~q_mask, -1e9), dim=-1) * self.bin_values).sum(dim=-1)
            log_pi = F.log_softmax(pi_logits, dim=-1)

            if M > 1:
                exp_q = torch.gather(exp_q, 1, sym_move_m)
                log_pi = torch.gather(log_pi, 1, sym_move_m)
                mean_q = exp_q.mean(dim=0)
                poe_lp = log_pi.mean(dim=0)
                moe_lp = torch.logsumexp(log_pi, dim=0) - log_m
                pooled_lp = (1.0 - buf["moe_mix"]) * poe_lp + buf["moe_mix"] * moe_lp
            else:
                mean_q = exp_q[0]
                pooled_lp = log_pi[0]

            est_d = exp_v.mean()
            safe_step = step_idx.clamp(max=max_steps - 1)
            step1d = safe_step.view(1)

            # Optional zero-search single-trajectory stall-escape watchdog
            improved = est_d < (buf["best_est_d"] - 0.15)
            buf["best_est_d"].copy_(torch.where(improved, est_d, buf["best_est_d"]))
            next_stall = torch.where(improved, buf["zero_long"], buf["stall_cnt"] + 1)
            is_stalled = next_stall >= 7
            stall_trigger = is_stalled.float() * buf["stall_enable"]
            buf["stall_cnt"].copy_(torch.where(is_stalled, buf["zero_long"], next_stall))

            step_noise = torch.index_select(buf["noise_table"], 0, step1d)[0]
            step_stall = torch.index_select(buf["stall_noise_table"], 0, step1d)[0]
            scores = (
                mean_q
                - buf["policy_alpha"] * pooled_lp
                + step_noise
                + stall_trigger * step_stall
            )

            # 4. Branchless exact Abelian same-axis non-cancellation mask
            same_ax = self.move_axis == cur_axis
            nq0 = (cur_q0 + self.move_delta * (1 - self.move_is_hi)) & 3
            nq1 = (cur_q1 + self.move_delta * self.move_is_hi) & 3
            old_steps = torch.index_select(self.norm4, 0, cur_q0.view(1))[0] + torch.index_select(self.norm4, 0, cur_q1.view(1))[0]
            new_steps = self.norm4[nq0] + self.norm4[nq1]
            valid_ab = (~same_ax) | (new_steps == (old_steps + 1))

            # 5. Branchless exact 1-kernel (max_steps, 54) GPU tensor taboo
            matched = (visited_perms == cur_perm.unsqueeze(0)).all(dim=-1)
            banned_idx = torch.where(matched, visited_actions, self.twelve_const)
            taboo_pad = buf["taboo_pad"]
            taboo_pad.zero_()
            taboo_pad.scatter_(0, banned_idx, matched)
            taboo_banned = taboo_pad[:12]

            valid_t = valid_ab & (~taboo_banned)
            valid_nb = ~taboo_banned
            final_valid = torch.where(
                valid_t.any(),
                valid_t,
                torch.where(valid_nb.any(), valid_nb, self.ones12),
            )

            # 6. Action selection & masked in-place state update
            action = scores.masked_fill(~final_valid, 1e9).argmin()
            act1d = action.view(1)
            active = (~solved_flag) & (step_idx < max_steps)
            row_mask = (buf["step_range"] == safe_step) & active

            visited_perms.copy_(torch.where(row_mask.unsqueeze(1), cur_perm.unsqueeze(0), visited_perms))
            visited_actions.copy_(torch.where(row_mask, action, visited_actions))
            buf["moves_out"].copy_(torch.where(row_mask, action, buf["moves_out"]))
            buf["est_d_out"].copy_(torch.where(row_mask, est_d, buf["est_d_out"]))

            move_perm = torch.index_select(self.env.moves, 0, act1d)[0]
            next_perm = torch.index_select(cur_perm, 0, move_perm)
            cur_perm.copy_(torch.where(active, next_perm, cur_perm))

            a_ax = torch.index_select(self.move_axis, 0, act1d)[0]
            a_hi = torch.index_select(self.move_is_hi, 0, act1d)[0]
            a_del = torch.index_select(self.move_delta, 0, act1d)[0]
            same_a = a_ax == cur_axis
            upd_q0 = torch.where(same_a, (cur_q0 + a_del * (1 - a_hi)) & 3, (a_del * (1 - a_hi)) & 3)
            upd_q1 = torch.where(same_a, (cur_q1 + a_del * a_hi) & 3, (a_del * a_hi) & 3)
            cur_axis.copy_(torch.where(active, a_ax, cur_axis))
            cur_q0.copy_(torch.where(active, upd_q0, cur_q0))
            cur_q1.copy_(torch.where(active, upd_q1, cur_q1))

            now_solved = (cur_perm == self.env.solved_perm).all()
            just_solved = active & now_solved
            buf["solve_step_out"].copy_(torch.where(just_solved, step_idx + 1, buf["solve_step_out"]))
            solved_flag.copy_(solved_flag | now_solved)
            step_idx.add_(active.long())

        def run_chunk():
            for _ in range(self.chunk_steps):
                one_step()

        buf["run_chunk"] = run_chunk
        buf["graph"] = None

        if self.use_cuda_graph:
            try:
                # Warmup on a dedicated stream before capturing CUDA Graph
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        buf["cur_perm"].copy_(self.env.solved_perm)
                        buf["solved_flag"].fill_(False)
                        buf["step_idx"].zero_()
                        buf["cur_axis"].fill_(-1)
                        buf["cur_q0"].zero_()
                        buf["cur_q1"].zero_()
                        buf["visited_perms"].fill_(255)
                        buf["visited_actions"].fill_(12)
                        run_chunk()
                torch.cuda.current_stream(self.device).wait_stream(s)
                torch.cuda.synchronize(self.device)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    run_chunk()
                torch.cuda.current_stream(self.device).wait_stream(s)
                torch.cuda.synchronize(self.device)
                buf["graph"] = g
            except Exception as e:
                print(f"[FastMagiEngine] CUDAGraph capture skipped ({e}); using eager static-{self.dtype}.")
                buf["graph"] = None

        return buf

    def _get_bundle(self, num_syms: int, max_steps: int) -> dict:
        key = (max(1, int(num_syms)), max(1, int(max_steps)))
        bundle = self._graph_cache.get(key)
        if bundle is None:
            bundle = self._build_bundle(*key)
            self._graph_cache[key] = bundle
        return bundle

    @torch.no_grad()
    def solve(
        self,
        current_state: torch.Tensor,
        target_state: torch.Tensor | None = None,
        max_steps: int = 80,
        num_syms: int = 8,
        policy_alpha: float = 0.65,
        restarts: int = 1,
        retry_noise: float = 0.12,
        moe_mix: float = 0.5,
        stall_escape: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        cur_perm = self.env.ensure_perms(current_state)[0]
        if target_state is not None:
            tgt_perm = self.env.ensure_perms(target_state)[0]
            start_rel = self.env.repaint(cur_perm.unsqueeze(0), tgt_perm.unsqueeze(0))[0]
        else:
            tgt_perm = self.env.solved_perm.clone()
            start_rel = cur_perm.clone()

        if bool(self.env.is_solved(start_rel).item()):
            return {
                "solved": True,
                "steps": 0,
                "moves": [],
                "move_names": [],
                "initial_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
                "target_colors": self.env.perm_to_colors(tgt_perm).cpu().tolist(),
                "final_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
                "pred_distances": [0.0],
                "attempts": 1,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        buf = self._get_bundle(num_syms, max_steps)
        buf["policy_alpha"].fill_(float(policy_alpha))
        buf["moe_mix"].fill_(float(moe_mix))
        buf["stall_enable"].fill_(1.0 if stall_escape else 0.0)
        n_chunks = (max_steps + self.chunk_steps - 1) // self.chunk_steps
        graph = buf["graph"]
        run_chunk = buf["run_chunk"]

        best_result = None
        for attempt in range(max(1, restarts)):
            buf["cur_perm"].copy_(start_rel)
            buf["solved_flag"].fill_(False)
            buf["step_idx"].zero_()
            buf["solve_step_out"].zero_()
            buf["cur_axis"].fill_(-1)
            buf["cur_q0"].zero_()
            buf["cur_q1"].zero_()
            buf["visited_perms"].fill_(255)
            buf["visited_actions"].fill_(12)
            buf["best_est_d"].fill_(99.0)
            buf["stall_cnt"].zero_()

            if attempt == 0:
                buf["noise_table"].zero_()
            else:
                buf["noise_table"].normal_(0.0, float(retry_noise))

            if stall_escape:
                buf["stall_noise_table"].normal_(0.0, 0.14)
            else:
                buf["stall_noise_table"].zero_()

            solved = False
            for _ in range(n_chunks):
                if graph is not None:
                    graph.replay()
                else:
                    run_chunk()
                if bool(buf["solved_flag"].item()):
                    solved = True
                    break

            steps_taken = int(buf["solve_step_out"].item()) if solved else max_steps
            moves_taken = buf["moves_out"][:steps_taken].cpu().tolist()
            pred_distances = [round(float(x), 2) for x in buf["est_d_out"][:steps_taken].cpu().tolist()]
            if solved:
                pred_distances.append(0.0)

            # Reconstruct final actual state (needed for non-solved / A->B reporting)
            if solved:
                final_actual = tgt_perm
            else:
                final_actual = cur_perm.clone()
                for m in moves_taken:
                    final_actual = final_actual[self.env.moves[m]]

            result = {
                "solved": solved,
                "steps": steps_taken,
                "moves": moves_taken,
                "move_names": [MOVE_NAMES[m] for m in moves_taken],
                "initial_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
                "target_colors": self.env.perm_to_colors(tgt_perm).cpu().tolist(),
                "final_colors": self.env.perm_to_colors(final_actual).cpu().tolist(),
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


class FastV36OpenEngine:
    """Zero-guard 1-view Magi v3.6 engine (HistoryAdapter + 4-step CUDA Graph on CUDA)."""

    def __init__(
        self,
        env: GPUCubeEnv,
        model: MagiNet,
        adapter: HistoryAdapter | None = None,
        penalty_scale: float = 20.0,
        dtype: torch.dtype | None = None,
        chunk_steps: int = 4,
    ):
        self.env = env
        self.device = env.device
        self.chunk_steps = max(1, int(chunk_steps))
        self.penalty_scale = float(penalty_scale)
        self.adapter = adapter.to(self.device).float().eval() if adapter is not None else None
        self.history_len = self.adapter.history_len if self.adapter is not None else 4
        self.pad_token = self.adapter.padding_token if self.adapter is not None else 12
        self.use_cuda_graph = self.device.type == "cuda"
        if dtype is None:
            dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
                torch.float16 if self.device.type == "cuda" else torch.float32
            )
        self.fast = FastMagiEngine(env, model, dtype=dtype, chunk_steps=self.chunk_steps)
        self._graph_cache: dict[int, dict] = {}

    def _build_bundle(self, max_steps: int) -> dict:
        pad_h = torch.full((1, self.history_len), self.pad_token, device=self.device, dtype=torch.long)
        buf = {
            "max_steps": max_steps,
            "pad_h": pad_h,
            "cur_perm": torch.zeros(54, device=self.device, dtype=torch.uint8),
            "h4": pad_h.clone(),
            "solved_flag": torch.zeros((), device=self.device, dtype=torch.bool),
            "step_idx": torch.zeros((), device=self.device, dtype=torch.long),
            "solve_step_out": torch.zeros((), device=self.device, dtype=torch.long),
            "moves_out": torch.zeros(max_steps, device=self.device, dtype=torch.long),
            "est_d_out": torch.zeros(max_steps, device=self.device, dtype=torch.float32),
            "step_range": torch.arange(max_steps, device=self.device, dtype=torch.long),
            "policy_alpha": torch.tensor(0.65, device=self.device, dtype=torch.float32),
            "graph": None,
        }

        def one_step():
            v_logits, q_logits, pi_logits, parity = self.fast.forward_folded(buf["cur_perm"].unsqueeze(0))
            v_mask = self.fast.parity_allowed[parity]
            est_d = (F.softmax(v_logits.masked_fill(~v_mask, -1e9), dim=-1) * self.fast.bin_values).sum(dim=-1)[0]
            q_mask = self.fast.parity_allowed[1 - parity].unsqueeze(1)
            exp_q = (F.softmax(q_logits.masked_fill(~q_mask, -1e9), dim=-1) * self.fast.bin_values).sum(dim=-1)[0]
            lp = F.log_softmax(pi_logits, dim=-1)[0]
            scores = buf["policy_alpha"] * lp - exp_q
            if self.adapter is not None:
                scores = scores - self.penalty_scale * torch.sigmoid(self.adapter(buf["h4"]))[0]
            action = scores.argmax()
            act1d = action.view(1)
            active = (~buf["solved_flag"]) & (buf["step_idx"] < max_steps)
            row_mask = (buf["step_range"] == buf["step_idx"].clamp(max=max_steps - 1)) & active
            buf["moves_out"].copy_(torch.where(row_mask, action, buf["moves_out"]))
            buf["est_d_out"].copy_(torch.where(row_mask, est_d, buf["est_d_out"]))

            new_h4 = torch.cat([buf["h4"][:, 1:], act1d.view(1, 1)], dim=1)
            buf["h4"].copy_(torch.where(active, new_h4, buf["h4"]))

            move_perm = torch.index_select(self.env.moves, 0, act1d)[0]
            next_perm = torch.index_select(buf["cur_perm"], 0, move_perm)
            buf["cur_perm"].copy_(torch.where(active, next_perm, buf["cur_perm"]))

            now_solved = (buf["cur_perm"] == self.env.solved_perm).all()
            just_solved = active & now_solved
            buf["solve_step_out"].copy_(torch.where(just_solved, buf["step_idx"] + 1, buf["solve_step_out"]))
            buf["solved_flag"].copy_(buf["solved_flag"] | now_solved)
            buf["step_idx"].add_(active.long())

        def run_chunk():
            for _ in range(self.chunk_steps):
                one_step()

        buf["run_chunk"] = run_chunk
        if self.use_cuda_graph:
            try:
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.no_grad(), torch.cuda.stream(s):
                    for _ in range(3):
                        buf["cur_perm"].copy_(self.env.solved_perm)
                        buf["h4"].copy_(buf["pad_h"])
                        buf["solved_flag"].fill_(False)
                        buf["step_idx"].zero_()
                        buf["solve_step_out"].zero_()
                        buf["moves_out"].zero_()
                        buf["est_d_out"].zero_()
                        run_chunk()
                torch.cuda.current_stream(self.device).wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(g, stream=s):
                    run_chunk()
                torch.cuda.current_stream(self.device).wait_stream(s)
                buf["graph"] = g
            except Exception:
                buf["graph"] = None
        return buf

    @torch.inference_mode()
    def solve(
        self,
        current_state: torch.Tensor,
        target_state: torch.Tensor | None = None,
        max_steps: int = 80,
        policy_alpha: float = 0.65,
    ) -> dict:
        t0 = time.perf_counter()
        cur_perm = self.env.ensure_perms(current_state)[0]
        if target_state is not None:
            tgt_perm = self.env.ensure_perms(target_state)[0]
            start_rel = self.env.repaint(cur_perm.unsqueeze(0), tgt_perm.unsqueeze(0))[0]
        else:
            tgt_perm = self.env.solved_perm.clone()
            start_rel = cur_perm.clone()

        if bool(self.env.is_solved(start_rel).item()):
            return {
                "solved": True,
                "steps": 0,
                "moves": [],
                "move_names": [],
                "initial_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
                "target_colors": self.env.perm_to_colors(tgt_perm).cpu().tolist(),
                "final_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
                "pred_distances": [0.0],
                "attempts": 1,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        buf = self._graph_cache.get(max_steps)
        if buf is None:
            buf = self._build_bundle(max_steps)
            self._graph_cache[max_steps] = buf

        buf["policy_alpha"].fill_(float(policy_alpha))
        buf["cur_perm"].copy_(start_rel)
        buf["h4"].copy_(buf["pad_h"])
        buf["solved_flag"].fill_(False)
        buf["step_idx"].zero_()
        buf["solve_step_out"].zero_()
        buf["moves_out"].zero_()
        buf["est_d_out"].zero_()

        solved = False
        graph = buf["graph"]
        run_chunk = buf["run_chunk"]
        for _ in range(0, max_steps, self.chunk_steps):
            if graph is not None:
                graph.replay()
            else:
                run_chunk()
            if bool(buf["solved_flag"].item()):
                solved = True
                break

        steps_taken = int(buf["solve_step_out"].item()) if solved else max_steps
        moves_taken = buf["moves_out"][:steps_taken].cpu().tolist()
        pred_distances = [round(float(x), 2) for x in buf["est_d_out"][:steps_taken].cpu().tolist()]
        if solved:
            pred_distances.append(0.0)
            final_actual = tgt_perm
        else:
            final_actual = cur_perm.clone()
            for m in moves_taken:
                final_actual = final_actual[self.env.moves[m]]

        return {
            "solved": solved,
            "steps": steps_taken,
            "moves": moves_taken,
            "move_names": [MOVE_NAMES[m] for m in moves_taken],
            "initial_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
            "target_colors": self.env.perm_to_colors(tgt_perm).cpu().tolist(),
            "final_colors": self.env.perm_to_colors(final_actual).cpu().tolist(),
            "pred_distances": pred_distances,
            "attempts": 1,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


class MagiSolver:
    """Standalone zero-search neural cube solver."""

    def __init__(
        self,
        env: GPUCubeEnv,
        model: MagiNet,
        fast: bool = False,
        adapter: HistoryAdapter | None = None,
        penalty_scale: float = 20.0,
    ):
        self.env = env
        self.model = model
        self.adapter = adapter.to(env.device).float().eval() if adapter is not None else None
        self.penalty_scale = float(penalty_scale)
        self._fast_enabled = bool(fast)
        self._fast_dtype: torch.dtype | None = None
        self._fast: FastMagiEngine | None = FastMagiEngine(env, model) if fast else None
        self._fast_open: FastV36OpenEngine | None = None

    def enable_fast(self, dtype: torch.dtype | None = None):
        """Build static FP16/BF16 + CUDA-Graph fast engine from current model weights."""
        self._fast_enabled = True
        self._fast_dtype = dtype
        self._fast = FastMagiEngine(self.env, self.model, dtype=dtype)
        self._fast_open = None

    @torch.no_grad()
    def score_single_state(
        self,
        rel_perm: torch.Tensor,
        num_syms: int = 8,
        policy_alpha: float = 0.65,
        moe_mix: float = 0.5,
    ) -> tuple[torch.Tensor, float]:
        """Score all 12 actions for ONE cube state `rel_perm` (54,) via a single forward pass."""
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
            m_map = self.env.sym_move[sym_ids]  # (M, 12)
            exp_q = torch.gather(exp_q, 1, m_map)
            log_pi = torch.gather(log_pi, 1, m_map)
            mean_q = exp_q.mean(dim=0)
            poe_lp = log_pi.mean(dim=0)
            moe_lp = torch.logsumexp(log_pi, dim=0) - math.log(sym_ids.shape[0])
            mean_log_pi = (1.0 - moe_mix) * poe_lp + moe_mix * moe_lp
        else:
            mean_q = exp_q[0]
            mean_log_pi = log_pi[0]

        est_dist = float(exp_v.mean().item())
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
        moe_mix: float = 0.5,
        stall_escape: bool = False,
        open_mode: bool = False,
    ) -> dict:
        """Solve a single cube (or transform `current_state -> target_state`) with ZERO search."""
        if open_mode:
            if self._fast_enabled:
                if self._fast_open is None:
                    self._fast_open = FastV36OpenEngine(
                        self.env,
                        self.model,
                        adapter=self.adapter,
                        penalty_scale=self.penalty_scale,
                        dtype=self._fast_dtype,
                    )
                return self._fast_open.solve(
                    current_state=current_state,
                    target_state=target_state,
                    max_steps=max_steps,
                    policy_alpha=policy_alpha,
                )
            t0 = time.perf_counter()
            cur_perm = self.env.ensure_perms(current_state)[0]
            if target_state is not None:
                tgt_perm = self.env.ensure_perms(target_state)[0]
                rel = self.env.repaint(cur_perm.unsqueeze(0), tgt_perm.unsqueeze(0))[0]
            else:
                tgt_perm = self.env.solved_perm.clone()
                rel = cur_perm.clone()
            actual = cur_perm.clone()
            hist_len = self.adapter.history_len if self.adapter is not None else 4
            pad_tok = self.adapter.padding_token if self.adapter is not None else 12
            h4 = torch.full((1, hist_len), pad_tok, device=self.env.device, dtype=torch.long)
            moves_taken: list[int] = []
            pred_distances: list[float] = []
            solved = bool(self.env.is_solved(rel).item())
            if solved:
                pred_distances.append(0.0)
            else:
                was_training = self.model.training
                self.model.eval()
                use_amp = self.env.device.type == "cuda"
                amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
                for _ in range(max_steps):
                    feats = self.env.extract_features(rel.unsqueeze(0))
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        out = self.model(feats)
                    exp_v = float(self.model.expected_value(out["v_logits"], feats["parity"])[0].item())
                    exp_q = self.model.expected_q(out["q_logits"], feats["parity"])[0]
                    log_pi = F.log_softmax(out["policy_logits"].float(), dim=-1)[0]
                    scores = policy_alpha * log_pi - exp_q
                    if self.adapter is not None:
                        scores = scores - self.penalty_scale * torch.sigmoid(self.adapter(h4))[0]
                    pred_distances.append(round(exp_v, 2))
                    action = int(scores.argmax().item())
                    moves_taken.append(action)
                    h4 = torch.cat([h4[:, 1:], torch.tensor([[action]], device=self.env.device, dtype=torch.long)], dim=1)
                    m_tensor = torch.tensor([action], device=self.env.device, dtype=torch.long)
                    rel = self.env.apply_moves(rel.unsqueeze(0), m_tensor)[0]
                    actual = self.env.apply_moves(actual.unsqueeze(0), m_tensor)[0]
                    if bool(self.env.is_solved(rel).item()):
                        solved = True
                        pred_distances.append(0.0)
                        break
                if was_training:
                    self.model.train()
            return {
                "solved": solved,
                "steps": len(moves_taken),
                "moves": moves_taken,
                "move_names": [MOVE_NAMES[m] for m in moves_taken],
                "initial_colors": self.env.perm_to_colors(cur_perm).cpu().tolist(),
                "target_colors": self.env.perm_to_colors(tgt_perm).cpu().tolist(),
                "final_colors": self.env.perm_to_colors(actual).cpu().tolist(),
                "pred_distances": pred_distances,
                "attempts": 1,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if self._fast is not None:
            return self._fast.solve(
                current_state=current_state,
                target_state=target_state,
                max_steps=max_steps,
                num_syms=num_syms,
                policy_alpha=policy_alpha,
                restarts=restarts,
                retry_noise=retry_noise,
                moe_mix=moe_mix,
                stall_escape=stall_escape,
            )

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
            cur_axis, cur_q0, cur_q1 = -1, 0, 0
            tried_from_hash: dict[int, set[int]] = {}
            moves_taken: list[int] = []
            pred_distances: list[float] = []
            solved = bool(self.env.is_solved(rel).item())
            best_est_d = 99.0
            stall_cnt = 0

            if solved:
                pred_distances.append(0.0)
            else:
                for _ in range(max_steps):
                    scores, est_d = self.score_single_state(
                        rel, num_syms=num_syms, policy_alpha=policy_alpha, moe_mix=moe_mix
                    )
                    pred_distances.append(round(est_d, 2))

                    if attempt > 0:
                        scores = scores + torch.randn_like(scores) * retry_noise

                    if stall_escape:
                        if est_d < best_est_d - 0.15:
                            best_est_d = est_d
                            stall_cnt = 0
                        else:
                            stall_cnt += 1
                            if stall_cnt >= 7:
                                scores = scores + torch.randn_like(scores) * 0.14
                                stall_cnt = 0

                    # 1. Exact Abelian same-axis non-cancellation mask (blocks R R', R^3, U D U', etc.)
                    valid = _abelian_valid_mask_single(cur_axis, cur_q0, cur_q1, self.env.device)

                    # 2. Single-trajectory visited-state taboo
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

                    action = int(scores.masked_fill(~valid, 1e9).argmin().item())
                    tried_from_hash.setdefault(h_val, set()).add(action)
                    moves_taken.append(action)

                    m_tensor = torch.tensor([action], device=self.env.device, dtype=torch.long)
                    rel = self.env.apply_moves(rel.unsqueeze(0), m_tensor)[0]
                    actual = self.env.apply_moves(actual.unsqueeze(0), m_tensor)[0]
                    cur_axis, cur_q0, cur_q1 = _abelian_update_single(cur_axis, cur_q0, cur_q1, action)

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

    Uses exact Abelian same-axis non-cancellation masking + visited-state taboo.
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

    # Vectorized Abelian same-axis state per cube
    cur_axis = torch.full((N,), -1, device=env.device, dtype=torch.long)
    cur_q0 = torch.zeros(N, device=env.device, dtype=torch.long)
    cur_q1 = torch.zeros(N, device=env.device, dtype=torch.long)
    move_axis = torch.tensor(_MOVE_AXIS_LIST, device=env.device, dtype=torch.long)
    move_is_hi = torch.tensor(_MOVE_IS_HI_LIST, device=env.device, dtype=torch.long)
    move_delta = torch.tensor(_MOVE_DELTA_LIST, device=env.device, dtype=torch.long)
    norm4 = torch.tensor(_NORM4_LIST, device=env.device, dtype=torch.long)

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

        # Exact vectorized Abelian same-axis non-cancellation mask
        ax = cur_axis[active_idx].unsqueeze(1)  # (M, 1)
        q0 = cur_q0[active_idx].unsqueeze(1)    # (M, 1)
        q1 = cur_q1[active_idx].unsqueeze(1)    # (M, 1)
        same_ax = move_axis.unsqueeze(0) == ax  # (M, 12)
        nq0 = (q0 + move_delta.unsqueeze(0) * (1 - move_is_hi.unsqueeze(0))) & 3
        nq1 = (q1 + move_delta.unsqueeze(0) * move_is_hi.unsqueeze(0)) & 3
        old_st = norm4[q0] + norm4[q1]
        new_st = norm4[nq0] + norm4[nq1]
        valid = (~same_ax) | (new_st == (old_st + 1))

        # Single-trajectory visited-state taboo
        if step > 0:
            prev_h = visited_hashes[active_idx, :step]     # (M, step)
            prev_a = visited_actions[active_idx, :step]    # (M, step)
            revisited = prev_h == cur_hashes.unsqueeze(1)  # (M, step)
            if revisited.any():
                r_rows, r_cols = torch.where(revisited)
                r_acts = prev_a[r_rows, r_cols]
                ok = r_acts >= 0
                valid[r_rows[ok], r_acts[ok]] = False
                if collect_hard_states:
                    loop_rows = torch.unique(r_rows)
                    hard_pool.append(active_states[loop_rows])
                all_bad = ~valid.any(dim=1)
                if all_bad.any():
                    valid[all_bad] = True

        actions = scores.masked_fill(~valid, 1e9).argmin(dim=1)
        visited_actions[active_idx, step] = actions

        next_states = env.apply_moves(active_states, actions)
        states[active_idx] = next_states

        a_ax = move_axis[actions]
        a_hi = move_is_hi[actions]
        a_del = move_delta[actions]
        same_a = a_ax == cur_axis[active_idx]
        cur_q0[active_idx] = torch.where(same_a, (cur_q0[active_idx] + a_del * (1 - a_hi)) & 3, (a_del * (1 - a_hi)) & 3)
        cur_q1[active_idx] = torch.where(same_a, (cur_q1[active_idx] + a_del * a_hi) & 3, (a_del * a_hi) & 3)
        cur_axis[active_idx] = a_ax

        newly_solved = env.is_solved(next_states)
        if newly_solved.any():
            ns_global = active_idx[newly_solved]
            solved_mask[ns_global] = True
            solve_steps[ns_global] = step + 1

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
