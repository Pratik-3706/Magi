"""High-performance zero-search inference engines (Torch Folded/CUDA-Graph + ONNX INT8 Flash)."""

from __future__ import annotations

import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from maginet._cube import (
    CUBIE_TO_COLOR_TOKENS,
    MOVE_NAMES,
    MOVES,
    CubeEnv,
    extract_cubies_and_parity_cpu,
    repaint_cpu,
)
from maginet._model import HistoryAdapter, MagiNet

_MOVE_AXIS_LIST = [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
_MOVE_IS_HI_LIST = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
_MOVE_DELTA_LIST = [1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3]
_NORM4_LIST = [0, 1, 2, 1]


def _rms_norm_fast(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight, eps)
    rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return x * rms * weight


class FastTorchEngine:
    """Shared folded-embedding static-dtype engine supporting both guarded (1v/8x3/48x3) and 1v OPEN modes.

    All presets referencing the same safetensors checkpoint share ONE engine instance in RAM/VRAM.
    Uses 4-step CUDA Graphs automatically on CUDA and folded FP32 on CPU/MPS.
    """

    def __init__(
        self,
        env: CubeEnv,
        model: MagiNet,
        adapter: HistoryAdapter | None = None,
        penalty_scale: float = 20.0,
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
        self.adapter = adapter.to(self.device).float().eval() if adapter is not None else None
        self.penalty_scale = float(penalty_scale)
        self.history_len = self.adapter.history_len if self.adapter is not None else 4
        self.pad_token = self.adapter.padding_token if self.adapter is not None else 12

        if dtype is None:
            if self.device.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
        self.dtype = dtype

        # 1. Exact algebraic folding of color_bag into cubie_bag (0.0 mathematical error)
        w_folded = model.encoder.cubie_bag.weight.detach().to(self.device, dtype=torch.float32).clone()
        c_w = model.encoder.color_bag.weight.detach().to(self.device, dtype=torch.float32)
        toks = torch.from_numpy(CUBIE_TO_COLOR_TOKENS).to(self.device, dtype=torch.long)
        for col in range(3):
            valid = toks[:, col] >= 0
            w_folded[valid] += c_w[toks[valid, col]]
        self.folded_cubie_w = w_folded.to(self.dtype).contiguous()
        self.parity_emb_w = model.encoder.parity_emb.weight.detach().to(self.device, dtype=self.dtype).contiguous()
        self.out_norm_w = model.encoder.out_norm.weight.detach().to(self.device, dtype=self.dtype).contiguous()
        self.out_norm_eps = float(getattr(model.encoder.out_norm, "eps", 1e-6) or 1e-6)
        self.cubie_offsets = (torch.arange(20, device=self.device, dtype=torch.long) * 24).unsqueeze(0)

        # 2. Static looped SwiGLU trunk weights
        self.loop_emb = model.loop_emb.detach().to(self.device, dtype=self.dtype).contiguous()
        self.anchor_scale = model.anchor_scale.detach().to(self.device, dtype=self.dtype).contiguous()
        self.blocks = [
            (
                blk.norm.weight.detach().to(self.device, dtype=self.dtype).contiguous(),
                float(getattr(blk.norm, "eps", 1e-6) or 1e-6),
                blk.w_gate_up.weight.detach().to(self.device, dtype=self.dtype).contiguous(),
                blk.w_down.weight.detach().to(self.device, dtype=self.dtype).contiguous(),
                blk.gamma.detach().to(self.device, dtype=self.dtype).contiguous(),
            )
            for blk in model.blocks
        ]
        self.final_norm_w = model.final_norm.weight.detach().to(self.device, dtype=self.dtype).contiguous()
        self.final_norm_eps = float(getattr(model.final_norm, "eps", 1e-6) or 1e-6)

        # 3. Fused [v_head, q_head, policy_head] GEMM
        self.fused_head_w = torch.cat(
            [model.v_head.weight.detach(), model.q_head.weight.detach(), model.policy_head.weight.detach()],
            dim=0,
        ).to(self.device, dtype=self.dtype).contiguous()
        self.fused_head_b = torch.cat(
            [model.v_head.bias.detach(), model.q_head.bias.detach(), model.policy_head.bias.detach()],
            dim=0,
        ).to(self.device, dtype=self.dtype).contiguous()

        # Constants
        self.bin_values = model.bin_values.detach().to(self.device, dtype=torch.float32).contiguous()
        self.parity_allowed = model.parity_allowed.detach().to(self.device).contiguous()
        self.move_axis = torch.tensor(_MOVE_AXIS_LIST, device=self.device, dtype=torch.long)
        self.move_is_hi = torch.tensor(_MOVE_IS_HI_LIST, device=self.device, dtype=torch.long)
        self.move_delta = torch.tensor(_MOVE_DELTA_LIST, device=self.device, dtype=torch.long)
        self.norm4 = torch.tensor(_NORM4_LIST, device=self.device, dtype=torch.long)
        self.ones12 = torch.ones(12, device=self.device, dtype=torch.bool)
        self.twelve_const = torch.tensor(12, device=self.device, dtype=torch.long)

        self._guarded_cache: dict[tuple[int, int], dict] = {}
        self._open_cache: dict[int, dict] = {}

    @torch.inference_mode()
    def forward_folded(self, perms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        corners, edges = self.env.extract_cubies(perms)
        cubies20 = torch.cat([corners, edges], dim=1)
        parity = self.env.corner_parity(corners)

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
        b = perms.shape[0]
        nb = self.num_bins
        return fused[:, :nb], fused[:, nb : nb + 12 * nb].view(b, 12, nb), fused[:, nb + 12 * nb :], parity

    def _build_guarded_bundle(self, num_syms: int, max_steps: int) -> dict:
        m_views = max(1, int(num_syms))
        sym_ids = self.env.get_sym_subset(m_views)
        sym_inv_m = self.env.sym_inv[sym_ids].contiguous()
        sym_perm_m = self.env.sym_perm[sym_ids].contiguous()
        sym_move_m = self.env.sym_move[sym_ids].contiguous()
        log_m = math.log(m_views)

        buf = {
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
            "noise_table": torch.zeros((max_steps, 12), device=self.device, dtype=torch.float32),
            "policy_alpha": torch.tensor(0.65, device=self.device, dtype=torch.float32),
            "moe_mix": torch.tensor(0.5, device=self.device, dtype=torch.float32),
            "taboo_pad": torch.zeros(13, device=self.device, dtype=torch.bool),
            "graph": None,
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

            if m_views == 1:
                perms_m = cur_perm.unsqueeze(0)
            else:
                perms_m = torch.gather(sym_perm_m, 1, cur_perm[sym_inv_m].long())

            _, q_logits, pi_logits, parity = self.forward_folded(perms_m)
            q_mask = self.parity_allowed[1 - parity].unsqueeze(1)
            exp_q = (F.softmax(q_logits.masked_fill(~q_mask, -1e9), dim=-1) * self.bin_values).sum(dim=-1)
            log_pi = F.log_softmax(pi_logits, dim=-1)

            if m_views > 1:
                exp_q = torch.gather(exp_q, 1, sym_move_m)
                log_pi = torch.gather(log_pi, 1, sym_move_m)
                mean_q = exp_q.mean(dim=0)
                poe_lp = log_pi.mean(dim=0)
                moe_lp = torch.logsumexp(log_pi, dim=0) - log_m
                pooled_lp = (1.0 - buf["moe_mix"]) * poe_lp + buf["moe_mix"] * moe_lp
            else:
                mean_q = exp_q[0]
                pooled_lp = log_pi[0]

            safe_step = step_idx.clamp(max=max_steps - 1)
            step_noise = torch.index_select(buf["noise_table"], 0, safe_step.view(1))[0]
            scores = mean_q - buf["policy_alpha"] * pooled_lp + step_noise

            # Exact Abelian non-cancellation mask
            same_ax = self.move_axis == cur_axis
            nq0 = (cur_q0 + self.move_delta * (1 - self.move_is_hi)) & 3
            nq1 = (cur_q1 + self.move_delta * self.move_is_hi) & 3
            old_steps = torch.index_select(self.norm4, 0, cur_q0.view(1))[0] + torch.index_select(self.norm4, 0, cur_q1.view(1))[0]
            new_steps = self.norm4[nq0] + self.norm4[nq1]
            valid_ab = (~same_ax) | (new_steps == (old_steps + 1))

            # Exact visited-state trajectory taboo
            matched = (visited_perms == cur_perm.unsqueeze(0)).all(dim=-1)
            banned_idx = torch.where(matched, visited_actions, self.twelve_const)
            taboo_pad = buf["taboo_pad"]
            taboo_pad.zero_()
            taboo_pad.scatter_(0, banned_idx, matched)
            taboo_banned = taboo_pad[:12]

            valid_t = valid_ab & (~taboo_banned)
            valid_nb = ~taboo_banned
            final_valid = torch.where(valid_t.any(), valid_t, torch.where(valid_nb.any(), valid_nb, self.ones12))

            action = scores.masked_fill(~final_valid, 1e9).argmin()
            act1d = action.view(1)
            active = (~solved_flag) & (step_idx < max_steps)
            row_mask = (buf["step_range"] == safe_step) & active

            visited_perms.copy_(torch.where(row_mask.unsqueeze(1), cur_perm.unsqueeze(0), visited_perms))
            visited_actions.copy_(torch.where(row_mask, action, visited_actions))
            buf["moves_out"].copy_(torch.where(row_mask, action, buf["moves_out"]))

            move_perm = torch.index_select(self.env.moves, 0, act1d)[0]
            next_perm = torch.index_select(cur_perm, 0, move_perm)
            cur_perm.copy_(torch.where(active, next_perm, cur_perm))

            a_ax = torch.index_select(self.move_axis, 0, act1d)[0]
            a_hi = torch.index_select(self.move_is_hi, 0, act1d)[0]
            a_del = torch.index_select(self.move_delta, 0, act1d)[0]
            same_a = a_ax == cur_axis
            cur_axis.copy_(torch.where(active, a_ax, cur_axis))
            cur_q0.copy_(torch.where(active, torch.where(same_a, (cur_q0 + a_del * (1 - a_hi)) & 3, (a_del * (1 - a_hi)) & 3), cur_q0))
            cur_q1.copy_(torch.where(active, torch.where(same_a, (cur_q1 + a_del * a_hi) & 3, (a_del * a_hi) & 3), cur_q1))

            now_solved = (cur_perm == self.env.solved_perm).all()
            buf["solve_step_out"].copy_(torch.where(active & now_solved, step_idx + 1, buf["solve_step_out"]))
            solved_flag.copy_(solved_flag | now_solved)
            step_idx.add_(active.long())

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
                        buf["solved_flag"].fill_(False)
                        buf["step_idx"].zero_()
                        buf["cur_axis"].fill_(-1)
                        buf["cur_q0"].zero_()
                        buf["cur_q1"].zero_()
                        buf["visited_perms"].fill_(255)
                        buf["visited_actions"].fill_(12)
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

    def _build_open_bundle(self, max_steps: int) -> dict:
        pad_h = torch.full((1, self.history_len), self.pad_token, device=self.device, dtype=torch.long)
        buf = {
            "pad_h": pad_h,
            "cur_perm": torch.zeros(54, device=self.device, dtype=torch.uint8),
            "h4": pad_h.clone(),
            "solved_flag": torch.zeros((), device=self.device, dtype=torch.bool),
            "step_idx": torch.zeros((), device=self.device, dtype=torch.long),
            "solve_step_out": torch.zeros((), device=self.device, dtype=torch.long),
            "moves_out": torch.zeros(max_steps, device=self.device, dtype=torch.long),
            "step_range": torch.arange(max_steps, device=self.device, dtype=torch.long),
            "policy_alpha": torch.tensor(0.65, device=self.device, dtype=torch.float32),
            "graph": None,
        }

        def one_step():
            _, q_logits, pi_logits, parity = self.forward_folded(buf["cur_perm"].unsqueeze(0))
            q_mask = self.parity_allowed[1 - parity].unsqueeze(1)
            exp_q = (F.softmax(q_logits.masked_fill(~q_mask, -1e9), dim=-1) * self.bin_values).sum(dim=-1)[0]
            lp = F.log_softmax(pi_logits, dim=-1)[0]
            scores = buf["policy_alpha"] * lp - exp_q
            if self.adapter is not None:
                scores = scores - self.penalty_scale * torch.sigmoid(self.adapter(buf["h4"]))[0]
            action = scores.argmax()
            act1d = action.view(1)
            active = (~buf["solved_flag"]) & (buf["step_idx"] < max_steps)
            row_mask = (buf["step_range"] == buf["step_idx"].clamp(max=max_steps - 1)) & active
            buf["moves_out"].copy_(torch.where(row_mask, action, buf["moves_out"]))

            new_h4 = torch.cat([buf["h4"][:, 1:], act1d.view(1, 1)], dim=1)
            buf["h4"].copy_(torch.where(active, new_h4, buf["h4"]))

            move_perm = torch.index_select(self.env.moves, 0, act1d)[0]
            next_perm = torch.index_select(buf["cur_perm"], 0, move_perm)
            buf["cur_perm"].copy_(torch.where(active, next_perm, buf["cur_perm"]))

            now_solved = (buf["cur_perm"] == self.env.solved_perm).all()
            buf["solve_step_out"].copy_(torch.where(active & now_solved, buf["step_idx"] + 1, buf["solve_step_out"]))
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
    def solve_perm(
        self,
        start_perm_np: np.ndarray,
        target_perm_np: np.ndarray | None = None,
        *,
        open_mode: bool = False,
        num_syms: int = 8,
        restarts: int = 3,
        max_steps: int = 80,
        policy_alpha: float = 0.65,
        retry_noise: float = 0.12,
    ) -> tuple[bool, list[int], int, float]:
        """Solve a 54-sticker permutation; returns (solved, move_ids, attempts, elapsed_ms)."""
        t0 = time.perf_counter()
        cur_perm = torch.from_numpy(np.asarray(start_perm_np, dtype=np.uint8).copy()).to(self.device)
        if target_perm_np is not None:
            tgt_perm = torch.from_numpy(np.asarray(target_perm_np, dtype=np.uint8).copy()).to(self.device)
            start_rel = self.env.repaint(cur_perm.unsqueeze(0), tgt_perm.unsqueeze(0))[0]
        else:
            start_rel = cur_perm

        if bool(self.env.is_solved(start_rel).item()):
            return True, [], 1, (time.perf_counter() - t0) * 1000.0

        n_chunks = (max_steps + self.chunk_steps - 1) // self.chunk_steps

        if open_mode:
            buf = self._open_cache.get(max_steps)
            if buf is None:
                buf = self._build_open_bundle(max_steps)
                self._open_cache[max_steps] = buf
            buf["policy_alpha"].fill_(float(policy_alpha))
            buf["cur_perm"].copy_(start_rel)
            buf["h4"].copy_(buf["pad_h"])
            buf["solved_flag"].fill_(False)
            buf["step_idx"].zero_()
            buf["solve_step_out"].zero_()
            buf["moves_out"].zero_()

            solved = False
            for _ in range(n_chunks):
                if buf["graph"] is not None:
                    buf["graph"].replay()
                else:
                    buf["run_chunk"]()
                if bool(buf["solved_flag"].item()):
                    solved = True
                    break

            steps = int(buf["solve_step_out"].item()) if solved else max_steps
            moves = buf["moves_out"][:steps].cpu().tolist()
            return solved, moves, 1, (time.perf_counter() - t0) * 1000.0

        key = (num_syms, max_steps)
        buf = self._guarded_cache.get(key)
        if buf is None:
            buf = self._build_guarded_bundle(*key)
            self._guarded_cache[key] = buf
        buf["policy_alpha"].fill_(float(policy_alpha))

        best_moves: list[int] = []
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
            if attempt == 0:
                buf["noise_table"].zero_()
            else:
                buf["noise_table"].normal_(0.0, float(retry_noise))

            solved = False
            for _ in range(n_chunks):
                if buf["graph"] is not None:
                    buf["graph"].replay()
                else:
                    buf["run_chunk"]()
                if bool(buf["solved_flag"].item()):
                    solved = True
                    break

            steps = int(buf["solve_step_out"].item()) if solved else max_steps
            moves = buf["moves_out"][:steps].cpu().tolist()
            if solved:
                return True, moves, attempt + 1, (time.perf_counter() - t0) * 1000.0
            best_moves = moves

        return False, best_moves, max(1, restarts), (time.perf_counter() - t0) * 1000.0


class OnnxFlashEngine:
    """Compact 62.2 MB INT8 ONNX single-view 1v OPEN engine for fast CPU inference (`magi_flash`)."""

    def __init__(self, onnx_path: str | Path):
        p = Path(onnx_path)
        if p.suffix.lower() != ".onnx":
            raise ValueError(f"Expected .onnx artifact for OnnxFlashEngine, got {p.name!r}.")
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
        self._solved = np.arange(54, dtype=np.uint8)

    def solve_perm(
        self,
        start_perm_np: np.ndarray,
        target_perm_np: np.ndarray | None = None,
        *,
        max_steps: int = 80,
    ) -> tuple[bool, list[int], int, float]:
        t0 = time.perf_counter()
        rel = np.asarray(start_perm_np, dtype=np.uint8).copy()
        if target_perm_np is not None:
            rel = repaint_cpu(rel, target_perm_np)

        if np.array_equal(rel, self._solved):
            return True, [], 1, (time.perf_counter() - t0) * 1000.0

        h4 = np.full((1, 4), 12, dtype=np.int64)
        moves: list[int] = []
        solved = False
        for _ in range(max_steps):
            c20, par = extract_cubies_and_parity_cpu(rel)
            scores = self.session.run(
                ["scores"],
                {
                    "cubies20": c20[None, :],
                    "parity": np.array([par], dtype=np.int64),
                    "history4": h4,
                },
            )[0][0]
            if not np.isfinite(scores).all():
                raise FloatingPointError("Non-finite score produced by ONNX Flash engine.")
            action = int(np.argmax(scores))
            moves.append(action)
            h4[0, :3] = h4[0, 1:]
            h4[0, 3] = action
            rel = rel[MOVES[action]]
            if np.array_equal(rel, self._solved):
                solved = True
                break

        return solved, moves, 1, (time.perf_counter() - t0) * 1000.0
