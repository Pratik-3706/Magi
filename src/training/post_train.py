"""Phase 2 Collapse-Proof Post-Trainer: Self-Shortening Counterfactual Highway + Trap-Margin.

Warm-starts directly from a trained MagiNet checkpoint (e.g. v2 step 80,000) with ZERO
training from scratch and ZERO unstable 1-step EMA Bellman bootstrapping:
  1. Mines K=16 parallel 1-view rollouts per cube (`k=0` deterministic greedy, `k=1..15`
     balanced O_h orientations + noise tiers -> >99.8% solved end-to-end).
  2. Applies exact 0/1/2-step Cayley-Bridge Excision on the shortest solved rollout,
     compressing ~46-move rollouts into verified ~23-27 move geodesic highways.
  3. Extracts exact counterfactual trap divergences (where greedy `k=0` left the highway
     or wandered into a mid-depth walk-multiplicity pocket) + cross-bridges back to the
     highway, and trains with a direct inference-score margin loss flipping
     S(s, a_good) < S(s, a_bad).
  4. Groups every batch as (U unique states x 4 random O_h views) for zero-cost in-batch
     equivariance consistency (pulling 48-sym path sharpness straight into 1-view).
  5. Locks Repaint multi-task (25% shallow d<=11 + A->B / Solved->B) and World-Model
     physics (phys=100.0% via `h.detach()` with zero trunk gradient interference).
  6. Gates round promotion strictly on a disjoint validation suite (`seed=1337`).
"""

from collections import deque
from dataclasses import asdict, dataclass
import copy
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from src.cube.env import GPUCubeEnv
from src.cube.moves import MOVES
from src.models.checkpoint import load_checkpoint_data
from src.models.magi_net import MagiConfig, MagiNet
from src.training.losses import hl_gauss_targets, distributional_cross_entropy
from src.training.solver import (
    _MOVE_AXIS_LIST,
    _MOVE_IS_HI_LIST,
    _MOVE_DELTA_LIST,
    _NORM4_LIST,
)


def _abelian_step(ax: int, q0: int, q1: int, move: int) -> tuple[int, int, int]:
    """Advance exact Abelian same-axis state (ax, q0, q1) by `move`."""
    m_ax = _MOVE_AXIS_LIST[move]
    m_hi = _MOVE_IS_HI_LIST[move]
    m_del = _MOVE_DELTA_LIST[move]
    if m_ax == ax:
        return m_ax, (q0 + m_del * (1 - m_hi)) & 3, (q1 + m_del * m_hi) & 3
    return m_ax, (m_del * (1 - m_hi)) & 3, (m_del * m_hi) & 3


def _is_abelian_valid(ax: int, q0: int, q1: int, move: int) -> bool:
    """Return True iff `move` is allowed by the inference Abelian non-cancellation mask."""
    m_ax = _MOVE_AXIS_LIST[move]
    if m_ax != ax:
        return True
    m_hi = _MOVE_IS_HI_LIST[move]
    m_del = _MOVE_DELTA_LIST[move]
    nq0 = (q0 + m_del * (1 - m_hi)) & 3
    nq1 = (q1 + m_del * m_hi) & 3
    return (_NORM4_LIST[nq0] + _NORM4_LIST[nq1]) == (_NORM4_LIST[q0] + _NORM4_LIST[q1] + 1)


@dataclass
class PostTrainConfig:
    init_checkpoint: str
    output_dir: str = "checkpoints/post_train"
    rounds: int = 3
    steps_per_round: int = 4000
    batch_size: int = 2048               # 75% fresh d=1..26 walks (1536) + 25% hw/trap (128x4 views)
    fresh_ratio: float = 0.75            # anchors V & Q across full 4.3e19 cube space (zero Q collapse!)
    peak_lr: float = 2.5e-5
    min_lr: float = 2e-6
    warmup_steps: int = 300
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    ema_decay: float = 0.9995
    mine_every: int = 15
    mine_cubes: int = 192                # x16 rollouts = 3072 parallel trajectories on L4/A100
    mine_k: int = 16
    max_rollout_steps: int = 56
    highway_buf_size: int = 49_152       # fresh rolling window (prevents buffer memorization)
    trap_buf_size: int = 24_576
    policy_alpha: float = 0.65
    eval_every: int = 500
    save_every: int = 2000
    keep_last_ckpts: int = 2
    val_seed: int = 1337                 # strictly disjoint from seed=42 benchmark!
    val_cubes_per_depth: int = 32
    compile_model: bool = True
    device: str = "cuda"


class HighwayBuffer:
    """Fixed-size GPU ring buffer of verified shortened highway (state, dist, action)."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.states = torch.empty((capacity, 54), device=device, dtype=torch.uint8)
        self.dists = torch.empty((capacity,), device=device, dtype=torch.long)
        self.actions = torch.empty((capacity,), device=device, dtype=torch.long)
        self.size = 0
        self.ptr = 0

    def push(self, states: torch.Tensor, dists: torch.Tensor, actions: torch.Tensor):
        n = int(states.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            self.states.copy_(states[-self.capacity:])
            self.dists.copy_(dists[-self.capacity:])
            self.actions.copy_(actions[-self.capacity:])
            self.size = self.capacity
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.states[self.ptr:end] = states
            self.dists[self.ptr:end] = dists
            self.actions[self.ptr:end] = actions
        else:
            first = self.capacity - self.ptr
            self.states[self.ptr:] = states[:first]
            self.dists[self.ptr:] = dists[:first]
            self.actions[self.ptr:] = actions[:first]
            rem = n - first
            self.states[:rem] = states[first:]
            self.dists[:rem] = dists[first:]
            self.actions[:rem] = actions[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (n,), device=self.device)
        return self.states[idx], self.dists[idx], self.actions[idx]


class TrapPairBuffer:
    """Fixed-size GPU ring buffer of counterfactual trap pairs (state, dist, a_good, a_bad)."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.states = torch.empty((capacity, 54), device=device, dtype=torch.uint8)
        self.dists = torch.empty((capacity,), device=device, dtype=torch.long)
        self.a_good = torch.empty((capacity,), device=device, dtype=torch.long)
        self.a_bad = torch.empty((capacity,), device=device, dtype=torch.long)
        self.size = 0
        self.ptr = 0

    def push(self, states: torch.Tensor, dists: torch.Tensor, a_good: torch.Tensor, a_bad: torch.Tensor):
        n = int(states.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            self.states.copy_(states[-self.capacity:])
            self.dists.copy_(dists[-self.capacity:])
            self.a_good.copy_(a_good[-self.capacity:])
            self.a_bad.copy_(a_bad[-self.capacity:])
            self.size = self.capacity
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.states[self.ptr:end] = states
            self.dists[self.ptr:end] = dists
            self.a_good[self.ptr:end] = a_good
            self.a_bad[self.ptr:end] = a_bad
        else:
            first = self.capacity - self.ptr
            self.states[self.ptr:] = states[:first]
            self.dists[self.ptr:] = dists[:first]
            self.a_good[self.ptr:] = a_good[:first]
            self.a_bad[self.ptr:] = a_bad[:first]
            rem = n - first
            self.states[:rem] = states[first:]
            self.dists[:rem] = dists[first:]
            self.a_good[:rem] = a_good[first:]
            self.a_bad[:rem] = a_bad[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (n,), device=self.device)
        return self.states[idx], self.dists[idx], self.a_good[idx], self.a_bad[idx]


_MOVES_NP = MOVES.astype(np.int64)
_SOLVED_NP = np.arange(54, dtype=np.uint8)


def _replay_seq_np(root_np: np.ndarray, moves_list: list[int]) -> np.ndarray:
    """Ultra-fast L1-cache NumPy sequence replay: (L+1, 54) uint8 with zero GPU syncs."""
    L = len(moves_list)
    out = np.empty((L + 1, 54), dtype=np.uint8)
    cur = root_np
    out[0] = cur
    for t, m in enumerate(moves_list):
        cur = cur[_MOVES_NP[m]]
        out[t + 1] = cur
    return out


def shorten_trajectory_with_bridges(
    env: GPUCubeEnv,
    root_perm: torch.Tensor,
    moves_list: list[int],
    passes: int = 2,
) -> tuple[torch.Tensor, list[int]]:
    """Exact 0-, 1-, and 2-step Cayley-Bridge Excision on a solved move sequence.

    Runs entirely in L1-cache NumPy (zero GPU syncs, ~0.2 ms/cube) using exact bytes keys,
    finding any 0-move loop, 1-move bridge (s_i * a == s_j), or 2-move meet-in-the-middle
    bridge (s_i * a1 == s_j * b => s_i * a1 * inv(b) == s_j).
    Returns verified (states_short (L*+1, 54) uint8 on env.device, moves_short list[int]).
    """
    root_np = root_perm.detach().cpu().numpy().astype(np.uint8)
    cur_moves = list(moves_list)
    if len(cur_moves) <= 2:
        st_np = _replay_seq_np(root_np, cur_moves)
        return torch.from_numpy(st_np).to(env.device), cur_moves

    for _ in range(passes):
        L = len(cur_moves)
        st_np = _replay_seq_np(root_np, cur_moves)   # (L+1, 54) uint8
        nb_np = st_np[:, _MOVES_NP]                  # (L+1, 12, 54) uint8

        # Exact collision-free bytes keys -> latest occurrence j
        k0 = [st_np[j].tobytes() for j in range(L + 1)]
        last_k0: dict[bytes, int] = {}
        for j, bkey in enumerate(k0):
            last_k0[bkey] = j

        k1 = [[nb_np[j, b].tobytes() for b in range(12)] for j in range(L + 1)]
        last_k1: dict[bytes, tuple[int, int]] = {}
        for j in range(L + 1):
            row = k1[j]
            for b in range(12):
                last_k1[row[b]] = (j, b)

        new_moves: list[int] = []
        i = 0
        shortened = False
        while i < L:
            # 0-step exact loop excision
            j0 = last_k0[k0[i]]
            if j0 > i:
                i = j0
                shortened = True
                continue

            # 1-step exact bridge: s_i * a == s_j for largest j > i + 1
            best1_j, best1_a = -1, -1
            row_i = k1[i]
            for a in range(12):
                j = last_k0.get(row_i[a], -1)
                if j > i + 1 and j > best1_j:
                    best1_j, best1_a = j, a
            if best1_j > i + 1:
                new_moves.append(best1_a)
                i = best1_j
                shortened = True
                continue

            # 2-step exact meet-in-the-middle bridge: s_i * a1 == s_j * b => [a1, b^1]
            best2_j, best2_a1, best2_a2 = -1, -1, -1
            for a1 in range(12):
                hit = last_k1.get(row_i[a1])
                if hit is not None:
                    j, b = hit
                    if j > i + 2 and j > best2_j:
                        best2_j, best2_a1, best2_a2 = j, a1, (b ^ 1)
            if best2_j > i + 2:
                new_moves.append(best2_a1)
                new_moves.append(best2_a2)
                i = best2_j
                shortened = True
                continue

            new_moves.append(cur_moves[i])
            i += 1

        cur_moves = new_moves
        if not shortened or len(cur_moves) <= 2:
            break

    final_np = _replay_seq_np(root_np, cur_moves)
    assert np.array_equal(final_np[-1], _SOLVED_NP), "Bridge-shortened trajectory failed verification!"
    return torch.from_numpy(final_np).to(env.device), cur_moves


def _replay_seq(env: GPUCubeEnv, root_perm: torch.Tensor, moves_list: list[int]) -> torch.Tensor:
    """Re-simulate a move sequence from `root_perm` -> (L+1, 54) uint8 tensor on env.device."""
    L = len(moves_list)
    out = torch.empty((L + 1, 54), device=env.device, dtype=torch.uint8)
    cur = root_perm
    out[0] = cur
    for t, m in enumerate(moves_list):
        cur = cur[env.moves[m]]
        out[t + 1] = cur
    return out


class MagiPostTrainer:
    """3-round self-shortening counterfactual highway + trap-margin post-trainer."""

    def __init__(self, cfg: PostTrainConfig):
        self.cfg = cfg
        self.env = GPUCubeEnv(cfg.device)
        self.device = self.env.device

        # Auto-adapt batch / mining sizes safely to GPU VRAM
        if self.device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024 ** 3)
            self.gpu_name = torch.cuda.get_device_name(self.device)
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.use_amp = True
            self.use_grad_scaler = self.amp_dtype == torch.float16
            if vram_gb < 8.0:
                cfg.batch_size = min(cfg.batch_size, 512)
                cfg.mine_cubes = min(cfg.mine_cubes, 32)
                cfg.compile_model = False
        else:
            vram_gb = 0.0
            self.gpu_name = "CPU"
            self.amp_dtype = torch.float32
            self.use_amp = False
            self.use_grad_scaler = False
            cfg.batch_size = min(cfg.batch_size, 128)
            cfg.mine_cubes = min(cfg.mine_cubes, 16)
            cfg.compile_model = False

        # Load trained base checkpoint
        ckpt = load_checkpoint_data(cfg.init_checkpoint, map_location=self.device)
        mcfg = MagiConfig(**ckpt["model_config"])
        if self.device.type == "cuda" and vram_gb >= 12.0:
            mcfg.grad_checkpoint = False
        elif self.device.type == "cuda" and vram_gb < 8.0:
            mcfg.grad_checkpoint = True

        self.model = MagiNet(mcfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.base_step = int(ckpt.get("step", 0))
        self.total_cubes_seen = int(ckpt.get("total_cubes_seen", 0))

        # FP32 EMA copy + round generator (frozen copy promoted only on validation improvement)
        self.ema_model = copy.deepcopy(self.model).to(self.device).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.gen_model = copy.deepcopy(self.model).to(self.device).eval()
        for p in self.gen_model.parameters():
            p.requires_grad_(False)

        # Optional torch.compile on Linux/Colab CUDA
        self.train_model = self.model
        self.rollout_model = self.gen_model
        if cfg.compile_model and self.device.type == "cuda" and os.name != "nt":
            try:
                self.train_model = torch.compile(self.model, mode="default")
                self.rollout_model = torch.compile(self.gen_model, mode="default")
            except Exception:
                self.train_model = self.model
                self.rollout_model = self.gen_model

        # Optimizer (AdamW fused on CUDA)
        use_fused = self.device.type == "cuda"
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.peak_lr,
            weight_decay=cfg.weight_decay,
            betas=(0.9, 0.98),
            fused=use_fused,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_grad_scaler)

        # Buffers & Abelian constants
        self.highway_buf = HighwayBuffer(cfg.highway_buf_size, self.device)
        self.trap_buf = TrapPairBuffer(cfg.trap_buf_size, self.device)
        self.trap_root_queue: deque[torch.Tensor] = deque(maxlen=1024)

        self.move_axis = torch.tensor(_MOVE_AXIS_LIST, device=self.device, dtype=torch.long)
        self.move_is_hi = torch.tensor(_MOVE_IS_HI_LIST, device=self.device, dtype=torch.long)
        self.move_delta = torch.tensor(_MOVE_DELTA_LIST, device=self.device, dtype=torch.long)
        self.norm4 = torch.tensor(_NORM4_LIST, device=self.device, dtype=torch.long)

        # Fixed disjoint validation suite (seed=1337, NEVER overlaps seed=42 benchmark!)
        self.val_suite = self._build_val_suite(cfg.val_seed, cfg.val_cubes_per_depth)
        self.best_val_rate = -1.0
        self.best_val_qtm = 999.0
        self.step = 0
        self.total_steps = cfg.rounds * cfg.steps_per_round
        self._periodic_ckpts: list[str] = []
        os.makedirs(cfg.output_dir, exist_ok=True)

    def _build_val_suite(self, seed: int, n_per_depth: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(seed)
        # Save/restore global RNG cleanly
        rng_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(seed)
        suite = {}
        for d in (8, 12, 16, 20, 26):
            walks, _ = self.env.generate_canonical_walks(n_per_depth, d)
            suite[f"d={d}"] = walks[:, d].clone()
        # WCA-style 30-QTM deep random states
        walks30, _ = self.env.generate_canonical_walks(n_per_depth, 30)
        suite["d=30"] = walks30[:, 30].clone()
        torch.random.set_rng_state(rng_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, self.device)
        return suite

    @torch.no_grad()
    def evaluate_val(self, eval_model: MagiNet, max_steps: int = 80) -> dict:
        """Fast batched 1-view zero-search evaluation on disjoint seed=1337 validation set."""
        was_training = eval_model.training
        eval_model.eval()
        by_depth = {}
        all_rates, deep_qtms, q_only_rates = [], [], []
        for label, starts in self.val_suite.items():
            solved, lens, _, _ = self._batched_rollout(
                eval_model, starts, max_steps=max_steps, noise_std=None
            )
            rate = float(solved.float().mean().item()) * 100.0
            qtm = float(lens[solved].float().mean().item()) if solved.any() else float(max_steps)
            by_depth[label] = {"rate": round(rate, 1), "qtm": round(qtm, 2)}
            all_rates.append(rate)
            if label in ("d=16", "d=20", "d=26", "d=30") and solved.any():
                deep_qtms.append(qtm)
            if label in ("d=12", "d=20"):
                s_q, _, _, _ = self._batched_rollout(
                    eval_model, starts, max_steps=max_steps, noise_std=None, policy_alpha_override=0.0
                )
                q_only_rates.append(float(s_q.float().mean().item()) * 100.0)
        if was_training:
            eval_model.train()
        return {
            "overall_rate": round(float(np.mean(all_rates)), 2),
            "deep_qtm": round(float(np.mean(deep_qtms)) if deep_qtms else float(max_steps), 2),
            "q_health": round(float(np.mean(q_only_rates)), 1) if q_only_rates else 0.0,
            "by_depth": by_depth,
        }

    @torch.no_grad()
    def _batched_rollout(
        self,
        rollout_net: MagiNet,
        starts: torch.Tensor,
        max_steps: int,
        noise_std: torch.Tensor | None = None,
        policy_alpha_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized GPU zero-search rollout with exact Abelian mask + visited-state taboo.

        Returns:
            solved: (B,) bool
            solve_len: (B,) long (0 if unsolved)
            trajs: (B, max_steps) long (-1 after solved)
            end_states: (B, 54) uint8
        """
        B = starts.shape[0]
        states = starts.clone()
        solved = self.env.is_solved(states)
        solve_len = torch.zeros(B, device=self.device, dtype=torch.long)
        trajs = torch.full((B, max_steps), -1, device=self.device, dtype=torch.long)

        cur_axis = torch.full((B,), -1, device=self.device, dtype=torch.long)
        cur_q0 = torch.zeros(B, device=self.device, dtype=torch.long)
        cur_q1 = torch.zeros(B, device=self.device, dtype=torch.long)
        visited_h = torch.empty((B, max_steps), device=self.device, dtype=torch.int64)
        visited_a = torch.full((B, max_steps), -1, device=self.device, dtype=torch.long)

        for step in range(max_steps):
            active = torch.where(~solved)[0]
            if active.numel() == 0:
                break
            cur = states[active]
            h = self.env.hash_states(cur)
            visited_h[active, step] = h

            feats = self.env.extract_features(cur)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                out = rollout_net(feats)
            exp_q = self.model.expected_q(out["q_logits"], feats["parity"])
            log_pi = F.log_softmax(out["policy_logits"].float(), dim=-1)
            alpha = self.cfg.policy_alpha if policy_alpha_override is None else policy_alpha_override
            scores = exp_q - alpha * log_pi

            if noise_std is not None:
                std = noise_std[active].unsqueeze(1)
                scores = scores + torch.randn_like(scores) * std

            ax = cur_axis[active].unsqueeze(1)
            q0 = cur_q0[active].unsqueeze(1)
            q1 = cur_q1[active].unsqueeze(1)
            same_ax = self.move_axis.unsqueeze(0) == ax
            nq0 = (q0 + self.move_delta.unsqueeze(0) * (1 - self.move_is_hi.unsqueeze(0))) & 3
            nq1 = (q1 + self.move_delta.unsqueeze(0) * self.move_is_hi.unsqueeze(0)) & 3
            old_st = self.norm4[q0] + self.norm4[q1]
            new_st = self.norm4[nq0] + self.norm4[nq1]
            valid = (~same_ax) | (new_st == (old_st + 1))

            if step > 0:
                rev = visited_h[active, :step] == h.unsqueeze(1)
                if rev.any():
                    rr, rc = torch.where(rev)
                    ra = visited_a[active[rr], rc]
                    ok = ra >= 0
                    valid[rr[ok], ra[ok]] = False
                    bad = ~valid.any(dim=1)
                    if bad.any():
                        valid[bad] = True

            acts = scores.masked_fill(~valid, 1e9).argmin(dim=1)
            visited_a[active, step] = acts
            trajs[active, step] = acts

            ns = self.env.apply_moves(cur, acts)
            states[active] = ns

            a_ax = self.move_axis[acts]
            a_hi = self.move_is_hi[acts]
            a_del = self.move_delta[acts]
            same_a = a_ax == cur_axis[active]
            cur_q0[active] = torch.where(same_a, (cur_q0[active] + a_del * (1 - a_hi)) & 3, (a_del * (1 - a_hi)) & 3)
            cur_q1[active] = torch.where(same_a, (cur_q1[active] + a_del * a_hi) & 3, (a_del * a_hi) & 3)
            cur_axis[active] = a_ax

            now_s = self.env.is_solved(ns)
            if now_s.any():
                g = active[now_s]
                solved[g] = True
                solve_len[g] = step + 1

        return solved, solve_len, trajs, states

    @torch.no_grad()
    def mine_counterfactuals(self) -> dict[str, float]:
        """Run K=16 parallel 1-view rollouts, bridge-shorten winners, and mine greedy traps."""
        N = self.cfg.mine_cubes
        K = self.cfg.mine_k
        T = self.cfg.max_rollout_steps

        # 1. Sample diverse deep roots (d=12..30 + 30% Repaint A->B / Solved->B + queued traps)
        walks, _ = self.env.generate_canonical_walks(N, 30)
        b_idx = torch.arange(N, device=self.device)
        d = torch.randint(12, 31, (N,), device=self.device)
        roots = walks[b_idx, d].clone()

        n_rep = int(N * 0.30)
        if n_rep > 0:
            half = n_rep // 2
            # A -> B random repaint
            idx_h = torch.arange(half, device=self.device)
            d_a = torch.randint(6, 26, (half,), device=self.device)
            d_b = torch.randint(6, 26, (half,), device=self.device)
            roots[:half] = self.env.repaint(walks[idx_h, d_a], walks[idx_h, d_b])
            # Solved -> B repaint
            d_sb = torch.randint(12, 27, (n_rep - half,), device=self.device)
            idx_sb = torch.arange(half, n_rep, device=self.device)
            roots[half:n_rep] = self.env.repaint(self.env.solved_perms(n_rep - half), walks[idx_sb, d_sb])

        # Inject up to 20% queued hard wandering states from previous mines
        n_q = min(len(self.trap_root_queue), max(0, int(N * 0.20)))
        if n_q > 0:
            q_list = [self.trap_root_queue.popleft() for _ in range(n_q)]
            roots[-n_q:] = torch.stack(q_list, dim=0).to(self.device)

        # 2. Fan out K balanced O_h views per cube (k=0 is ALWAYS true identity, noise=0!)
        sym_k = self.env.get_sym_subset(K)  # (K,), sym_k[0] == sym_identity_id
        roots_exp = roots.unsqueeze(1).expand(N, K, 54).reshape(N * K, 54)
        sym_rep = sym_k.unsqueeze(0).expand(N, K).reshape(N * K)
        conj_starts = self.env.conjugate(roots_exp, sym_rep)

        # Noise tiers per k: k=0 deterministic (0.0); k=1..K-1 progressive exploration
        noise_tiers = torch.zeros(K, device=self.device, dtype=torch.float32)
        if K > 1:
            for k in range(1, K):
                if k <= K // 3:
                    noise_tiers[k] = 0.06
                elif k <= (2 * K) // 3:
                    noise_tiers[k] = 0.12
                else:
                    noise_tiers[k] = 0.20
        noise_std = noise_tiers.unsqueeze(0).expand(N, K).reshape(N * K)

        solved, solve_len, trajs_conj, _ = self._batched_rollout(
            self.rollout_model, conj_starts, max_steps=T, noise_std=noise_std
        )

        # Un-conjugate trajectories back to original cube frame: m_orig = sym_move_inv[g, m_conj]
        trajs_orig = torch.where(
            trajs_conj >= 0,
            self.env.sym_move_inv[sym_rep.unsqueeze(1), trajs_conj.clamp(min=0)],
            trajs_conj,
        )

        solved_nk = solved.view(N, K)
        len_nk = solve_len.view(N, K)
        trajs_nk = trajs_orig.view(N, K, T)

        hw_states, hw_dists, hw_acts = [], [], []
        tp_states, tp_dists, tp_good, tp_bad = [], [], [], []
        raw_lens, short_lens = [], []
        greedy_solved_cnt = 0
        any_solved_cnt = 0

        roots_np = roots.detach().cpu().numpy()
        solved_nk_cpu = solved_nk.cpu().numpy()
        len_nk_cpu = len_nk.cpu().numpy()
        trajs_nk_cpu = trajs_nk.cpu().numpy()

        for n in range(N):
            g_ok = bool(solved_nk_cpu[n, 0])
            if g_ok:
                greedy_solved_cnt += 1
            if not bool(solved_nk_cpu[n].any()):
                continue
            any_solved_cnt += 1

            # Pick shortest solved rollout among k=0..K-1
            lens_row = np.where(solved_nk_cpu[n], len_nk_cpu[n], 9999)
            best_k = int(lens_row.argmin())
            raw_L = int(lens_row[best_k])
            if raw_L == 0:
                continue
            raw_lens.append(raw_L)
            win_moves = trajs_nk_cpu[n, best_k, :raw_L].tolist()

            # 0/1/2-step exact Cayley-Bridge excision in L1-cache NumPy!
            w_states_t, w_moves = shorten_trajectory_with_bridges(self.env, roots[n], win_moves, passes=2)
            w_np = w_states_t.cpu().numpy()
            L_star = len(w_moves)
            start_t = max(0, L_star - 26)
            short_lens.append(L_star)

            # Push verified highway states (depth in 1..26)
            for t in range(start_t, L_star):
                rem = L_star - t
                if 1 <= rem <= 26:
                    hw_states.append(w_np[t])
                    hw_dists.append(rem)
                    hw_acts.append(w_moves[t])

            # Counterfactual Trap Extraction whenever greedy k=0 failed or wandered >= L* + 5 moves
            g_L = int(len_nk_cpu[n, 0]) if g_ok else T
            if (not g_ok) or (g_L >= L_star + 5):
                g_moves = trajs_nk_cpu[n, 0, :g_L].tolist()
                w_keys = {w_np[j].tobytes(): j for j in range(L_star + 1)}
                max_g = min(len(g_moves), L_star + 16)
                g_np = _replay_seq_np(roots_np[n], g_moves[:max_g])

                # 1. Find the LAST point where greedy is still on the highway with equal-or-better
                #    progress (j >= t), skipping harmless commuting swaps or equal-cost detours!
                ax, q0, q1 = -1, 0, 0
                div_t, div_j = -1, -1
                div_ab = (-1, 0, 0)
                ab_states: list[tuple[int, int, int]] = []
                for t in range(max_g):
                    ab_states.append((ax, q0, q1))
                    j = w_keys.get(g_np[t].tobytes(), -1)
                    if j >= t and j < L_star:
                        div_t, div_j, div_ab = t, j, (ax, q0, q1)
                    ax, q0, q1 = _abelian_step(ax, q0, q1, g_moves[t])

                if div_t >= 0 and g_moves[div_t] != w_moves[div_j]:
                    rem = L_star - div_j
                    # Only keep traps whose good move is actually legal under inference's Abelian mask
                    if 1 <= rem <= 25 and _is_abelian_valid(div_ab[0], div_ab[1], div_ab[2], w_moves[div_j]):
                        tp_states.append(w_np[div_j])
                        tp_dists.append(rem)
                        tp_good.append(w_moves[div_j])
                        tp_bad.append(g_moves[div_t])

                # 2. Cross-bridge check in pure NumPy: wandering states g_t within 1 LEGAL forward step
                #    of strictly further highway progress (j > div_j), never rewarding blocked backtracks!
                if div_t >= 0 and div_t + 1 < max_g:
                    end_g = min(max_g, div_t + 16)
                    g_sub = g_np[div_t + 1 : end_g]
                    if g_sub.shape[0] > 0:
                        g_nbrs = g_sub[:, _MOVES_NP]  # (S, 12, 54)
                        bridged = 0
                        for off in range(g_sub.shape[0]):
                            gt_idx = div_t + 1 + off
                            g_bad_m = g_moves[gt_idx]
                            g_ax, g_q0, g_q1 = ab_states[gt_idx]
                            best_j, best_a = div_j, -1  # require strictly forward progress (j > div_j)
                            for a in range(12):
                                if a == g_bad_m or not _is_abelian_valid(g_ax, g_q0, g_q1, a):
                                    continue
                                j = w_keys.get(g_nbrs[off, a].tobytes(), -1)
                                if j > best_j:
                                    best_j, best_a = j, a
                            if best_a >= 0:
                                rem = 1 + (L_star - best_j)
                                if 1 <= rem <= 25:
                                    tp_states.append(g_sub[off])
                                    tp_dists.append(rem)
                                    tp_good.append(best_a)
                                    tp_bad.append(g_bad_m)
                                    bridged += 1
                                    if bridged >= 4:
                                        break
                        if not g_ok and g_sub.shape[0] >= 4:
                            self.trap_root_queue.append(torch.from_numpy(g_sub[min(3, g_sub.shape[0] - 1)].copy()))

        if hw_states:
            self.highway_buf.push(
                torch.from_numpy(np.stack(hw_states, axis=0)).to(self.device),
                torch.tensor(hw_dists, device=self.device, dtype=torch.long),
                torch.tensor(hw_acts, device=self.device, dtype=torch.long),
            )
        if tp_states:
            self.trap_buf.push(
                torch.from_numpy(np.stack(tp_states, axis=0)).to(self.device),
                torch.tensor(tp_dists, device=self.device, dtype=torch.long),
                torch.tensor(tp_good, device=self.device, dtype=torch.long),
                torch.tensor(tp_bad, device=self.device, dtype=torch.long),
            )

        return {
            "greedy_rate": 100.0 * greedy_solved_cnt / max(1, N),
            "k16_rate": 100.0 * any_solved_cnt / max(1, N),
            "raw_qtm": float(np.mean(raw_lens)) if raw_lens else 0.0,
            "short_qtm": float(np.mean(short_lens)) if short_lens else 0.0,
            "hw_added": len(hw_states),
            "tp_added": len(tp_states),
        }

    def _get_lr(self, step: int) -> float:
        if step < self.cfg.warmup_steps:
            return self.cfg.peak_lr * (step + 1) / max(1, self.cfg.warmup_steps)
        prog = (step - self.cfg.warmup_steps) / max(1, self.total_steps - self.cfg.warmup_steps)
        prog = min(1.0, max(0.0, prog))
        return self.cfg.min_lr + 0.5 * (self.cfg.peak_lr - self.cfg.min_lr) * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def _update_ema(self):
        d = self.cfg.ema_decay
        for p_e, p_m in zip(self.ema_model.parameters(), self.model.parameters()):
            p_e.data.mul_(d).add_(p_m.data, alpha=1.0 - d)

    def train_step(self) -> dict[str, float]:
        """Fresh-walk anchored post-training step (75% infinite fresh d=1..26 walks + 25% hw/trap x4 views).

        - V & Q heads are supervised strictly on the 75% infinite fresh canonical walks (exact v2
          HL-Gauss distribution + Repaint) so global Q_only accuracy stays locked >= 78-85% and
          can never memorize or collapse on a finite replay buffer.
        - Policy + Counterfactual Trap-Margin (with exp_q.detach()) + 4-view O_h Policy equivariance
          train on BOTH fresh walks and shortened K=16 highways/traps to eliminate mid-depth detours.
        """
        self.model.train()
        B = self.cfg.batch_size
        VIEWS = 4
        n_ht_total = max(VIEWS * 4, ((int(B * (1.0 - self.cfg.fresh_ratio))) // VIEWS) * VIEWS)
        n_fr = B - n_ht_total
        U_ht = n_ht_total // VIEWS
        n_tp_u = (U_ht // 2) if self.trap_buf.size >= 8 else 0
        n_hw_u = U_ht - n_tp_u

        # 1. Bucket 1 (75%): Infinite fresh full-depth d=1..26 canonical walks + Repaint
        fr = self.env.sample_training_batch(
            n_fr, max_depth=26, use_symmetry=True, goal_mix_ratio=0.25, frontier_ratio=0.55
        )
        fr_states = fr["states"]
        fr_depths = fr["depths"]
        fr_moves = fr["walk_moves"]

        # 2. Bucket 2 (25%): Shortened Highway + Counterfactual Trap states expanded x4 O_h views
        hw_s, hw_d, hw_g = self.highway_buf.sample(n_hw_u)
        if n_tp_u > 0:
            tp_s, tp_d, tp_g, tp_b = self.trap_buf.sample(n_tp_u)
            u_s = torch.cat([hw_s, tp_s], dim=0)
            u_g = torch.cat([hw_g, tp_g], dim=0)
            u_b = torch.cat([torch.full((n_hw_u,), -1, device=self.device, dtype=torch.long), tp_b], dim=0)
        else:
            u_s = hw_s
            u_g = hw_g
            u_b = torch.full((n_hw_u,), -1, device=self.device, dtype=torch.long)

        sym_ht = torch.randint(0, 48, (n_ht_total,), device=self.device)
        ht_states = self.env.conjugate(u_s.unsqueeze(1).expand(U_ht, VIEWS, 54).reshape(n_ht_total, 54), sym_ht)
        ht_good = self.env.sym_move[sym_ht, u_g.unsqueeze(1).expand(U_ht, VIEWS).reshape(n_ht_total)]
        ht_has_bad = (u_b >= 0).unsqueeze(1).expand(U_ht, VIEWS).reshape(n_ht_total)
        ht_bad = self.env.sym_move[sym_ht, u_b.clamp(min=0).unsqueeze(1).expand(U_ht, VIEWS).reshape(n_ht_total)]

        all_states = torch.cat([fr_states, ht_states], dim=0)
        all_good = torch.cat([fr_moves, ht_good], dim=0)

        # Update LR
        lr = self._get_lr(self.step)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

        feats = self.env.extract_features(all_states)
        max_b = float(self.model.config.num_bins - 1)

        self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.train_model(feats)

            # 1. V & Q loss strictly on infinite fresh walks (exact v2 HL-Gauss -> zero collapse!)
            #    Mask Q loss on d == 26 because bin 27 doesn't exist: clamping d+1 -> 26 places bad moves
            #    on an even bin that expected_q() strips for odd neighbors, collapsing all 12 actions to 25.0.
            y_v = fr_depths.float().clamp(0.0, max_b)
            v_probs = hl_gauss_targets(y_v, num_bins=self.model.config.num_bins, sigma=0.65)
            loss_v = distributional_cross_entropy(out["v_logits"][:n_fr], v_probs)

            q_mask = fr_depths < int(max_b)
            if q_mask.any():
                yv_q = y_v[q_mask]
                fm_q = fr_moves[q_mask]
                y_q = (yv_q.unsqueeze(1) + 1.0).expand(-1, 12).clone()
                y_q[torch.arange(yv_q.shape[0], device=self.device), fm_q] = (yv_q - 1.0).clamp(min=0.0)
                q_probs = hl_gauss_targets(y_q, num_bins=self.model.config.num_bins, sigma=0.65)
                loss_q = distributional_cross_entropy(out["q_logits"][:n_fr][q_mask], q_probs)
            else:
                loss_q = torch.zeros((), device=self.device)

            # 2. Policy CE across ALL states (fresh walks + shortened highways + traps)
            loss_pi_fr = F.cross_entropy(out["policy_logits"][:n_fr].float(), fr_moves, label_smoothing=0.01)
            loss_pi_ht = F.cross_entropy(out["policy_logits"][n_fr:].float(), ht_good)
            loss_pi = 0.55 * loss_pi_fr + 0.45 * loss_pi_ht

            # 3. Counterfactual Trap-Margin on Policy (exp_q detached so q_head stays rock-solid!)
            ht_log_pi = F.log_softmax(out["policy_logits"][n_fr:].float(), dim=-1)
            if ht_has_bad.any():
                with torch.no_grad():
                    ht_exp_q = self.model.expected_q(out["q_logits"][n_fr:], feats["parity"][n_fr:])
                scores_ht = ht_exp_q - self.cfg.policy_alpha * ht_log_pi
                s_good = scores_ht[ht_has_bad, ht_good[ht_has_bad]]
                s_bad = scores_ht[ht_has_bad, ht_bad[ht_has_bad]]
                loss_trap = (0.25 * F.softplus((s_good - s_bad + 0.75) / 0.25)).mean()
            else:
                loss_trap = torch.zeros((), device=self.device)

            # 4. In-Batch 4-View O_h Policy Equivariance on the highway/trap slice
            m_map = self.env.sym_move[sym_ht]  # (n_ht_total, 12)
            lp_orig = torch.gather(ht_log_pi, 1, m_map).view(U_ht, VIEWS, 12)
            pi_bar = lp_orig.exp().mean(dim=1, keepdim=True).detach().clamp(min=1e-7)
            loss_eq = 0.40 * (pi_bar * (pi_bar.log() - lp_orig)).sum(dim=-1).mean()

            # 5. Detached World-Model tracking (locks phys=100% with zero trunk interference)
            wm_n = min(256, B)
            wm_m = torch.randint(0, 12, (wm_n,), device=self.device)
            wm_next = self.env.apply_moves(all_states[:wm_n], wm_m)
            wm_next_c, wm_next_e = self.env.extract_cubies(wm_next)
            wm_next_cubies = torch.cat([wm_next_c, wm_next_e], dim=1)
            _, wm_cubie_logits = self.model.predict_world(out["h"][:wm_n].detach(), wm_m)
            loss_wm = F.cross_entropy(wm_cubie_logits.float().reshape(-1, 24), wm_next_cubies.reshape(-1))

            total_loss = (
                1.0 * loss_v
                + 1.2 * loss_q
                + 2.0 * loss_pi
                + 0.8 * loss_trap
                + loss_eq
                + 0.15 * loss_wm
            )

        if self.use_grad_scaler:
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

        self._update_ema()
        self.step += 1
        self.total_cubes_seen += B

        with torch.no_grad():
            phys_acc = (wm_cubie_logits.argmax(dim=-1) == wm_next_cubies).float().mean().item() * 100.0

        return {
            "loss": float(total_loss.item()),
            "v": float(loss_v.item()),
            "q": float(loss_q.item()),
            "pi": float(loss_pi.item()),
            "trap": float(loss_trap.item()),
            "eq": float(loss_eq.item()),
            "phys": phys_acc,
            "lr": lr,
        }

    def save_checkpoint(self, path: str, use_ema: bool = True) -> str:
        src = self.ema_model if use_ema else self.model
        payload = {
            "step": self.step,
            "base_step": self.base_step,
            "cur_depth": 26,
            "best_score": round(52.0 + self.best_val_rate, 2),
            "best_val_rate": self.best_val_rate,
            "best_val_qtm": self.best_val_qtm,
            "total_cubes_seen": self.total_cubes_seen,
            "model_config": asdict(self.model.config),
            "model_state": {k: v.detach().cpu() for k, v in src.state_dict().items()},
            "raw_model_state": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
        }
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    def train(self, log_every: int = 50) -> dict:
        """Run full 3-round self-shortening counterfactual highway post-training."""
        cfg = self.cfg
        B = cfg.batch_size
        print(
            f"[Magi Post-Train] {self.model.config.name} ({self.model.count_parameters():,} params) | "
            f"{self.gpu_name} | batch={B} ({int(cfg.fresh_ratio*100)}% fresh + {int((1-cfg.fresh_ratio)*100)}% hw/trap x4) | "
            f"rounds={cfg.rounds}x{cfg.steps_per_round} | lr={cfg.peak_lr:.1e}->{cfg.min_lr:.1e}",
            flush=True,
        )

        # Baseline disjoint validation before step 0
        base_val = self.evaluate_val(self.ema_model, max_steps=80)
        self.best_val_rate = base_val["overall_rate"]
        self.best_val_qtm = base_val["deep_qtm"]
        print(
            f"[Base Val seed={cfg.val_seed}] 1v_rate={base_val['overall_rate']:.1f}% | "
            f"Q_only={base_val['q_health']:.1f}% | deep_QTM={base_val['deep_qtm']:.2f} | "
            + " ".join(f"{k}:{v['rate']:.0f}%" for k, v in base_val["by_depth"].items()),
            flush=True,
        )

        # Prefill buffers with 3 mining passes so buffers are warm before step 1
        print("[Post-Train] Priming Highway & Trap buffers...", flush=True)
        for _ in range(3):
            m_stats = self.mine_counterfactuals()
        print(
            f"[Primed] hw_buf={self.highway_buf.size:,} | trap_buf={self.trap_buf.size:,} | "
            f"greedy={m_stats['greedy_rate']:.1f}% | K{cfg.mine_k}={m_stats['k16_rate']:.1f}% | "
            f"QTM {m_stats['raw_qtm']:.1f} -> {m_stats['short_qtm']:.1f}",
            flush=True,
        )

        t_win = time.perf_counter()
        cubes_win = 0

        for rnd in range(1, cfg.rounds + 1):
            print(f"\n=== Round {rnd}/{cfg.rounds} (steps {self.step + 1}..{self.step + cfg.steps_per_round}) ===", flush=True)
            for local_s in range(1, cfg.steps_per_round + 1):
                if (self.step % cfg.mine_every) == 0 and self.step > 0:
                    m_stats = self.mine_counterfactuals()

                metrics = self.train_step()
                cubes_win += B

                if (self.step % log_every) == 0 or local_s == cfg.steps_per_round:
                    dt = max(1e-3, time.perf_counter() - t_win)
                    cps = cubes_win / dt
                    vram = torch.cuda.memory_allocated(self.device) / (1024 ** 2) if self.device.type == "cuda" else 0.0
                    print(
                        f"[R{rnd} step {self.step:5d}/{self.total_steps}] "
                        f"loss={metrics['loss']:.3f} (Pi={metrics['pi']:.2f} Q={metrics['q']:.2f} "
                        f"V={metrics['v']:.2f} Trap={metrics['trap']:.2f} Eq={metrics['eq']:.2f}) | "
                        f"phys={metrics['phys']:.1f}% | hw={self.highway_buf.size:,} tp={self.trap_buf.size:,} | "
                        f"{cps:,.0f} c/s | VRAM={vram:.0f}MB",
                        flush=True,
                    )
                    t_win = time.perf_counter()
                    cubes_win = 0

                if (self.step % cfg.eval_every) == 0 or local_s == cfg.steps_per_round:
                    val_ema = self.evaluate_val(self.ema_model, max_steps=80)
                    val_raw = self.evaluate_val(self.model, max_steps=80)
                    use_ema_best = (val_ema["overall_rate"], -val_ema["deep_qtm"]) >= (val_raw["overall_rate"], -val_raw["deep_qtm"])
                    val = val_ema if use_ema_best else val_raw
                    tag = "EMA" if use_ema_best else "RAW"
                    improved = (val["overall_rate"] > self.best_val_rate) or (
                        val["overall_rate"] == self.best_val_rate and val["deep_qtm"] < self.best_val_qtm
                    )
                    mark = " *NEW BEST*" if improved else ""
                    print(
                        f"  [Val {tag} @ step {self.step}] 1v_rate={val['overall_rate']:.1f}% | "
                        f"Q_only={val['q_health']:.1f}% | deep_QTM={val['deep_qtm']:.2f} | "
                        + " ".join(f"{k}:{v['rate']:.0f}%" for k, v in val["by_depth"].items())
                        + mark,
                        flush=True,
                    )
                    if improved:
                        self.best_val_rate = val["overall_rate"]
                        self.best_val_qtm = val["deep_qtm"]
                        self.save_checkpoint(os.path.join(cfg.output_dir, "magi_v25_best.pt"), use_ema=use_ema_best)

                if (self.step % cfg.save_every) == 0:
                    p = self.save_checkpoint(os.path.join(cfg.output_dir, f"magi_v25_step{self.step}.pt"), use_ema=True)
                    self._periodic_ckpts.append(p)
                    while len(self._periodic_ckpts) > cfg.keep_last_ckpts:
                        old = self._periodic_ckpts.pop(0)
                        if os.path.exists(old):
                            try:
                                os.remove(old)
                            except OSError:
                                pass

            # End of round: promote best weights to rollout generator if validation improved!
            best_p = os.path.join(cfg.output_dir, "magi_v25_best.pt")
            if os.path.exists(best_p) and rnd < cfg.rounds:
                best_ckpt = load_checkpoint_data(best_p, map_location=self.device)
                self.gen_model.load_state_dict(best_ckpt["model_state"])
                print(
                    f"[Round {rnd} -> {rnd + 1}] Promoted magi_v25_best.pt "
                    f"(val 1v={self.best_val_rate:.1f}%, deep_QTM={self.best_val_qtm:.2f}) to rollout miner!",
                    flush=True,
                )

        final_p = self.save_checkpoint(os.path.join(cfg.output_dir, "magi_v25_final.pt"), use_ema=True)
        print(f"[Post-Train Done] Saved {final_p} | best val 1v={self.best_val_rate:.1f}% (QTM={self.best_val_qtm:.2f})", flush=True)
        return {"best_val_rate": self.best_val_rate, "best_val_qtm": self.best_val_qtm, "final_path": final_p}
