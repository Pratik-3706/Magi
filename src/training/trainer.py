"""MagiTrainer: BF16 GPU trainer with Adaptive Curriculum, 1-Step Bellman, World Model & Loop-Healing.

Designed specifically to fit and run fast on a 4 GB NVIDIA RTX 2050 (Ampere SM 8.6):
  - Native bfloat16 autocast + fused AdamW
  - Chunked bfloat16 EMA target evaluation (zero VRAM spike on 66M-94M models)
  - Adaptive depth curriculum with uniform depth anchoring (d ~ Uniform(1, cur_depth))
  - On-policy Hard-State Loop-Healing ring buffer
  - Thread-safe `DashboardBridge` streaming live metrics & 3D cube solves to the dark-theme UI
"""

from collections import deque
from dataclasses import dataclass, asdict
import copy
import math
import os
import threading
import time
import torch
import torch.nn.functional as F

from src.cube.env import GPUCubeEnv
from src.cube.moves import MOVE_NAMES
from src.models.checkpoint import load_checkpoint_data
from src.models.magi_net import MagiConfig, MagiNet, PRESETS
from src.training.losses import (
    hl_gauss_targets,
    distributional_cross_entropy,
    compute_world_model_loss,
)
from src.training.solver import MagiSolver, batch_rollout_eval


DEFAULT_BATCH_BY_PRESET = {
    "fast": 2048,
    "medium": 1024,
    "full": 1024,
    "xl": 512,
}

DEFAULT_LR_BY_PRESET = {
    "fast": 8e-4,
    "medium": 5e-4,
    "full": 3.5e-4,
    "xl": 2.5e-4,
}


@dataclass
class TrainConfig:
    preset: str = "fast"
    total_steps: int = 20_000
    batch_size: int | None = None
    lr: float | None = None
    weight_decay: float = 1e-2
    warmup_steps: int = 300
    start_depth: int = 6
    max_depth: int = 26
    enable_bellman: bool = False
    bellman_start_step: int = 1_000_000
    bellman_depth: int = 99
    bellman_tau: float = 0.25
    depth_ramp_steps: int = 3000
    ema_decay: float = 0.992
    wm_weight: float = 0.6
    jepa_weight: float = 0.35
    hard_mix_ratio: float = 0.20
    eval_every: int = 100
    mine_every: int = 50
    save_every: int = 1000
    keep_last_ckpts: int = 2
    checkpoint_dir: str = "checkpoints"
    resume_from: str | None = None
    init_weights_from: str | None = None
    device: str = "cuda"
    compile_model: bool = False
    auto_scale_gpu: bool = True

    def resolved_batch_size(self, vram_gb: float = 4.0) -> int:
        if self.batch_size is not None:
            return self.batch_size
        base = DEFAULT_BATCH_BY_PRESET.get(self.preset, 1024)
        if not self.auto_scale_gpu:
            return base
        # Auto-scale batch size for high-VRAM cloud GPUs (Colab A100 / L4 / T4)
        if vram_gb >= 35.0:    # A100 40GB / 80GB
            return max(base, 8192 if self.preset != "xl" else 4096)
        if vram_gb >= 20.0:    # L4 24GB
            return max(base, 4096 if self.preset != "xl" else 2048)
        if vram_gb >= 12.0:    # T4 16GB
            return max(base, 2048 if self.preset != "xl" else 1024)
        return base

    def resolved_lr(self, vram_gb: float = 4.0) -> float:
        if self.lr is not None:
            return self.lr
        base_lr = DEFAULT_LR_BY_PRESET.get(self.preset, 4e-4)
        if not self.auto_scale_gpu:
            return base_lr
        # Gentle sqrt batch-size LR scaling when running large cloud batches
        base_b = DEFAULT_BATCH_BY_PRESET.get(self.preset, 1024)
        eff_b = self.resolved_batch_size(vram_gb)
        scale = math.sqrt(max(1.0, eff_b / max(1, base_b)))
        return round(min(1.5e-3, base_lr * scale), 6)


class HardStateBuffer:
    """Compact GPU ring buffer (uint8[capacity, 54] = <1 MB) for failed/looping cubes."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.data = torch.empty((capacity, 54), device=device, dtype=torch.uint8)
        self.size = 0
        self.ptr = 0

    def push(self, states: torch.Tensor):
        if states.numel() == 0:
            return
        states = states.to(device=self.device, dtype=torch.uint8)
        n = states.shape[0]
        if n >= self.capacity:
            self.data.copy_(states[-self.capacity :])
            self.size = self.capacity
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.data[self.ptr : end] = states
        else:
            first = self.capacity - self.ptr
            self.data[self.ptr :] = states[:first]
            self.data[: n - first] = states[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, k: int) -> torch.Tensor:
        if self.size == 0 or k <= 0:
            return torch.empty((0, 54), device=self.device, dtype=torch.uint8)
        idx = torch.randint(0, self.size, (k,), device=self.device)
        return self.data[idx]


class DashboardBridge:
    """Thread-safe state container shared between MagiTrainer and the HTTP dashboard."""

    def __init__(self, trainer: "MagiTrainer"):
        self.trainer = trainer
        self.lock = threading.Lock()
        self.gpu_lock = threading.Lock()
        self.paused = False
        self.stop_requested = False
        self.save_requested = False
        self.status = "initializing"
        self.model_info: dict = {}
        self.current: dict = {}
        self.history: deque[dict] = deque(maxlen=600)
        self.eval_history: deque[dict] = deque(maxlen=250)
        self.showcase_cubes: list[dict] = []
        self.last_checkpoint: str | None = None

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "status": "paused" if self.paused and self.status == "running" else self.status,
                "model_info": dict(self.model_info),
                "current": dict(self.current),
                "history": list(self.history),
                "eval_history": list(self.eval_history),
                "showcase_cubes": list(self.showcase_cubes),
                "last_checkpoint": self.last_checkpoint,
            }

    def solve_custom(
        self,
        depth: int = 12,
        mode: str = "solve",
        num_syms: int = 8,
        restarts: int = 2,
        custom_colors: list[int] | None = None,
        model_source: str = "live",
    ) -> dict:
        """Thread-safe live solve request from the 3D Arena or Manual Lab tab.

        Supports:
          - `model_source="best_loss"`: temporarily runs the lowest-loss weights in-place
            with zero extra GPU VRAM, then restores live training weights cleanly.
          - `mode`: `"solve"`, `"scramble"`, `"random_ab"`, `"manual_to_solve"`, `"solved_to_manual"`.
        """
        depth = max(1, min(26, int(depth)))
        with self.gpu_lock:
            env = self.trainer.env
            solver = self.trainer.solver
            model = self.trainer._raw_model

            use_best = (
                model_source == "best_loss"
                and self.trainer._best_loss_state_cpu is not None
            )
            live_backup = None
            used_step = self.trainer.step
            used_loss = self.current.get("loss_total")

            try:
                if use_best:
                    live_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    with torch.no_grad():
                        for k, p in model.state_dict().items():
                            p.copy_(self.trainer._best_loss_state_cpu[k].to(device=p.device, dtype=p.dtype))
                    used_step = self.trainer.best_loss_step
                    used_loss = (
                        round(self.trainer.best_loss, 4)
                        if math.isfinite(self.trainer.best_loss)
                        else None
                    )

                scramble_moves: list[str] = []
                if mode == "manual_to_solve" and custom_colors is not None and len(custom_colors) == 54:
                    cur = torch.tensor(custom_colors, device=env.device, dtype=torch.long)
                    tgt = None
                elif mode == "solved_to_manual" and custom_colors is not None and len(custom_colors) == 54:
                    cur = env.solved_perm.clone()
                    tgt = torch.tensor(custom_colors, device=env.device, dtype=torch.long)
                elif custom_colors is not None and len(custom_colors) == 54:
                    cur = torch.tensor(custom_colors, device=env.device, dtype=torch.long)
                    tgt = None
                else:
                    walks, moves = env.generate_canonical_walks(1, depth)
                    scramble_moves = [MOVE_NAMES[int(m)] for m in moves[0].tolist()]
                    if mode == "scramble":
                        cur = env.solved_perm.clone()
                        tgt = walks[0, depth]
                    elif mode == "random_ab":
                        offset = 4
                        w_ab, m_ab = env.generate_canonical_walks(1, depth + offset)
                        cur = w_ab[0, offset]
                        tgt = w_ab[0, offset + depth]
                        scramble_moves = [MOVE_NAMES[int(m)] for m in m_ab[0, offset:].tolist()]
                    else:
                        cur = walks[0, depth]
                        tgt = None

                res = solver.solve(
                    cur,
                    target_state=tgt,
                    max_steps=max(80, depth * 2 + 16),
                    num_syms=num_syms,
                    restarts=restarts,
                )
            finally:
                if live_backup is not None:
                    with torch.no_grad():
                        for k, p in model.state_dict().items():
                            p.copy_(live_backup[k].to(device=p.device, dtype=p.dtype))

            res["scramble_depth"] = depth
            res["scramble_moves"] = scramble_moves
            res["mode"] = mode
            res["model_source"] = "best_loss" if use_best else "live"
            res["step_trained"] = used_step
            res["model_loss"] = used_loss
            return res


class MagiTrainer:
    """End-to-end trainer for standalone MagiNet."""

    def __init__(self, config: TrainConfig):
        self.cfg = config
        self.env = GPUCubeEnv(config.device)
        self.device = self.env.device
        self.use_cuda = self.device.type == "cuda"

        if self.use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            self.vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.vram_gb = 0.0
            self.amp_dtype = torch.float32

        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_cuda and self.amp_dtype == torch.float16))

        if config.preset not in PRESETS:
            raise ValueError(f"Unknown preset '{config.preset}'. Choose from {list(PRESETS.keys())}")
        self.model_cfg: MagiConfig = copy.deepcopy(PRESETS[config.preset])
        # On 12GB+ cloud GPUs (T4/L4/A100), disabling grad checkpointing gives ~35% free speedup!
        if self.vram_gb >= 12.0:
            self.model_cfg.grad_checkpoint = False

        self.model = MagiNet(self.model_cfg).to(self.device)
        self._raw_model = self.model

        # FP32 EMA target model (avoids BF16 rounding stagnation with decay=0.999; runs autocast in forward)
        self.ema_model = MagiNet(self.model_cfg).to(device=self.device, dtype=torch.float32)
        self.ema_model.eval()
        self._sync_ema(decay=0.0)

        self.solver = MagiSolver(self.env, self._raw_model)
        self.hard_buffer = HardStateBuffer(capacity=32_768 if self.vram_gb >= 12.0 else 16_384, device=self.device)

        lr = config.resolved_lr(self.vram_gb)
        fused_ok = self.use_cuda and hasattr(torch.optim.AdamW, "__init__")
        try:
            self.optimizer = torch.optim.AdamW(
                self._raw_model.parameters(), lr=lr, weight_decay=config.weight_decay, fused=fused_ok
            )
        except Exception:
            self.optimizer = torch.optim.AdamW(
                self._raw_model.parameters(), lr=lr, weight_decay=config.weight_decay
            )

        self.step = 0
        self.cur_depth = min(config.start_depth, config.max_depth)
        self.best_score = -1.0
        self.best_loss = float("inf")
        self.best_loss_step = 0
        self._best_loss_state_cpu: dict[str, torch.Tensor] | None = None
        self._last_best_loss_save_step = -999
        self._last_wm_stats = {"wm_cubie_acc": 0.0, "wm_exact_acc": 0.0, "loss_wm": 0.0}
        self.total_cubes_seen = 0
        self.start_time = time.perf_counter()

        self.bridge = DashboardBridge(self)
        self._init_bridge_meta()

        if config.resume_from and os.path.exists(config.resume_from):
            self.load_checkpoint(config.resume_from)
        elif config.init_weights_from and os.path.exists(config.init_weights_from):
            # Fine-tune / Phase-2 continuation: load trained weights with fresh LR schedule & start_depth
            self.load_checkpoint(config.init_weights_from, weights_only_init=True)
        # Ensure best-loss snapshot is always initialized for the Manual Lab tab
        if self._best_loss_state_cpu is None:
            self._capture_best_loss_cpu()

        # Optional torch.compile (huge +40-60% speedup on Linux Colab A100/L4!)
        if config.compile_model and self.use_cuda and hasattr(torch, "compile"):
            try:
                self.model = torch.compile(self._raw_model)
            except Exception as exc:
                print(f"[Magi] torch.compile skipped ({exc}), continuing in eager mode.")

    def _capture_best_loss_cpu(self):
        """Snapshot current model weights into CPU RAM (zero extra GPU VRAM)."""
        self._best_loss_state_cpu = {
            k: v.detach().cpu().clone() for k, v in self._raw_model.state_dict().items()
        }

    def _init_bridge_meta(self):
        gpu_name = torch.cuda.get_device_name(0) if self.use_cuda else "CPU"
        vram_total = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
            if self.use_cuda
            else 0.0
        )
        self.bridge.model_info = {
            "preset": self.model_cfg.name,
            "parameters": self._raw_model.count_parameters(),
            "hidden_dim": self.model_cfg.hidden_dim,
            "ffn_dim": self.model_cfg.ffn_dim,
            "num_blocks": self.model_cfg.num_blocks,
            "num_loops": self.model_cfg.num_loops,
            "effective_layers": self.model_cfg.num_blocks * self.model_cfg.num_loops,
            "batch_size": self.cfg.resolved_batch_size(self.vram_gb),
            "lr": self.cfg.resolved_lr(self.vram_gb),
            "amp_dtype": str(self.amp_dtype).replace("torch.", ""),
            "device": str(self.device),
            "gpu_name": gpu_name,
            "vram_total_mb": vram_total,
            "total_steps": self.cfg.total_steps,
            "max_depth": self.cfg.max_depth,
        }

    @torch.no_grad()
    def _sync_ema(self, decay: float):
        for p_ema, p in zip(self.ema_model.parameters(), self._raw_model.parameters()):
            src = p.detach().to(dtype=p_ema.dtype)
            if decay == 0.0:
                p_ema.copy_(src)
            else:
                p_ema.lerp_(src, 1.0 - decay)

    def _update_lr(self) -> float:
        base_lr = self.cfg.resolved_lr(self.vram_gb)
        min_lr = base_lr * 0.05
        if self.step < self.cfg.warmup_steps:
            lr = base_lr * float(self.step + 1) / max(1, self.cfg.warmup_steps)
        else:
            prog = min(
                1.0,
                (self.step - self.cfg.warmup_steps) / max(1, self.cfg.total_steps - self.cfg.warmup_steps),
            )
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    @torch.no_grad()
    def _compute_bellman_targets(
        self,
        states: torch.Tensor,
        walk_depths: torch.Tensor,
        walk_moves: torch.Tensor,
        is_hard: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 1-step distributional GPU Bellman targets (y_V, y_Q, pi_target) via BF16 EMA net.

        Zero VRAM spikes: evaluates all 12 neighbors in bounded chunks of 2048 states.
        """
        B = states.shape[0]
        neighbors = self.env.apply_all_moves(states)          # (B, 12, 54) uint8
        flat_n = neighbors.reshape(B * 12, 54)
        solved_n = self.env.is_solved(flat_n)                 # (B*12,) bool

        ema_d = torch.empty(B * 12, device=self.device, dtype=torch.float32)
        chunk = 8192 if self.vram_gb >= 20.0 else (2048 if self.cfg.preset in ("fast", "medium") else 1024)
        for start in range(0, B * 12, chunk):
            end = min(B * 12, start + chunk)
            feats_c = self.env.extract_features(flat_n[start:end])
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_cuda):
                v_logits_c = self.ema_model.v_head(self.ema_model.encode_latent(feats_c))
            ema_d[start:end] = self.ema_model.expected_value(v_logits_c, feats_c["parity"])

        ema_d = ema_d.view(B, 12)
        solved_n = solved_n.view(B, 12)

        # Known upper bound from canonical walk:
        #   - Taking `walk_moves[i]` steps to distance <= walk_depths[i] - 1
        #   - Any other action has distance <= walk_depths[i] + 1
        #   - Hard-buffer states have unknown walk depth -> bound = 26.0 (pure Bellman backup!)
        max_b = float(self.model_cfg.num_bins - 1)
        upper = (walk_depths.float().unsqueeze(1) + 1.0).clamp(max=max_b).expand(B, 12).clone()  # (B, 12)
        b_idx = torch.arange(B, device=self.device)
        upper[b_idx, walk_moves] = (walk_depths.float() - 1.0).clamp(min=0.0)
        if is_hard.any():
            upper[is_hard] = max_b

        # Clamp EMA prediction by known walk upper bound & exact d=0 solved boundary
        y_q = torch.minimum(ema_d, upper).clamp(0.0, max_b)
        y_q = torch.where(solved_n, torch.zeros_like(y_q), y_q)

        # Exact 1-step Bellman equation: V*(s) = 1 + min_a Q*(s, a)
        min_q = y_q.min(dim=1).values
        y_v = (1.0 + min_q).clamp(0.0, max_b)
        # If state itself is somehow solved, y_v = 0
        y_v = torch.where(self.env.is_solved(states), torch.zeros_like(y_v), y_v)

        # Sharp Boltzmann policy target over all equally optimal actions
        pi_target = F.softmax(-y_q / self.cfg.bellman_tau, dim=-1)  # (B, 12)
        return y_v, y_q, pi_target

    def train_step(self) -> dict:
        self.model.train()
        t0 = time.perf_counter()
        B = self.cfg.resolved_batch_size(self.vram_gb)
        use_bellman = self.cfg.enable_bellman and (
            (self.cur_depth >= self.cfg.bellman_depth) or (self.step >= self.cfg.bellman_start_step)
        )

        batch = self.env.sample_training_batch(
            batch_size=B,
            max_depth=self.cur_depth,
            use_symmetry=True,
            goal_mix_ratio=0.25,
            frontier_ratio=0.55,
        )
        states = batch["states"]
        depths = batch["depths"]
        walk_moves = batch["walk_moves"]
        is_hard = torch.zeros(B, device=self.device, dtype=torch.bool)

        # Mix in hard/looping cubes from the on-policy ring buffer once Bellman is active at deep depths
        if use_bellman and self.hard_buffer.size >= 64:
            n_hard = min(int(B * self.cfg.hard_mix_ratio), self.hard_buffer.size)
            if n_hard > 0:
                hard_s = self.hard_buffer.sample(n_hard)
                hard_s, _ = self.env.conjugate_random(hard_s)
                states = states.clone()
                states[:n_hard] = hard_s
                is_hard[:n_hard] = True

        # Prepare targets
        q_mask = None
        if use_bellman:
            y_v, y_q, pi_target = self._compute_bellman_targets(states, depths, walk_moves, is_hard)
            v_probs = hl_gauss_targets(y_v, num_bins=self.model_cfg.num_bins, sigma=0.65)
            q_probs = hl_gauss_targets(y_q, num_bins=self.model_cfg.num_bins, sigma=0.65)
        else:
            # Sharp, high-throughput canonical self-supervised targets (mask d==max_b for Q to avoid bin-26 collapse)
            max_b = float(self.model_cfg.num_bins - 1)
            y_v = depths.float().clamp(0.0, max_b)
            v_probs = hl_gauss_targets(y_v, num_bins=self.model_cfg.num_bins, sigma=0.65)

            q_mask = depths < int(max_b)
            if q_mask.any():
                yv_q = y_v[q_mask]
                wm_q = walk_moves[q_mask]
                y_q = (yv_q.unsqueeze(1) + 1.0).expand(-1, 12).clone()
                y_q[torch.arange(yv_q.shape[0], device=self.device), wm_q] = (yv_q - 1.0).clamp(min=0.0)
                q_probs = hl_gauss_targets(y_q, num_bins=self.model_cfg.num_bins, sigma=0.65)
            else:
                q_probs = None
            pi_target = None

        # Adaptive World-Model frequency: once cube physics is >98% mastered, run every 4th step
        # to free ~40% more RTX 2050 compute directly for deep solving!
        run_wm = (self._last_wm_stats["wm_cubie_acc"] < 98.0) or (self.step % 4 == 0)

        feats = self.env.extract_features(states)
        if run_wm:
            wm_b = B if self.cfg.preset == "fast" else min(512, B)
            wm_s = batch["wm_state"][:wm_b]
            wm_m = batch["wm_move"][:wm_b]
            wm_next = batch["wm_next"][:wm_b]
            wm_feats = self.env.extract_features(wm_s)
            wm_next_feats = self.env.extract_features(wm_next)

        lr = self._update_lr()
        self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_cuda):
            out = self.model(feats)

            loss_v = distributional_cross_entropy(out["v_logits"], v_probs)
            if q_probs is None:
                loss_q = torch.zeros((), device=self.device)
            elif q_mask is not None:
                loss_q = distributional_cross_entropy(out["q_logits"][q_mask], q_probs)
            else:
                loss_q = distributional_cross_entropy(out["q_logits"], q_probs)
            if pi_target is not None:
                # Never blur d<=18 policy: use exact walk move for d<=18 and Bellman only for deep/hard states!
                deep_or_hard = is_hard | (depths >= 19)
                normal = ~deep_or_hard
                parts = []
                if normal.any():
                    parts.append(
                        F.cross_entropy(out["policy_logits"][normal].float(), walk_moves[normal], label_smoothing=0.02)
                    )
                if deep_or_hard.any():
                    parts.append(
                        distributional_cross_entropy(out["policy_logits"][deep_or_hard], pi_target[deep_or_hard])
                    )
                loss_pi = sum(parts) / len(parts)
            else:
                loss_pi = F.cross_entropy(out["policy_logits"].float(), walk_moves, label_smoothing=0.02)

            if run_wm:
                h_wm = self._raw_model.encode_latent(wm_feats)
                h_next_pred, cubie_logits = self._raw_model.predict_world(h_wm, wm_m)
                with torch.no_grad():
                    h_next_true = self.ema_model.encode_latent(wm_next_feats)
                loss_wm, wm_stats = compute_world_model_loss(
                    h_next_pred,
                    cubie_logits,
                    h_next_true,
                    wm_next_feats["cubies20"],
                    jepa_weight=self.cfg.jepa_weight,
                )
                self._last_wm_stats = {
                    "wm_cubie_acc": wm_stats["wm_cubie_acc"] * 100.0,
                    "wm_exact_acc": wm_stats["wm_exact_acc"] * 100.0,
                    "loss_wm": loss_wm.item(),
                }
                loss_total = loss_v + 1.0 * loss_q + 1.6 * loss_pi + self.cfg.wm_weight * loss_wm
            else:
                loss_total = loss_v + 1.0 * loss_q + 1.6 * loss_pi

        if self.scaler.is_enabled():
            self.scaler.scale(loss_total).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self._raw_model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(self._raw_model.parameters(), 1.0)
            self.optimizer.step()
        self._sync_ema(self.cfg.ema_decay)

        self.step += 1
        self.total_cubes_seen += B
        if self.use_cuda:
            torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        cubes_per_sec = B / dt
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if self.use_cuda else 0.0

        loss_val = float(loss_total.item())
        if math.isfinite(loss_val) and loss_val < self.best_loss:
            self.best_loss = loss_val
            self.best_loss_step = self.step
            self._capture_best_loss_cpu()
            if self.step - self._last_best_loss_save_step >= max(250, self.cfg.eval_every * 2):
                self._last_best_loss_save_step = self.step
                self.save_checkpoint(
                    os.path.join(self.cfg.checkpoint_dir, f"magi_{self.cfg.preset}_best_loss.pt")
                )

        return {
            "step": self.step,
            "phase": "Deep Bellman + Loop-Healing" if use_bellman else "Canonical Frontier + Physics",
            "cur_depth": self.cur_depth,
            "loss_total": round(loss_val, 4),
            "best_loss": round(self.best_loss, 4) if math.isfinite(self.best_loss) else None,
            "best_loss_step": self.best_loss_step,
            "loss_v": round(loss_v.item(), 4),
            "loss_q": round(loss_q.item(), 4),
            "loss_pi": round(loss_pi.item(), 4),
            "loss_wm": round(self._last_wm_stats["loss_wm"], 4),
            "wm_cubie_acc": round(self._last_wm_stats["wm_cubie_acc"], 2),
            "wm_exact_acc": round(self._last_wm_stats["wm_exact_acc"], 2),
            "lr": lr,
            "cubes_per_sec": round(cubes_per_sec, 1),
            "vram_mb": round(vram_mb, 1),
            "total_cubes_seen": self.total_cubes_seen,
            "hard_buffer_size": self.hard_buffer.size,
        }

    def run_eval_and_showcase(self, readonly: bool = False) -> dict:
        """Evaluate zero-search solve rates across depths, advance curriculum, and record 3D solves."""
        # Pick clean spread of depths up to cur_depth
        candidates = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 26]
        eval_depths = [d for d in candidates if d <= self.cur_depth]
        if self.cur_depth not in eval_depths:
            eval_depths.append(self.cur_depth)
        if readonly:
            # In inference UI mode, also show out-of-distribution deep generalization!
            for extra_d in (14, 16, 20):
                if extra_d not in eval_depths:
                    eval_depths.append(extra_d)
        eval_depths = sorted(set(eval_depths))

        res = batch_rollout_eval(
            self.env,
            self._raw_model,
            depths=eval_depths,
            cubes_per_depth=48,
            max_steps=max(60, max(eval_depths) * 2 + 16),
            collect_hard_states=(self.cfg.enable_bellman and not readonly),
        )
        if not readonly and self.cfg.enable_bellman and res["hard_states"].shape[0] > 0:
            self.hard_buffer.push(res["hard_states"])

        # Smooth curriculum progression all the way to max_depth=26 (never permanently stuck at d=13!)
        if not readonly:
            old_depth = self.cur_depth
            top_rate = res["by_depth"][self.cur_depth]["solve_rate"]
            if self.cur_depth < self.cfg.max_depth:
                if top_rate >= 85.0:
                    self.cur_depth = min(self.cfg.max_depth, self.cur_depth + 2)
                elif top_rate >= 68.0 or (self.cur_depth >= 14 and top_rate >= 55.0):
                    self.cur_depth = min(self.cfg.max_depth, self.cur_depth + 1)
                elif self.step > 0 and self.cfg.depth_ramp_steps > 0 and (self.step % self.cfg.depth_ramp_steps == 0):
                    step_inc = 2 if self.cur_depth >= 14 else 1
                    self.cur_depth = min(self.cfg.max_depth, self.cur_depth + step_inc)

            # Reset best_loss benchmark when advancing to a deeper depth tier so best_loss_model
            # always reflects the sharpest weights at our highest mastered depth!
            if self.cur_depth > old_depth:
                self.best_loss = float("inf")
                self.best_loss_step = self.step
                self._capture_best_loss_cpu()

        # Generate 6 visual 3D cube solve showcases for the live dashboard!
        showcase_depths = self._pick_showcase_depths()
        showcase = []
        for idx, (d, mode) in enumerate(showcase_depths):
            walks, moves = self.env.generate_canonical_walks(1, d)
            scramble_names = [MOVE_NAMES[int(m)] for m in moves[0].tolist()]
            if mode == "scramble":
                cur = self.env.solved_perm.clone()
                tgt = walks[0, d]
                label = f"Solved -> Scramble (d={d})"
            else:
                cur = walks[0, d]
                tgt = None
                label = f"Depth {d} Scramble"
            sol = self.solver.solve(
                cur,
                target_state=tgt,
                max_steps=max(40, d * 2 + 10),
                num_syms=8,
                restarts=1,
            )
            sol["id"] = idx
            sol["label"] = label
            sol["mode"] = mode
            sol["scramble_depth"] = d
            sol["scramble_moves"] = scramble_names
            sol["step_trained"] = self.step
            showcase.append(sol)

        eval_point = {
            "step": self.step,
            "cur_depth": self.cur_depth,
            "overall_solve_rate": res["overall_solve_rate"],
            "by_depth": res["by_depth"],
        }

        # Composite score for best checkpoint tracking (rewards both depth and solve rate)
        if not readonly:
            score = res["overall_solve_rate"] + self.cur_depth * 2.0
            if score > self.best_score:
                self.best_score = score
                self.save_checkpoint(os.path.join(self.cfg.checkpoint_dir, f"magi_{self.cfg.preset}_best.pt"))

        with self.bridge.lock:
            self.bridge.eval_history.append(eval_point)
            self.bridge.showcase_cubes = showcase
            self.bridge.current["overall_solve_rate"] = res["overall_solve_rate"]
            self.bridge.current["by_depth"] = res["by_depth"]

        return eval_point

    def _pick_showcase_depths(self) -> list[tuple[int, str]]:
        d = self.cur_depth
        ds = sorted(
            set(
                [
                    max(2, d // 4),
                    max(3, d // 2),
                    max(4, (d * 2) // 3),
                    max(5, d - 2),
                    d,
                ]
            )
        )
        while len(ds) < 5:
            ds.append(min(self.cfg.max_depth, ds[-1] + 1))
        items = [(x, "solve") for x in ds[:5]]
        # 6th cube showcases Goal-Conditioned "Solved -> Scrambled" using the exact same Repaint brain!
        items.append((max(3, min(8, d)), "scramble"))
        return items

    def save_checkpoint(self, path: str | None = None) -> str:
        os.makedirs(self.cfg.checkpoint_dir, exist_ok=True)
        is_periodic = path is None
        if path is None:
            path = os.path.join(self.cfg.checkpoint_dir, f"magi_{self.cfg.preset}_step{self.step}.pt")
        payload = {
            "step": self.step,
            "cur_depth": self.cur_depth,
            "best_score": self.best_score,
            "best_loss": self.best_loss,
            "best_loss_step": self.best_loss_step,
            "total_cubes_seen": self.total_cubes_seen,
            "model_config": asdict(self.model_cfg),
            "model_state": self._raw_model.state_dict(),
            "ema_state": self.ema_model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        torch.save(payload, path)
        if is_periodic and self.cfg.keep_last_ckpts > 0:
            self._prune_old_periodic_checkpoints()
        with self.bridge.lock:
            self.bridge.last_checkpoint = path
        return path

    def _prune_old_periodic_checkpoints(self):
        """Keep only the newest `keep_last_ckpts` periodic step checkpoints to save disk/Drive space."""
        prefix = f"magi_{self.cfg.preset}_step"
        try:
            files = [
                os.path.join(self.cfg.checkpoint_dir, f)
                for f in os.listdir(self.cfg.checkpoint_dir)
                if f.startswith(prefix) and f.endswith(".pt")
            ]
            files.sort(key=os.path.getmtime, reverse=True)
            for old in files[self.cfg.keep_last_ckpts :]:
                try:
                    os.remove(old)
                except OSError:
                    pass
        except OSError:
            pass

    def load_checkpoint(self, path: str, weights_only_init: bool = False):
        ckpt = load_checkpoint_data(path, map_location=self.device)
        self._raw_model.load_state_dict(ckpt["model_state"])
        if "ema_state" in ckpt:
            self.ema_model.load_state_dict(ckpt["ema_state"])
        else:
            self._sync_ema(0.0)
        if weights_only_init:
            # Keep fresh step=0, optimizer, and start_depth for clean Phase-2 deep continuation
            self._capture_best_loss_cpu()
            return
        if "optimizer_state" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception:
                pass
        self.step = int(ckpt.get("step", 0))
        self.cur_depth = int(ckpt.get("cur_depth", self.cur_depth))
        self.best_score = float(ckpt.get("best_score", -1.0))
        self.best_loss = float(ckpt.get("best_loss", float("inf")))
        self.best_loss_step = int(ckpt.get("best_loss_step", self.step))
        self.total_cubes_seen = int(ckpt.get("total_cubes_seen", 0))
        self._capture_best_loss_cpu()

    def train(self, log_console: bool = True):
        """Main training loop (runs smoothly alongside the live HTTP dashboard thread)."""
        with self.bridge.lock:
            self.bridge.status = "running"

        # Initial baseline evaluation at step 0 so the 3D dashboard lights up immediately!
        with self.bridge.gpu_lock:
            self.run_eval_and_showcase()

        while self.step < self.cfg.total_steps:
            if self.bridge.stop_requested:
                break
            if self.bridge.save_requested:
                with self.bridge.gpu_lock:
                    p = self.save_checkpoint()
                self.bridge.save_requested = False
                if log_console:
                    print(f"[Magi] Saved checkpoint -> {p}")
            if self.bridge.paused:
                time.sleep(0.15)
                continue

            with self.bridge.gpu_lock:
                metrics = self.train_step()

                # On-policy deep loop-mining (only when Bellman is explicitly enabled)
                if (
                    self.cfg.enable_bellman
                    and self.step >= self.cfg.bellman_start_step
                    and self.step % self.cfg.mine_every == 0
                    and self.step % self.cfg.eval_every != 0
                ):
                    mined = batch_rollout_eval(
                        self.env,
                        self._raw_model,
                        depths=[max(4, self.cur_depth - 2), self.cur_depth],
                        cubes_per_depth=64,
                        max_steps=max(35, self.cur_depth * 2 + 4),
                        collect_hard_states=True,
                    )
                    if mined["hard_states"].shape[0] > 0:
                        self.hard_buffer.push(mined["hard_states"])

                eval_res = None
                if self.step % self.cfg.eval_every == 0 or self.step == self.cfg.total_steps:
                    eval_res = self.run_eval_and_showcase()

                if self.step % self.cfg.save_every == 0:
                    self.save_checkpoint()

            elapsed = time.perf_counter() - self.start_time
            metrics["elapsed_sec"] = round(elapsed, 1)
            with self.bridge.lock:
                self.bridge.current.update(metrics)
                if self.step % 5 == 0 or self.step <= 20 or eval_res is not None:
                    self.bridge.history.append(metrics)

            if log_console and (self.step % 25 == 0 or eval_res is not None):
                extra = (
                    f" | eval_solve={eval_res['overall_solve_rate']:.1f}% (d<={eval_res['cur_depth']})"
                    if eval_res
                    else ""
                )
                print(
                    f"[step {self.step:>5}/{self.cfg.total_steps}] "
                    f"d={metrics['cur_depth']:>2} | loss={metrics['loss_total']:.3f} "
                    f"(V={metrics['loss_v']:.2f} Q={metrics['loss_q']:.2f} Pi={metrics['loss_pi']:.2f} WM={metrics['loss_wm']:.2f}) "
                    f"| phys={metrics['wm_cubie_acc']:.1f}% | {metrics['cubes_per_sec']:,.0f} c/s "
                    f"| VRAM={metrics['vram_mb']:.0f}MB{extra}"
                )

        with self.bridge.gpu_lock:
            final_path = self.save_checkpoint(
                os.path.join(self.cfg.checkpoint_dir, f"magi_{self.cfg.preset}_latest.pt")
            )
        with self.bridge.lock:
            self.bridge.status = "finished"
        if log_console:
            print(f"[Magi] Training finished! Final checkpoint: {final_path}")
