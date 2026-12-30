"""Public high-level API for MagiNet (`magi`, `magi_open`, `magi_flash`, `magi_full`, `Solver`).

Design invariants:
  - Lazy per-model loading: importing `maginet` triggers zero downloads and zero allocations.
  - Shared engine cache: `magi`, `magi_open`, and `magi_full` share one loaded v3.6 weights instance.
  - `magi_flash` downloads ONLY the 62.2 MB INT8 ONNX model and runs on CPU without requiring a GPU.
  - Thread-safe execution and independent 54-sticker CPU verification on every solve.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import re
import threading
from typing import Any, Sequence

import numpy as np
import torch

from maginet._cube import (
    MOVE_NAMES,
    CubeEnv,
    apply_move_ids_cpu,
    parse_scramble,
    verify_solution_cpu,
)
from maginet._engine import FastTorchEngine, OnnxFlashEngine
from maginet._model import load_safetensors_checkpoint
from maginet.registry import MODEL_REGISTRY, download_model, resolve_model_spec

_DEVICE_RE = re.compile(r"^(auto|cpu|mps|cuda(:\d{1,2})?)$")
_CACHE_LOCK = threading.RLock()
_TORCH_ENGINES: dict[tuple[str, str], tuple[FastTorchEngine, threading.RLock]] = {}
_ONNX_ENGINES: dict[str, tuple[OnnxFlashEngine, threading.RLock]] = {}


def _resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        dev_str = str(device)
    elif isinstance(device, str):
        dev_str = device.strip().lower()
    else:
        raise TypeError(f"device must be str or torch.device, got {type(device).__name__}.")
    if not _DEVICE_RE.match(dev_str):
        raise ValueError(f"Invalid device specifier: {dev_str!r}. Expected 'auto', 'cpu', 'cuda', 'cuda:N', or 'mps'.")
    if dev_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    if dev_str == "cuda":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device("cuda:0")
    if dev_str.startswith("cuda:"):
        idx = int(dev_str.split(":")[1])
        if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
            raise ValueError(f"Requested CUDA device {dev_str!r} is not available.")
        return torch.device(dev_str)
    if dev_str == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("Requested MPS device is not available.")
        return torch.device("mps")
    return torch.device("cpu")


def _validate_bounds(max_steps: int, num_syms: int, restarts: int) -> None:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not (1 <= max_steps <= 200):
        raise ValueError(f"max_steps must be an int in [1, 200], got {max_steps!r}.")
    if isinstance(num_syms, bool) or not isinstance(num_syms, int) or not (1 <= num_syms <= 48):
        raise ValueError(f"num_syms must be an int in [1, 48], got {num_syms!r}.")
    if isinstance(restarts, bool) or not isinstance(restarts, int) or not (1 <= restarts <= 16):
        raise ValueError(f"restarts must be an int in [1, 16], got {restarts!r}.")


@dataclass(frozen=True)
class SolveResult:
    """Verified result returned by every MagiNet solver call."""

    solved: bool
    verified: bool
    solution: str
    moves: tuple[str, ...]
    move_ids: tuple[int, ...]
    qtm: int
    ms: float
    attempts: int
    model: str
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __str__(self) -> str:
        status = "SOLVED (verified)" if (self.solved and self.verified) else "UNSOLVED"
        return f"SolveResult({status}, qtm={self.qtm}, ms={self.ms:.1f}, model={self.model!r}, mode={self.mode!r})"


class Solver:
    """Configurable zero-search MagiNet Rubik's Cube solver.

    Downloads ONLY its own single model artifact lazily on first `load()` or `solve()`.
    """

    def __init__(
        self,
        model: str = "v3.6",
        *,
        mode: str = "8x3",
        device: str | torch.device = "auto",
        checkpoint: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        local_files_only: bool = False,
        verify_sha256: bool = True,
    ):
        self.model_name = model
        self.mode = mode.strip().lower()
        if self.mode not in ("8x3", "48x3", "1v", "open", "flash"):
            raise ValueError(f"Unknown mode {mode!r}. Expected one of: '8x3', '48x3', '1v', 'open', 'flash'.")
        self._device_spec = device
        self._checkpoint_override = Path(checkpoint) if checkpoint is not None else None
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._local_files_only = bool(local_files_only)
        self._verify_sha256 = bool(verify_sha256)

        self._torch_engine: FastTorchEngine | None = None
        self._onnx_engine: OnnxFlashEngine | None = None
        self._exec_lock: threading.RLock | None = None
        self._loaded_spec_name: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._torch_engine is not None or self._onnx_engine is not None

    def load(
        self,
        *,
        device: str | torch.device | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        local_files_only: bool | None = None,
    ) -> "Solver":
        """Download (if needed), SHA-256 verify, and load ONLY this solver's model into memory."""
        if device is not None:
            self._device_spec = device
        if checkpoint is not None:
            self._checkpoint_override = Path(checkpoint)
        if cache_dir is not None:
            self._cache_dir = Path(cache_dir)
        if local_files_only is not None:
            self._local_files_only = bool(local_files_only)

        with _CACHE_LOCK:
            if self._checkpoint_override is not None:
                ckpt_path = self._checkpoint_override.resolve()
                if ckpt_path.suffix.lower() == ".onnx":
                    self._load_onnx_cached(ckpt_path, label=ckpt_path.name)
                else:
                    dev = _resolve_device(self._device_spec)
                    self._load_torch_cached(ckpt_path, dev, label=ckpt_path.name)
                return self

            spec = resolve_model_spec("flash" if self.mode == "flash" else self.model_name)
            artifact_path, spec = download_model(
                spec.name,
                cache_dir=self._cache_dir,
                local_files_only=self._local_files_only,
                verify_sha256=self._verify_sha256,
            )

            if spec.backend == "onnx":
                self._load_onnx_cached(artifact_path, label=spec.name)
            else:
                dev = _resolve_device(self._device_spec)
                self._load_torch_cached(artifact_path, dev, label=spec.name)
            return self

    def _load_torch_cached(self, ckpt_path: Path, device: torch.device, label: str) -> None:
        key = (str(ckpt_path.resolve()), str(device))
        entry = _TORCH_ENGINES.get(key)
        if entry is None:
            model, adapter, penalty_scale, _ = load_safetensors_checkpoint(ckpt_path, device)
            env = CubeEnv(device)
            engine = FastTorchEngine(env, model, adapter=adapter, penalty_scale=penalty_scale)
            entry = (engine, threading.RLock())
            _TORCH_ENGINES[key] = entry
        self._torch_engine, self._exec_lock = entry
        self._onnx_engine = None
        self._loaded_spec_name = label

    def _load_onnx_cached(self, onnx_path: Path, label: str) -> None:
        key = str(onnx_path.resolve())
        entry = _ONNX_ENGINES.get(key)
        if entry is None:
            engine = OnnxFlashEngine(onnx_path)
            entry = (engine, threading.RLock())
            _ONNX_ENGINES[key] = entry
        self._onnx_engine, self._exec_lock = entry
        self._torch_engine = None
        self._loaded_spec_name = label

    def solve(
        self,
        scramble: str | Sequence[str],
        *,
        target: str | Sequence[str] | None = None,
        max_steps: int = 80,
        num_syms: int | None = None,
        restarts: int | None = None,
        open_mode: bool | None = None,
    ) -> SolveResult:
        """Solve a Singmaster scramble (or repaint `scramble -> target`) with zero tree search.

        Every solution is independently replay-verified on a 54-sticker CPU simulator.
        """
        scramble_ids = parse_scramble(scramble)
        target_ids = parse_scramble(target) if target is not None else None

        solved_id = np.arange(54, dtype=np.uint8)
        start_perm = apply_move_ids_cpu(solved_id, scramble_ids)
        target_perm = apply_move_ids_cpu(solved_id, target_ids) if target_ids is not None else None

        if not self.is_loaded:
            self.load()

        # Resolve mode defaults
        if self._onnx_engine is not None:
            _validate_bounds(max_steps, 1, 1)
            assert self._exec_lock is not None
            with self._exec_lock:
                solved, move_ids, attempts, ms = self._onnx_engine.solve_perm(
                    start_perm, target_perm, max_steps=max_steps
                )
            eff_mode = "flash (1v OPEN INT8)"
        else:
            assert self._torch_engine is not None and self._exec_lock is not None
            if open_mode is None:
                eff_open = self.mode == "open"
            else:
                eff_open = bool(open_mode)

            if num_syms is None:
                if eff_open or self.mode == "1v":
                    eff_syms = 1
                elif self.mode == "48x3":
                    eff_syms = 48
                else:
                    eff_syms = 8
            else:
                eff_syms = num_syms

            if restarts is None:
                eff_restarts = 1 if (eff_open or self.mode == "1v") else 3
            else:
                eff_restarts = restarts

            _validate_bounds(max_steps, eff_syms, eff_restarts)
            with self._exec_lock:
                solved, move_ids, attempts, ms = self._torch_engine.solve_perm(
                    start_perm,
                    target_perm,
                    open_mode=eff_open,
                    num_syms=eff_syms,
                    restarts=eff_restarts,
                    max_steps=max_steps,
                )
            eff_mode = "1v OPEN" if eff_open else (f"{eff_syms}x{eff_restarts}" if eff_restarts > 1 else f"{eff_syms}v FULL")

        # Mandatory independent 54-sticker CPU replay verification
        verified = verify_solution_cpu(start_perm, move_ids, target_perm)
        solved_final = bool(solved and verified)
        move_names = tuple(MOVE_NAMES[m] for m in move_ids)
        return SolveResult(
            solved=solved_final,
            verified=verified,
            solution=" ".join(move_names),
            moves=move_names,
            move_ids=tuple(int(m) for m in move_ids),
            qtm=len(move_ids),
            ms=round(float(ms), 2),
            attempts=int(attempts),
            model=self._loaded_spec_name or self.model_name,
            mode=eff_mode,
        )


# ---------------------------------------------------------------------------
# Lazy pre-configured solver instances (zero downloads on import)
# ---------------------------------------------------------------------------

#: Default flagship Magi v3.6 (66.1M, 8x3 zero-search -> 100.0% solve rate).
magi = Solver(model="v3.6", mode="8x3")

#: Pure neural single-view Magi v3.6 (66.1M, 1v OPEN with Casper, zero hard guards).
magi_open = Solver(model="v3.6", mode="open")

#: Compact 62.2 MB INT8 ONNX single-view build (fast CPU inference, no GPU required).
magi_flash = Solver(model="flash", mode="flash")

#: Maximum-symmetry Magi v3.6 (66.1M, 48x3 -> 100.0% solve rate, shortest QTM).
magi_full = Solver(model="v3.6", mode="48x3")

_DEFAULT_SOLVER: Solver = magi


def list_models() -> dict[str, dict[str, Any]]:
    """Return metadata for all allowlisted MagiNet models hosted on Hugging Face."""
    return {
        name: {
            "filename": spec.filename,
            "backend": spec.backend,
            "size_mb": round(spec.size_bytes / 1e6, 1),
            "params": spec.params,
            "sha256": spec.sha256,
            "description": spec.description,
        }
        for name, spec in MODEL_REGISTRY.items()
    }


def load(
    model: str = "v3.6",
    *,
    mode: str | None = None,
    device: str | torch.device = "auto",
    checkpoint: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
) -> Solver:
    """AlphaCube-style helper: download, verify, load a single model, and set it as default for `maginet.solve()`."""
    global _DEFAULT_SOLVER
    spec_key = model.strip().lower() if checkpoint is None else "custom"
    if mode is None:
        if spec_key in ("flash", "int8", "onnx"):
            eff_mode = "flash"
        elif spec_key == "open":
            eff_mode = "open"
        elif spec_key == "full":
            eff_mode = "48x3"
        else:
            eff_mode = "8x3"
    else:
        eff_mode = mode

    solver = Solver(
        model=model,
        mode=eff_mode,
        device=device,
        checkpoint=checkpoint,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    solver.load()
    _DEFAULT_SOLVER = solver
    return solver


def solve(
    scramble: str | Sequence[str],
    *,
    target: str | Sequence[str] | None = None,
    max_steps: int = 80,
    num_syms: int | None = None,
    restarts: int | None = None,
    open_mode: bool | None = None,
) -> SolveResult:
    """Solve a scramble using the currently active default solver (defaults to `magi` v3.6 8x3)."""
    return _DEFAULT_SOLVER.solve(
        scramble,
        target=target,
        max_steps=max_steps,
        num_syms=num_syms,
        restarts=restarts,
        open_mode=open_mode,
    )
