"""Standalone zero-search inference CLI & 3D UI viewer for a trained MagiNet checkpoint."""

import argparse
import os
import sys
import time
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.cube.env import GPUCubeEnv
from src.cube.moves import MOVE_NAMES
from src.models.checkpoint import load_checkpoint_data
from src.models.magi_net import HistoryAdapter, MagiConfig, MagiNet
from src.training.solver import MagiSolver
from src.training.trainer import MagiTrainer, TrainConfig
from src.dashboard.server import DashboardServer


def parse_move_string(text: str) -> list[int]:
    """Parse standard Singmaster notation (e.g. \"R U R' U' F2 L'\") into QTM move IDs."""
    name_to_id = {n: i for i, n in enumerate(MOVE_NAMES)}
    out = []
    for tok in text.strip().split():
        if tok.endswith("2") and tok[:-1] in name_to_id:
            m = name_to_id[tok[:-1]]
            out.extend([m, m])
        elif tok in name_to_id:
            out.append(name_to_id[tok])
        else:
            raise ValueError(f"Unknown move token '{tok}'. Valid moves: {MOVE_NAMES} (or with '2').")
    return out


def load_model(checkpoint_path: str, device: str = "cuda"):
    env = GPUCubeEnv(device)
    ckpt = load_checkpoint_data(checkpoint_path, map_location=env.device)
    mcfg = MagiConfig(**ckpt["model_config"])
    model = MagiNet(mcfg).to(env.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    adapter = None
    if ckpt.get("adapter_state"):
        adapter = HistoryAdapter().to(env.device)
        adapter.load_state_dict(ckpt["adapter_state"], strict=True)
        adapter.eval()
    return env, model, ckpt, adapter


def parse_args():
    p = argparse.ArgumentParser(description="Solve a Rubik's Cube with a trained MagiNet (zero search).")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pt checkpoint")
    p.add_argument("--depth", type=int, default=12, help="Random scramble depth (if --scramble/--colors omitted)")
    p.add_argument("--scramble", type=str, default=None, help="Scramble moves e.g. \"R U R' U' F2\"")
    p.add_argument("--colors", type=str, default=None, help="54 comma-separated facelet color IDs (0..5)")
    p.add_argument("--syms", type=int, default=8, choices=[1, 8, 16, 48], help="O_h symmetry views on current state")
    p.add_argument("--restarts", type=int, default=3, help="Max independent zero-search neural attempts")
    p.add_argument("--max-steps", type=int, default=80, help="Max moves per attempt")
    p.add_argument("--open", action="store_true", help="Pure neural 1-view unmasked OPEN mode (Magi v3.6 HistoryAdapter; zero hard masks/taboo)")
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    p.add_argument("--ui", action="store_true", help="Launch interactive 3D dark-theme web UI with this model")
    p.add_argument("--port", type=int, default=8080, help="Port when using --ui")
    return p.parse_args()


def main():
    args = parse_args()

    if args.ui:
        ckpt = load_checkpoint_data(args.checkpoint, map_location="cpu")
        preset = ckpt["model_config"].get("name", "fast")
        trainer = MagiTrainer(TrainConfig(preset=preset, resume_from=args.checkpoint, device=args.device))
        with trainer.bridge.lock:
            trainer.bridge.status = "finished"
            trainer.bridge.current.update({
                "step": trainer.step,
                "cur_depth": trainer.cur_depth,
                "phase": f"Loaded: {os.path.basename(args.checkpoint)} (step {trainer.step:,})",
                "best_loss": round(trainer.best_loss, 4) if trainer.best_loss < 1e9 else None,
                "best_loss_step": trainer.best_loss_step,
                "total_cubes_seen": trainer.total_cubes_seen,
                "vram_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
            })
            trainer.bridge.last_checkpoint = args.checkpoint
        with trainer.bridge.gpu_lock:
            trainer.run_eval_and_showcase(readonly=True)
        trainer.solver.enable_fast()
        server = DashboardServer(trainer.bridge, host="127.0.0.1", port=args.port)
        url = server.start()
        print(f"[Magi] Inference 3D UI live at {url} (Press Ctrl+C to quit)", flush=True)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.stop()
        return

    env, model, ckpt, adapter = load_model(args.checkpoint, device=args.device)
    penalty_scale = float(ckpt.get("penalty_scale", 20.0))
    solver = MagiSolver(env, model, fast=True, adapter=adapter, penalty_scale=penalty_scale)
    extra = f" + HistoryAdapter ({sum(p.numel() for p in adapter.parameters()):,} params)" if adapter is not None else ""
    print(f"[Magi] Loaded {args.checkpoint} ({model.count_parameters():,} params{extra}, step={ckpt.get('step', '?')})")

    if args.colors:
        vals = [int(x.strip()) for x in args.colors.split(",")]
        if len(vals) != 54:
            raise ValueError(f"Expected 54 comma-separated sticker colors, got {len(vals)}.")
        cur = torch.tensor(vals, device=env.device, dtype=torch.long)
        scramble_desc = "custom 54-color arrangement"
    elif args.scramble:
        m_ids = parse_move_string(args.scramble)
        cur = env.solved_perms(1)
        for m in m_ids:
            cur = env.apply_moves(cur, torch.tensor([m], device=env.device))
        cur = cur[0]
        scramble_desc = args.scramble
    else:
        walks, moves = env.generate_canonical_walks(1, args.depth)
        cur = walks[0, args.depth]
        scramble_desc = " ".join(MOVE_NAMES[int(m)] for m in moves[0].tolist())

    res = solver.solve(
        cur,
        max_steps=args.max_steps,
        num_syms=1 if args.open else args.syms,
        restarts=1 if args.open else args.restarts,
        open_mode=args.open,
    )
    print(f"Scramble : {scramble_desc}")
    print(f"Solved   : {res['solved']} (in {res['steps']} moves, {res['elapsed_ms']} ms, attempts={res['attempts']})")
    print(f"Solution : {' '.join(res['move_names']) if res['move_names'] else '(already solved)'}")


if __name__ == "__main__":
    main()
