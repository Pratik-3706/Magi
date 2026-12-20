"""CLI entrypoint to train MagiNet with the live dark-theme 3D dashboard."""

import argparse
import os
import sys
import time
import webbrowser

# Ensure repo root is importable whether invoked as `python scripts/train.py` or `python -m scripts.train`
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.magi_net import PRESETS
from src.training.trainer import MagiTrainer, TrainConfig
from src.dashboard.server import DashboardServer


def parse_args():
    p = argparse.ArgumentParser(description="Train standalone MagiNet Rubik's Cube AI on GPU.")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="fast",
                   help="Model size: fast (~5.9M), medium (~24M), full (~66M), xl (~94.5M)")
    p.add_argument("--steps", type=int, default=20_000, help="Total optimizer steps")
    p.add_argument("--batch-size", type=int, default=None, help="Override preset batch size")
    p.add_argument("--lr", type=float, default=None, help="Override preset peak learning rate")
    p.add_argument("--start-depth", type=int, default=6, help="Initial curriculum max scramble depth")
    p.add_argument("--max-depth", type=int, default=26, help="Final target scramble depth (QTM God's number = 26)")
    p.add_argument("--bellman-start", type=int, default=25_000, help="Step to activate deep Bellman + Loop-Healing (also auto-enables at d>=18)")
    p.add_argument("--eval-every", type=int, default=100, help="Steps between evaluations & 3D showcase refreshes")
    p.add_argument("--save-every", type=int, default=1000, help="Steps between periodic checkpoints")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for model checkpoints")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt file to resume from")
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (+40-60% speed on Linux/Colab A100/L4)")
    p.add_argument("--port", type=int, default=8080, help="Local port for the live 3D dashboard")
    p.add_argument("--no-dashboard", action="store_true", help="Disable web dashboard")
    p.add_argument("--open", action="store_true", help="Automatically open dashboard in default browser")
    p.add_argument("--keep-alive", action="store_true", help="Keep dashboard running after training finishes")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = TrainConfig(
        preset=args.preset,
        total_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        start_depth=args.start_depth,
        max_depth=args.max_depth,
        bellman_start_step=args.bellman_start,
        eval_every=args.eval_every,
        save_every=args.save_every,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume,
        device=args.device,
        compile_model=args.compile,
    )

    trainer = MagiTrainer(cfg)
    info = trainer.bridge.model_info
    print(
        f"[Magi] Model={info['preset']} ({info['parameters']:,} params, "
        f"{info['num_blocks']}x{info['num_loops']}={info['effective_layers']} eff. layers) "
        f"| Device={info['gpu_name']} | Batch={info['batch_size']} | LR={info['lr']}"
    )

    server = None
    if not args.no_dashboard:
        server = DashboardServer(trainer.bridge, host="127.0.0.1", port=args.port)
        url = server.start()
        print(f"[Magi] Live 3D Dashboard -> {url}")
        if args.open:
            webbrowser.open(url)

    try:
        trainer.train(log_console=True)
        if server is not None and args.keep_alive:
            print("[Magi] Training finished. Dashboard still live — press Ctrl+C to exit.")
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Magi] Interrupted — saving safe checkpoint...")
        path = trainer.save_checkpoint(
            os.path.join(cfg.checkpoint_dir, f"magi_{cfg.preset}_interrupted.pt")
        )
        print(f"[Magi] Saved -> {path}")
    finally:
        if server is not None:
            server.stop()


if __name__ == "__main__":
    main()
