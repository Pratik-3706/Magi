"""CLI entry point for Phase 2 Self-Shortening Counterfactual Highway post-training."""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.training.post_train import MagiPostTrainer, PostTrainConfig


def parse_args():
    p = argparse.ArgumentParser(description="Post-train MagiNet from a trained checkpoint (no training from scratch).")
    p.add_argument("--init", type=str, required=True, help="Trained base checkpoint (.pt), e.g. magi_full_step80000.pt")
    p.add_argument("--out-dir", type=str, default="checkpoints/post_train", help="Output directory for v2.5 checkpoints")
    p.add_argument("--rounds", type=int, default=3, help="Self-shortening rounds")
    p.add_argument("--steps-per-round", type=int, default=4000, help="Gradient steps per round")
    p.add_argument("--batch-size", type=int, default=2048, help="Total batch size (75%% fresh walks + 25%% hw/trap x4)")
    p.add_argument("--fresh-ratio", type=float, default=0.75, help="Fraction of infinite fresh d=1..26 walks")
    p.add_argument("--lr", type=float, default=2.5e-5, help="Peak learning rate")
    p.add_argument("--mine-every", type=int, default=15, help="Mine counterfactual rollouts every N steps")
    p.add_argument("--mine-cubes", type=int, default=192, help="Cubes mined per mining call (x16 rollouts)")
    p.add_argument("--eval-every", type=int, default=500, help="Validate on disjoint seed=1337 every N steps")
    p.add_argument("--save-every", type=int, default=2000, help="Save periodic checkpoint every N steps")
    p.add_argument("--no-compile", action="store_true", help="Disable torch.compile")
    p.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = PostTrainConfig(
        init_checkpoint=args.init,
        output_dir=args.out_dir,
        rounds=args.rounds,
        steps_per_round=args.steps_per_round,
        batch_size=args.batch_size,
        fresh_ratio=args.fresh_ratio,
        peak_lr=args.lr,
        mine_every=args.mine_every,
        mine_cubes=args.mine_cubes,
        eval_every=args.eval_every,
        save_every=args.save_every,
        compile_model=not args.no_compile,
        device=args.device,
    )
    trainer = MagiPostTrainer(cfg)
    try:
        trainer.train()
    except KeyboardInterrupt:
        p = trainer.save_checkpoint(os.path.join(cfg.output_dir, "magi_v25_interrupted.pt"), use_ema=True)
        print(f"\n[Post-Train] Interrupted — saved {p}", flush=True)


if __name__ == "__main__":
    main()
