"""Hardened command-line interface for `maginet`."""

from __future__ import annotations

import argparse
import json
import sys

from maginet.api import Solver, list_models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="maginet",
        description="MagiNet — Zero-search neural Rubik's Cube solver (Melchior, Balthasar & Casper)",
    )
    parser.add_argument(
        "scramble",
        nargs="?",
        help='Singmaster scramble string, e.g. "R U R\' F2 D L2 B U2 R2 F\' D2 L U B2 R\' D F2 U\' L2"',
    )
    parser.add_argument(
        "--preset",
        choices=["magi", "open", "flash", "full"],
        default="magi",
        help="Solver preset: magi (v3.6 8x3, default), open (v3.6 1v OPEN), flash (62MB INT8 CPU), full (v3.6 48x3)",
    )
    parser.add_argument("--target", default=None, help="Optional target pattern scramble for A -> B repainting")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda, cuda:0, mps")
    parser.add_argument("--max-steps", type=int, default=80, help="Maximum QTM steps (1..200, default 80)")
    parser.add_argument("--checkpoint", default=None, help="Optional local .safetensors or .onnx checkpoint path")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON output")
    parser.add_argument("--list-models", action="store_true", help="List available models with SHA-256 digests")
    args = parser.parse_args(argv)

    if args.list_models:
        print(json.dumps(list_models(), indent=2))
        return 0

    if not args.scramble:
        parser.error("Provide a Singmaster scramble string (or pass --list-models).")

    preset_map = {
        "magi": ("v3.6", "8x3"),
        "open": ("v3.6", "open"),
        "flash": ("flash", "flash"),
        "full": ("v3.6", "48x3"),
    }
    model_name, mode = preset_map[args.preset]
    solver = Solver(model=model_name, mode=mode, device=args.device, checkpoint=args.checkpoint)
    res = solver.solve(args.scramble, target=args.target, max_steps=args.max_steps)

    if args.as_json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        badge = "SOLVED (CPU verified)" if (res.solved and res.verified) else "UNSOLVED"
        print(f"[{badge}] model={res.model} mode={res.mode} qtm={res.qtm} ms={res.ms:.1f}")
        print(res.solution)
    return 0 if (res.solved and res.verified) else 1


if __name__ == "__main__":
    sys.exit(main())
