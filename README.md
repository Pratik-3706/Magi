# Magi

A standalone neural network (~66M parameters) that solves a 3x3 Rubik's Cube on its own — no search algorithms (no A*, MCTS, beam search, CFOP, or Kociemba), no lookup tables, and no LLMs. Built in PyTorch to train on a 4 GB RTX 2050.

## Architecture (`MagiNet`)

```text
Current Cube (A) + Target Cube (B)
        │  repaint: rel = inv(B)[A]   (handles scramble->solve, solve->scramble, and A->B)
        ▼
20 Cubies + 48 Colors + QTM Parity  ──►  EmbeddingBag Encoder (dim D)
        │
        ▼
N Pre-RMSNorm SwiGLU Blocks (looped K times with input anchor skip)
        │
        ├──► Policy Head (12)       next move logits
        ├──► Value Head (27)        distance distribution (0..26, HL-Gauss + parity mask)
        ├──► Q-Head (12 x 27)       post-move distance for all 12 moves in one pass
        └──► World-Model Head       predicts next 20 cubies + latent state after a move
```

**Training:**
- GPU-native canonical QTM walks (`uint8` permutations) + 48x 3D octahedral symmetry augmentation.
- `bfloat16` mixed precision + fused AdamW (~1.3 GB VRAM for the 66M `full` model).
- Adaptive depth curriculum (`d=6 -> 26`), 1-step GPU Bellman updates with an EMA target net, and an on-policy loop-healing buffer that retrains on cubes where the solver got stuck.

**Presets:** `fast` (5.9M) · `medium` (24M) · `full` (66M) · `xl` (94.5M).

## Usage

```powershell
# Run tests
.\venv\Scripts\python.exe -m pytest

# Train + open live 3D dashboard (http://127.0.0.1:8080)
.\venv\Scripts\python.exe -m scripts.train --preset full --steps 40000 --open --keep-alive

# Resume from a checkpoint
.\venv\Scripts\python.exe -m scripts.train --preset full --resume checkpoints\magi_full_step2000.pt --open

# Solve a scramble from CLI
.\venv\Scripts\python.exe -m scripts.solve --checkpoint checkpoints\magi_full_best_loss.pt --scramble "R U F' L D' R"
```

*Note: AI was used to build the 3D web dashboard UI, Brainstorming and coding assistance  only.*
