<p align="center">
  <img src="src/assets/logo.png" alt="Magi Logo" width="145" />
</p>

<h1 align="center">Magi</h1>

<p align="center">
  Standalone 66M-parameter neural network that solves a 3x3 Rubik's Cube with <strong>zero tree search</strong>.
</p>

<p align="center">
  <a href="https://huggingface.co/Pratik-3706/Magi">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Download%20Safetensors%20Weights-FFD21E?style=for-the-badge&labelColor=1F2937" alt="Hugging Face Model Weights" />
  </a>
</p>

No A\*, MCTS, beam search, CFOP, Kociemba, lookup tables, or LLMs. Built in PyTorch to train on a 4 GB RTX 2050 / Colab GPU. One standalone model handles `Scramble -> Solved`, `Solved -> Pattern`, arbitrary `A -> B` Repainting, and a **100.0% exact cube-physics World Model**.

## Benchmarks (1,000 Unseen Cubes, Zero Tree Search)

Evaluated on **1,000 unseen stratified cubes** (`seed=2026`, 125/depth across QTM `d=4..26` and 25-move WCA random scrambles) plus **1,000 uniform random legal 3x3 cubes** (`seed=20260001`, `max_steps=80`, RTX 2050). Every model gets the same `O_h` 8-angle (`8x3`) zero-search harness and every solution is verified bit-exact.

**Magi v3.6** (`66.1M` = `MagiNet` + 123K `HistoryAdapter`, trained via One-View RL + 8x3->1x1 self-distillation in [`colab_train_rl_dist.ipynb`](colab_train_rl_dist.ipynb)) reaches **`99.0%` (990/1,000)** in unmasked **`1v OPEN`** mode (no hard cancellation mask, no visited-state guard, no tree search — beating AlphaCube-base's `98.3%`), **`99.1%`** in standard 1-view, and **`100.0%` (1,000/1,000)** in `8x3` (`44.2` avg QTM, `145 ms/cube`) and `48x3` (`43.8` avg QTM).

![Zero-Search 1,000-Cube Benchmark Table](src/assets/benchmark_magi_1000.png)

![Zero-Search 1,000-Cube Bar Comparison](src/assets/benchmark_bargraphs_1000.png)

## Architecture (`MagiNet`)

```text
Current Cube (A) + Target Cube (B)
        │  repaint: rel = inv(B)[A]   (handles scramble->solve, solve->scramble, and A->B)
        ▼
20 Cubies + 48 Colors + QTM Parity  ──►  EmbeddingBag Encoder (dim 1280)
        │
        ▼
6 Pre-RMSNorm SwiGLU Blocks (looped 2x = 12 effective layers, input anchor skip)
        │
        ├──► Policy Head (12)       next move logits (QTM-12)
        ├──► Value Head (27)        distance distribution (0..26, HL-Gauss + parity mask)
        ├──► Q-Head (12 x 27)       post-move distance for all 12 moves in one pass
        └──► World-Model Head       predicts next 20 cubies + latent state after a move (100% acc)
```

**Training & Inference:**
- GPU-native canonical QTM walks (`uint8` permutations) + 48x octahedral (`O_h`) symmetry augmentation.
- `bfloat16` mixed precision + fused AdamW (~1.5 GB VRAM for the 66M `full` model).
- Multi-stage training: v2 curriculum pre-training (`d=6 -> 26`), v2.5 counterfactual highway & trap-margin post-training (`src/training/post_train.py`), and v3.6 one-view RL + 8x3->1x1 self-distillation + 123K learned `HistoryAdapter` (`colab_train_rl_dist.ipynb`).
- Static-FP16 folded-embedding + 4-step CUDA-Graph inference engine (`FastMagiEngine`, ~145 ms/cube on RTX 2050).

**Presets:** `fast` (5.9M) · `medium` (24M) · `full` (66M) · `xl` (94.5M).

## Usage

```bash
# Install dependencies
pip install -r requirements.txt
pip install huggingface_hub

# Download flagship v2.5 weights (66M safetensors, 800/800 at 8x3)
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Pratik-3706/Magi', 'magi_v25_step12000.safetensors', local_dir='checkpoints'))"

# Solve a scramble from CLI (zero search)
python -m scripts.solve --checkpoint checkpoints/magi_v25_step12000.safetensors --scramble "R U F' L D' R" --syms 8 --restarts 3

# Launch the live 3D web dashboard (http://127.0.0.1:8080)
python -m scripts.solve --checkpoint checkpoints/magi_v25_step12000.safetensors --ui --port 8080

# Run tests
python -m pytest

# Train from scratch + open live 3D dashboard
python -m scripts.train --preset full --steps 80000 --open --keep-alive

# Run v2.5 post-training from a base checkpoint
python -m scripts.post_train --init checkpoints/magi_full_step80000.safetensors
```

*Note: AI was used to build the 3D web dashboard UI, brainstorming, and coding assistance only.*
