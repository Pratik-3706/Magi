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
  <a href="https://pratik-3706.github.io/Magi/">
    <img src="https://img.shields.io/badge/Live%20Demo-Run%20in%20Browser%20(ONNX)-C9471B?style=for-the-badge&labelColor=1F2937" alt="Run Magi v3.6 in Browser" />
  </a>
  <a href="PAPER.md">
    <img src="https://img.shields.io/badge/Research%20Paper-Melchior%20%C2%B7%20Balthasar%20%C2%B7%20Casper-1D4ED8?style=for-the-badge&labelColor=1F2937" alt="Magi Research Paper" />
  </a>
</p>

No A\*, MCTS, beam search, CFOP, Kociemba, lookup tables, or LLMs. Built in PyTorch to train on a 4 GB RTX 2050 / Colab GPU. One standalone model handles `Scramble -> Solved`, `Solved -> Pattern`, arbitrary `A -> B` Repainting, and a **100.0% exact cube-physics World Model**.

## Benchmarks (Equal 80-QTM Budget, Zero Tree Search)

Evaluated with an **equal 80-QTM budget** (quarter-turn = 1 QTM, half-turn = 2 QTM, Magi BF16 + FP32 `HistoryAdapter`, AlphaCube/FrugalCube FP32, RTX 2050) across **1,000 unseen stratified cubes** (`seed=2026`, 125/depth across QTM `d=4..26` and `WCA-25`) plus **4,000 uniform random legal 3x3 cubes** (`seed=20260002`, exact WCA random-state). Every model gets the same `O_h` 8-angle (`8x3`) zero-search harness and every solution is verified bit-exact on CPU.

**Magi v3.6** (`66.1M` = `MagiNet` + 123K `HistoryAdapter`, trained via One-View RL + `8x3 -> 1x1` self-distillation in [`colab_train_rl_dist.ipynb`](colab_train_rl_dist.ipynb)) beats AlphaCube-large (`118.9M`) on solve rate in every mode:
- **Stratified 1,000:** **`98.9%`** `1v OPEN` (`149 ms`, vs `68.2%`), **`99.0%`** `1v FULL` (`161 ms`, vs `98.6%`), and **`100.0%` (`1,000/1,000`)** at `8x3` (`44.2` QTM, `142 ms`) & `48x3` (`44.0` QTM, `168 ms`).
- **Uniform 4,000:** **`97.2%`** (`3,887/4,000`) `1v OPEN` (vs `45.9%`), **`97.6%`** (`3,902/4,000`) `1v FULL` (vs `97.2%`), and **`100.0%` (`4,000/4,000`)** at `8x3` (vs `99.98%`, `3,999/4,000`).

![Zero-Search Equal-80-QTM Benchmark Table](src/assets/benchmark_magi_1000.png)

![Zero-Search Equal-80-QTM Bar Comparison](src/assets/benchmark_bargraphs_1000.png)

![Reproducible Equal-80-QTM & 100K Verification](src/assets/reproducible_benchmark.png)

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
- Static-FP16/BF16 folded-embedding + 4-step CUDA-Graph inference engine (`FastMagiEngine`, ~142 ms/cube at `8x3` on RTX 2050).

**Presets:** `fast` (5.9M) · `medium` (24M) · `full` (66M) · `xl` (94.5M).

## Python Package (`maginet`)

Install directly via `pip` (each preset lazily downloads **only** its own SHA-256-verified `.safetensors` or `.onnx` artifact on first use — zero `pickle` loading):

```bash
pip install maginet
# Or directly from GitHub:
# pip install git+https://github.com/Pratik-3706/Magi.git
```

```python
import maginet
from maginet import magi, magi_open, magi_flash, magi_full

# Default flagship (Magi v3.6 · 66.1M · 8x3 -> 100.0% solve rate)
res = magi.solve("R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2")
print(res.solved, res.verified, res.qtm, res.solution)

# Pure neural 1-view (Magi v3.6 · 1v OPEN with Casper, zero hard masks)
res = magi_open.solve("R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2")

# Compact 62.2 MB INT8 ONNX build (fast CPU inference, no GPU required)
res = magi_flash.solve("R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2")

# Max 48-way O_h symmetry (44.0 avg QTM)
res = magi_full.solve("R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2")

# Arbitrary A -> B cube repainting (Scramble -> Checkerboard)
res = magi.solve("R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2", target="U2 D2 R2 L2 F2 B2")
```

```bash
# CLI usage
maginet "R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2"
maginet --preset flash "R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2"
```

## Usage (Repo & Training)

```bash
# Install dependencies
pip install -r requirements.txt
pip install huggingface_hub

# Download flagship Magi v3.6 weights (66.1M safetensors: 98.9% 1v OPEN / 100.0% 8x3)
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Pratik-3706/Magi', 'checkpoints/colab_ckpts/v3.6/magi_v36_best.safetensors', local_dir='.'))"

# Solve in pure neural 1-view OPEN mode (HistoryAdapter only, zero hard masks/taboo)
python -m scripts.solve --checkpoint checkpoints/colab_ckpts/v3.6/magi_v36_best.safetensors --scramble "R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2" --open

# Solve in 8x3 zero-search mode (100.0% on 1,000 stratified & 4,000 uniform cubes)
python -m scripts.solve --checkpoint checkpoints/colab_ckpts/v3.6/magi_v36_best.safetensors --scramble "R U R' F2 D L2 B U2 R2 F' D2 L U B2 R' D F2 U' L2" --syms 8 --restarts 3

# Launch the live 3D web dashboard (http://127.0.0.1:8080)
python -m scripts.solve --checkpoint checkpoints/colab_ckpts/v3.6/magi_v36_best.safetensors --ui --port 8080

# Reproduce the exact equal-80-QTM benchmark (1,000 stratified + 4,000 uniform, CPU replay verified)
python -m scripts.benchmark --models magi_v36 --suite both --out benchmarks/repro_v36.json

# Reproduce head-to-head vs AlphaCube (requires `pip install alphacube`)
python -m scripts.benchmark --models magi_v36,ac_large --suite both --out benchmarks/repro_all.json

# Run tests
python -m pytest

# Train from scratch + open live 3D dashboard
python -m scripts.train --preset full --steps 80000 --open --keep-alive

# Run v2.5 post-training from a base checkpoint
python -m scripts.post_train --init checkpoints/magi_full_step80000.safetensors

# Run v3.6 One-View RL + 8x3->1x1 distillation + HistoryAdapter on Colab GPU
# Open colab_train_rl_dist.ipynb in Google Colab
```

*Note: AI was used to build the 3D web dashboard UI, brainstorming, and coding assistance only.*
