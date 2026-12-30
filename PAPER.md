# Magi: Eliminating External Guard Dependency in Zero-Search Neural Rubik's Cube Solvers via Melchior, Balthasar, and Casper

**Author:** Pratik (`Pratik-3706`)  
**Repository:** [github.com/Pratik-3706/Magi](https://github.com/Pratik-3706/Magi)  
**Model Weights:** [huggingface.co/Pratik-3706/Magi](https://huggingface.co/Pratik-3706/Magi)  
**Live Browser Demo:** [pratik-3706.github.io/Magi](https://pratik-3706.github.io/Magi/)

---

## Abstract

Zero-search neural Rubik's Cube solvers replace tree search (A\*, MCTS, beam search) with greedy action selection from a neural network. We show empirically that existing zero-search neural solvers exhibit a severe, largely unreported dependence on **external hard-coded inference guards** (move-cancellation masks and visited-state taboo tables): under a strict, equal 80 quarter-turn metric (QTM) budget across 100,000 uniformly random legal 3×3 cubes, removing external guards collapses AlphaCube-large (118.9M parameters) from **97.143%** to **45.678%** (`-51.465` pp; 52,921 2-turn loop failures) and collapses our distilled 66.0M backbone (Magi v3.5) from **97.602%** to **15.298%** (`-82.304` pp; 84,306 2-turn loop failures).

We introduce **Magi v3.6** (66.1M total parameters), a standalone looped SwiGLU architecture decomposed into three coupled neural subsystems — **Melchior** ($\mathcal{M}$, a parity-masked 27-bin distributional Q/value metric and exact transition world model), **Balthasar** ($\mathcal{B}$, an $O_h$-equivariant policy refined through counterfactual one-view reinforcement learning and $8\times 3 \to 1\times 1$ self-distillation without external solver labels), and **Casper** ($\mathcal{C}$, a 125,380-parameter 4-move history adapter representing **0.19%** of backbone parameters). Attaching Casper eliminates 100% of 2-turn loop failures (`84,306 → 0` over 100,000 uniform cubes) and raises unmasked single-view (`1v OPEN`) solve rate from **15.298% → 97.242%** (`+81.944` pp), matching hand-coded cancellation rules identically and leaving only a `0.360` pp gap to full visited-state taboo (**97.602%**). Under an equal 80-QTM budget, Magi v3.6 outperforms the 1.80× larger AlphaCube-large on solve rate across every zero-search mode — `1v OPEN` (**97.2% vs 45.9%** on 4,000 uniform cubes; **98.9% vs 68.2%** on 1,000 stratified cubes), `1v FULL` (**97.6% vs 97.2%** on 4,000 uniform; **99.0% vs 98.6%** on 1,000 stratified), and `8×3` (**100.0% [4,000/4,000] vs 99.98% [3,999/4,000]**) — while executing 1.5×–2.5× faster per cube on a laptop RTX 2050 via folded-embedding CUDA Graphs (**142–161 ms/cube**) and deploying cleanly to web browsers as a 62.2 MB INT8 ONNX model (**50/50** verified on unseen `d=20` cubes).

---

## 1. Introduction & Proven Contributions

Most neural Rubik's Cube solvers (e.g., DeepCubeA, AlphaCube) pair a policy or heuristic network with explicit search (weighted A\*, beam search) at inference time. When evaluated strictly at **zero tree search** (beam width 1, single-state forward evaluation, no lookahead), a critical question arises: *how much of a solver's solve rate comes from the neural network itself versus hand-coded inference wrappers?*

This work makes four concrete, reproducible contributions, each backed by public code, deterministic seeds, and independent 54-sticker CPU replay verification:

1. **Quantifying Hidden Guard Dependency:** Across 1,000 stratified cubes (`seed=2026`), 4,000 uniform random legal cubes (`seed=20260002`), and 100,000 uniform random legal cubes (`seed=1812073477406256`), we measure every model under three exact guard levels — `OPEN` (no hard cancellation mask, no visited-state taboo), `AXIS` (Abelian / non-redundant face cancellation rules only), and `FULL` (cancellation rules + visited-state taboo). Every unguarded baseline drops by `49–82` percentage points due to short self-cancelling cycles.
2. **The Melchior–Balthasar–Casper Architecture (`MagiNet` + `HistoryAdapter`):** We separate greedy cube solving into three explicit neural signals — metric distance (**Melchior**), equivariant move preference (**Balthasar**), and learned short-horizon anti-loop inhibition (**Casper**, 125,380 parameters) — operating over a weight-tied 6-block × 2-loop SwiGLU backbone with exact algebraic embedding folding (`0.0` mathematical error), exact QTM parity masking, and exact Cayley-graph repainting ($A \to B$).
3. **Zero-External-Solver Self-Improvement:** Starting from random canonical QTM walks alone (`v2` → `v2.5`), we improve single-view solve rate on uniform random legal cubes from **88.1% → 97.6%** (`+9.5` pp) using only self-generated counterfactual one-view RL (`v3.0`), $8\times 3 \to 1\times 1$ multi-view self-distillation (`v3.5`), and Casper history-adapter training (`v3.6`) — with zero Kociemba, CFOP, or external solver trajectories.
4. **Fair Cross-Metric Evaluation Protocol (Equal QTM Budget):** We document and correct a common evaluation pitfall when comparing QTM-12 solvers against HTM-18 solvers: capping both at "80 moves" grants HTM-18 models up to 160 QTM (~105–120 QTM effective budget), silently inflating AlphaCube-large's uniform 1-view solve rate by `+1.0` to `+2.0` pp. Enforcing strict 80-QTM accounting (`quarter-turn = 1`, `half-turn = 2`) makes cross-metric comparisons exact.

---

## 2. State Representation & Exact Symmetries

### 2.1 Permutation Representation and Cayley Repainting

A 3×3 Rubik's Cube state is represented as a 54-sticker permutation $s \in S_{54}$ (`uint8[54]`) with fixed face centers, where facelet colors are recovered by $\text{color}(s)_i = \lfloor s_i / 9 \rfloor$. Applying quarter-turn move $a \in \{0,\dots,11\}$ (`U, U', R, R', F, F', D, D', L, L', B, B'`) is a single gather $s' = s[\text{MOVES}[a]]$.

Given any current state $A$ and arbitrary target state $B$, the exact relative permutation
$$r(A, B) = B^{-1} \circ A$$
maps solving $A \to B$ identically onto solving $r(A, B) \to I$ (verified in `tests/test_magi.py::test_repaint_unifies_all_goal_modes`). Thus one trained network handles `Scramble → Solved`, `Solved → Pattern`, and arbitrary `A → B` cube repainting without retraining.

### 2.2 Algebraic Embedding Folding & Exact QTM Parity

The encoder consumes 20 cubie-state tokens $u(s) \in \{0,\dots,23\}^{20}$ (8 corners × 3 orientations, 12 edges × 2 orientations), 48 non-center facelet color tokens $c(s) \in \{0,\dots,5\}^{48}$, and the exact QTM corner permutation parity $p(s) \in \{0, 1\}$ (since every quarter turn is an odd permutation of corners, $d_{\text{QTM}}(s) \equiv p(s) \pmod 2$ is an exact group invariant).

Because each of the $20 \times 24 = 480$ cubie-slot states uniquely determines its 2 (edge) or 3 (corner) facelet color tokens (`CUBIE_TO_COLOR_TOKENS`), the color embedding table $W_{\text{color}}$ folds algebraically into the cubie embedding table $W_{\text{cubie}}$ at inference time:
$$W_{\text{folded}}[k] = W_{\text{cubie}}[k] + \sum_{j \in \text{colors}(k)} W_{\text{color}}[j]$$
with zero mathematical approximation error (verified `atol = 1e-4` against the unfolded PyTorch encoder in `tests/test_magi.py::test_fast_engine_bit_exact`).

---

## 3. Architecture: Melchior, Balthasar, and Casper

The shared trunk (`MagiNet`, preset `full`) embeds the folded representation into $D = 1280$ dimensions, applies RMSNorm, and loops **6 Pre-RMSNorm SwiGLU blocks** (`ffn_dim = 2560`, LayerScale $\gamma$) for **$K = 2$ recurrent iterations** (12 effective layers) with per-loop learned embeddings and input-anchor skip scaling:
$$h^{(t+1)} = \text{Blocks}\!\Big(h^{(t)} + e_{\text{loop}}^{(t)} + \alpha_{\text{anchor}}^{(t)} x_0\Big), \quad t \in \{0, 1\}$$
followed by a final RMSNorm producing latent state $h \in \mathbb{R}^{1280}$ (**66,002,765** total backbone parameters).

Three specialized neural subsystems operate on top of this representation:

### 3.1 Melchior ($\mathcal{M}$) — Distributional Metric & Physics Core

**Melchior** predicts both state distance and post-move distance across 27 QTM distance bins $b \in \{0, 1, \dots, 26\}$ trained with HL-Gauss distributional targets, enforcing exact QTM parity masking at inference:
- **State Value:** $\mathcal{M}_V(s_t) = \sum_{b=0}^{26} b \cdot \text{softmax}\!\big(v_\theta(h) \odot \mathbb{I}[b \equiv p(s_t) \pmod 2]\big)_b$
- **All-Action Q-Metric:** Every QTM turn flips parity ($p(s_{t+1}) = 1 - p(s_t)$), so for all 12 actions in a single forward pass:
$$\mathcal{M}(s_t, a) = \sum_{b=0}^{26} b \cdot \text{softmax}\!\big(q_\theta(h)_a \odot \mathbb{I}[b \equiv 1 - p(s_t) \pmod 2]\big)_b$$
- **Cube-Physics World Model:** A decoupled transition head `wm_head` takes $(h, a)$ and predicts both the next latent state $\hat{h}_{t+1}$ and all 20 next cubie states $\hat{u}_{t+1} \in \mathbb{R}^{20 \times 24}$, reaching **100.0%** single-step cubie transition accuracy during training and remaining anchored during RL.

### 3.2 Balthasar ($\mathcal{B}$) — $O_h$-Equivariant Policy Core

**Balthasar** outputs the 12-action quarter-turn log-policy:
$$\mathcal{B}(s_t, a) = \log \text{softmax}\!\big(\pi_\theta(h)\big)_a$$
Under octahedral group conjugation $g \in O_h$ ($|O_h| = 48$, with 24 proper rotations $\det = +1$ and 24 reflections $\det = -1$), any state $s_t$ can be viewed from $M$ balanced symmetries (`BALANCED_SYM8`: 4 proper rotations + 4 reflections including identity) and remapped back into the original move frame via the exact group action $\sigma_g(a)$. In multi-view inference (`8×3`), Melchior is averaged linearly across views while Balthasar uses a 50/50 Product-of-Experts + Mixture-of-Experts log-pool:
$$\bar{\mathcal{B}}_M(s_t, a) = \frac{1}{2}\,\frac{1}{M}\sum_{g} \mathcal{B}(g \cdot s_t, \sigma_g(a)) + \frac{1}{2}\,\Big(\log\sum_{g} \exp\mathcal{B}(g \cdot s_t, \sigma_g(a)) - \log M\Big)$$

### 3.3 Casper ($\mathcal{C}$) — Learned Anti-Loop History Adapter

A stateless Markov policy $s_t \mapsto a_t$ cannot distinguish a freshly reached state from one just entered via $a_{t-1}^{-1}$ if $S(s_t, a)$ has near-ties across adjacent states. **Casper** (`HistoryAdapter`, **125,380 parameters** = **0.19%** of the backbone) takes only the solver's own last 4 generated move IDs $h_t = (a_{t-4}, a_{t-3}, a_{t-2}, a_{t-1}) \in \{0,\dots,12\}^4$ (initialized to padding token `12`; zero scramble history is ever provided):
$$\mathcal{C}_\phi(h_t) = \text{MLP}_{96 \to 256 \to 256 \to 128 \to 12}\!\big(\text{flatten}(\text{Emb}_{13 \times 24}(h_t))\big) \in \mathbb{R}^{12}$$

### 3.4 Unified Unmasked Scoring Rule (`1v OPEN`)

Magi v3.6 combines all three subsystems inside a single greedy decision equation with **zero hard action masks, zero visited-state tables, and zero tree search**:
$$S(s_t, a; h_t) = \alpha\,\mathcal{B}(s_t, a) - \mathcal{M}(s_t, a) - \lambda\,\sigma\!\big(\mathcal{C}(h_t)_a\big), \qquad a_t = \arg\max_{a \in \{0,\dots,11\}} S(s_t, a; h_t)$$
where $\alpha = 0.65$, $\lambda = 20.0$, and $\sigma(\cdot)$ is the logistic sigmoid.

![Figure 1: Melchior-Balthasar-Casper Architecture](paper_figures/fig1_architecture.png)
*Figure 1: Complete Magi v3.6 inference architecture (66,128,145 parameters). Cayley repainting ($r = B^{-1}\circ A$) and exact algebraic color-into-cubie embedding folding feed a weight-tied 6×2 looped SwiGLU trunk shared by Melchior ($\mathcal{M}$) and Balthasar ($\mathcal{B}$). Casper ($\mathcal{C}$, 125,380 parameters = 0.19%) consumes only the solver's own previous four moves $h_t$ and adds a learned anti-loop penalty directly inside the unmasked scoring equation.*

---

## 4. Multi-Stage Training Pipeline (Zero External Solvers)

All training data is generated exclusively from the cube group simulator itself (no Kociemba, CFOP, or external solver supervision):

1. **Curriculum Pre-Training (`v2`, 80K steps) & Highway/Trap Post-Training (`v2.5`, +12K steps):** Trained on canonical QTM random walks (`d = 1..26`) with 48-way $O_h$ symmetry augmentation, HL-Gauss distributional V/Q targets (excluding collapsed `d = 26` Q targets), world-model cubie prediction, and counterfactual highway/trap-margin mining (`src/training/post_train.py`).
2. **Stage 1 — Counterfactual One-View RL (`v2.5 → v3.0`, `colab_train_rl_dist.ipynb`):** Freezes the current best EMA policy as teacher, runs 1-view rollouts on `d = 16..30` scrambles plus failed retries, branches top-4 legal alternatives (or all 12 on timeout) at opening and lowest-margin states, assigns reward $1 - 0.003 \cdot L$ to verified solves (vs $-1$ on timeout), shortens winning paths via exact Cayley bridge contraction (`shorten_trajectory_with_bridges`), and optimizes policy NLL, 4-view $O_h$ equivariance KL, and advantage-weighted pairwise margin while anchoring Melchior (`V`, `Q`, `wm_head`) on fresh walks.
3. **Stage 2 — $8\times 3 \to 1\times 1$ Self-Distillation (`v3.0 → v3.5`, to step 55,750):** Freezes the Stage 1 EMA model as an 8-view PoE+MoE teacher, samples uniformly random legal 3×3 cubes (disjoint from validation), mines student failures and slow solves, verifies teacher trajectories on CPU, and distills the 8-view decision distribution into a 1-view student (`wm_head` frozen) via KL divergence on temperature-scaled scores ($T = 0.75$), verified-action NLL, policy KL, and Smooth-L1 distillation of Melchior's $Q$ and $V$.
4. **Stage 3 — Casper Training (`v3.5 → v3.6`, +2,000 adapter steps):** Freezes the entire 66.0M `v3.5` backbone and trains Casper ($\mathcal{C}_\phi$) on all unique legal Abelian move histories of length $0..4$ (training supervision only) with:
$$\mathcal{L}_{\text{Casper}} = \text{BCE}_{\text{pos\_weight}=3.0}(\mathcal{C}, y) + 0.15\,\mathbb{E}[\max(0, 8 - (2y - 1)\mathcal{C})] + 0.25\,\mathbb{E}[\sigma(\mathcal{C})(1 - y)]$$
where $y_a = 1$ marks redundant/cancelling moves and the preservation term drives $\sigma(\mathcal{C}_a) \to 0$ for all non-cancelling moves so Melchior + Balthasar scores remain undisturbed.

![Figure 2: Zero-External-Solver Self-Improvement Pipeline](paper_figures/fig2_training_pipeline.png)
*Figure 2: Multi-stage self-improvement pipeline (`v2/v2.5 → v3.0 → v3.5 → v3.6`) with zero external solver labels (left) and single-view uniform-cube solve progression (right). Counterfactual one-view RL and $8\times 3 \to 1\times 1$ self-distillation lift guarded `1v FULL` solve rate from 88.1% to 97.60%, while freezing the backbone and attaching Casper (+0.19% parameters) closes the 82.3 pp open-mode collapse (`15.30% → 97.24%`).*

---

## 5. Experimental Verification

### 5.1 Fair Evaluation Protocol

Every benchmark below enforces:
- **Zero tree search:** beam width 1, single-state forward pass per step, zero simulator lookahead.
- **Strict equal 80-QTM budget:** quarter turns (`U, R, F, D, L, B` and inverses) cost **1 QTM**; half turns (`U2, R2, ...` in HTM-18 AlphaCube) cost **2 QTM**. Moves exceeding `80 - spent_qtm` are masked as unaffordable, and every solved trajectory is asserted `cost <= 80` on independent 54-sticker CPU replay.
- **Native precision:** Magi runs in `bfloat16` (with FP32 Casper adapter); AlphaCube (`ACFloat32`, bypassing `alphacube`'s internal FP16 global) and FrugalCube run in pure `float32`.
- **Reproducibility:** Suites 1 and 2 can be reproduced directly via `python -m scripts.benchmark --models magi_v36,magi_v25,ac_base,ac_large --suite both`.

### 5.2 Table 1: Stratified 1,000-Cube Benchmark (`seed=2026`, Equal 80 QTM, RTX 2050)

125 unseen cubes per depth bucket (`d = 4, 8, 10, 12, 16, 20, 26` canonical QTM walks + `WCA-25` random HTM scrambles = 1,000 cubes). Latency is single-cube wall time on 20 `d = 20` cubes on an NVIDIA RTX 2050 (4 GB VRAM); Magi uses `FastMagiEngine` / `FastV36OpenEngine` CUDA Graphs.

| Model (Params, Action Space) | Mode | `d=16` | `d=20` | `d=26` | `WCA-25` | **Overall (1,000)** | **Deep Avg QTM** | **ms / cube** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FrugalCube (3.9M, QTM-12) | `1v OPEN` | 7.2% | 3.2% | 3.2% | 4.8% | 46.2% (462) | 30.0\* | 231 |
| FrugalCube (3.9M, QTM-12) | `1v FULL` | 55.2% | 52.8% | 54.4% | 48.8% | 73.6% (736) | 50.2 | 182 |
| FrugalCube (3.9M, QTM-12) | `8×3` | 92.0% | 90.4% | 90.4% | 89.6% | 94.8% (948) | 48.2 | 472 |
| Magi v2.5 (66.0M, QTM-12) | `1v OPEN` | 21.6% | 14.4% | 16.0% | 16.8% | 53.7% (537) | 32.2\* | 967† |
| Magi v2.5 (66.0M, QTM-12) | `1v FULL` | 88.0% | 91.2% | 87.2% | 89.6% | 94.4% (944) | 46.9 | 165 |
| Magi v2.5 (66.0M, QTM-12) | `8×3` | 100% | 100% | 100% | 100% | **100.0%** (1000) | 45.2 | 158 |
| AlphaCube-base (30.1M, HTM-18) | `1v OPEN` | 29.6% | 32.0% | 25.6% | 26.4% | 58.4% (584) | 38.5\* | 142 |
| AlphaCube-base (30.1M, HTM-18) | `1v FULL` | 94.4% | 93.6% | 90.4% | 92.0% | 95.8% (958) | 49.5 | **95** |
| AlphaCube-base (30.1M, HTM-18) | `8×3` | 99.2% | 100% | 100% | 100% | 99.8% (998) | 45.2 | 114 |
| AlphaCube-large (118.9M, HTM-18) | `1v OPEN` | 42.4% | 45.6% | 43.2% | 38.4% | 68.2% (682) | 36.8\* | 378 |
| AlphaCube-large (118.9M, HTM-18) | `1v FULL` | 98.4% | 97.6% | 96.0% | 96.8% | 98.6% (986) | 44.1 | 238 |
| AlphaCube-large (118.9M, HTM-18) | `8×3` | 100% | 100% | 100% | 100% | **100.0%** (1000) | **40.5** | 241 |
| **Magi v3.6 (66.1M, QTM-12)** | **`1v OPEN`** | **100%** | **98.4%** | **97.6%** | **95.2%** | **98.9%** (989) | 46.8 | 149 |
| **Magi v3.6 (66.1M, QTM-12)** | **`1v FULL`** | **100%** | **98.4%** | **98.4%** | **95.2%** | **99.0%** (990) | 46.9 | 161 |
| **Magi v3.6 (66.1M, QTM-12)** | **`8×3`** | **100%** | **100%** | **100%** | **100%** | **100.0%** (1000) | 44.2 | 142 |
| **Magi v3.6 (66.1M, QTM-12)** | **`48×3`** | **100%** | **100%** | **100%** | **100%** | **100.0%** (1000) | 44.0 | 168 |

*\*Avg QTM on failed `<70%` OPEN runs reflects survivor bias (only the easiest cubes solved). †Eager ungraphed PyTorch baseline.*

### 5.3 Table 2: Uniform Random Legal 4,000-Cube Benchmark (`seed=20260002`, Equal 80 QTM, RTX 2050)

Uniformly sampled legal 3×3 cube permutations (exact WCA random-state distribution; no shallow depths):

| Model (Params) | `1v OPEN` Solve Rate (Loop Misses) | `1v FULL` Solve Rate | `8×3` Solve Rate | Avg QTM (`1v FULL` / `8×3`) |
|---|---:|---:|---:|---:|
| FrugalCube (3.9M) | 4.9% (3,806) | 54.2% (2,166/4,000) | 91.1% (3,644/4,000) | 51.75 / 50.16 |
| Magi v2.5 (66.0M) | 13.1% (3,476) | 88.1% (3,523/4,000) | 99.98% (3,999/4,000) | 48.61 / 47.01 |
| AlphaCube-base (30.1M) | 28.4% (2,866) | 90.6% (3,623/4,000) | 99.8% (3,990/4,000) | 50.12 / 47.21 |
| AlphaCube-large (118.9M) | 45.9% (2,164) | 97.2% (3,887/4,000) | 99.98% (3,999/4,000) | **45.52** / **43.65** |
| **Magi v3.6 (66.1M, Ours)** | **97.2%** (**23**) | **97.6%** (**3,902/4,000**) | **100.0%** (**4,000/4,000**) | 48.10 / 45.90 |

Notably, **Magi v3.6 `1v OPEN`** (zero hard guards, `3,887/4,000`) matches **AlphaCube-large `1v FULL`** (with all hard guards enabled, `3,887/4,000`) identically.

![Figure 4: Depth Scaling and Speed-Accuracy Pareto](paper_figures/fig4_depth_and_pareto.png)
*Figure 3: (A) Depth-by-depth solve rate on Stratified-1,000 (`seed=2026`, equal 80 QTM): AlphaCube-large `1v OPEN` degrades sharply beyond `d=10` (down to 38.4% on `WCA-25`), whereas Magi v3.6 `1v OPEN` tracks `1v FULL` tightly across every depth (`95.2%` on `WCA-25`, `+56.8` pp over AC-large `1v OPEN`). (B) Uniform-4,000 solve rate versus single-cube RTX 2050 latency (bubble area proportional to parameter count): Magi v3.6 reaches `100.0%` (`4,000/4,000`) at `142 ms/cube` via folded-embedding CUDA Graphs.*

### 5.4 Table 3: 100,000-Cube Loop-Prevention Dependency Study (`seed=1812073477406256`, A100-SXM4-40GB, Equal 80 QTM)

Single-view, single-attempt (`1v`) evaluation on 100,000 disjoint uniformly random legal cubes with exact loop-period diagnostics:

| Model | Mode | Solved / 100,000 | Solve Rate | Loop Misses | 2-Turn Misses | Longer Loops | Non-Loop Timeouts | Mean QTM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Magi v3.5 Best (step 55,750) | `OPEN` | 15,298 | 15.298% | 84,702 | 84,306 | 396 | 0 | 35.53 |
| Magi v3.5 Best (step 55,750) | `AXIS` | 97,242 | 97.242% | 625 | 0 | 625 | 2,133 | 48.02 |
| Magi v3.5 Best (step 55,750) | `FULL` | 97,602 | 97.602% | 265 | 0 | 265 | 2,133 | 48.10 |
| **Magi v3.6 Best (+Casper)** | **`OPEN`** | **97,242** | **97.242%** | **625** | **0** | 625 | 2,133 | 48.02 |
| **Magi v3.6 Best (+Casper)** | **`AXIS`** | **97,242** | **97.242%** | **625** | **0** | 625 | 2,133 | 48.02 |
| **Magi v3.6 Best (+Casper)** | **`FULL`** | **97,602** | **97.602%** | **265** | **0** | 265 | 2,133 | 48.10 |
| AlphaCube-large (118.9M) | `OPEN` | 45,678 | 45.678% | 54,322 | 52,921 | 1,401 | 0 | 38.94 |
| AlphaCube-large (118.9M) | `AXIS` | 96,930 | 96.930% | 1,008 | 0 | 1,008 | 2,062 | 45.35 |
| AlphaCube-large (118.9M) | `FULL` | 97,143 | 97.143% | 795 | 0 | 795 | 2,062 | 45.40 |

**Key paired statistical observations (100,000 cubes):**
- **Casper eliminates 100% of 2-turn loop failures** (`84,306 → 0`), reducing total guard dependency (`FULL − OPEN`) from **+82.304 pp** (v3.5) to **+0.360 pp** (v3.6), compared to **+51.465 pp** for AlphaCube-large.
- **Magi v3.6 `FULL` vs AlphaCube-large `FULL`:** Magi v3.6 solves **2,779** cubes that AlphaCube-large fails, while AlphaCube-large solves **2,320** cubes that Magi v3.6 fails (net **+459 solves**, `+0.459` pp, paired exact $p = 1.38 \times 10^{-10}$).
- **Magi v3.6 `OPEN` vs AlphaCube-large `AXIS`:** Even with zero hard guards, Magi v3.6 (`97.242%`) significantly outperforms guarded AlphaCube-large `AXIS` (`96.930%`, paired $p = 3.44 \times 10^{-5}$).

![Figure 3: 100,000-Cube Guard Dependency and Failure Decomposition](paper_figures/fig3_guard_dependency.png)
*Figure 4: 100,000-cube single-view loop-prevention dependency study (`seed=1812073477406256`, A100-SXM4-40GB, equal 80 QTM). (A) Solve rate across `OPEN`, `AXIS`, and `FULL` guard levels: Casper reduces Magi's external guard gap (`FULL − OPEN`) from `+82.30` pp to `+0.36` pp (vs `+51.47` pp for AlphaCube-large). (B) Exact failure decomposition in unmasked `OPEN` mode: 2-turn self-cancelling loops account for 99.5% of v3.5 failures (`84,306`) and 97.4% of AC-large failures (`52,921`), and drop to exactly `0` with Casper.*

### 5.5 Quantized Browser Deployment (INT8 ONNX)

Exporting the folded Melchior + Balthasar + Casper `1v OPEN` graph (`opset 17`) with shape-inferred dynamic `QUInt8` quantization (`onnx/magi_v36_open_int8.onnx`) compresses the checkpoint from **264.5 MB** (`safetensors` FP32) / **240.7 MB** (`onnx` FP32 without `wm_head`) down to **62.2 MB** — solving **50/50 (100.0%)** unseen `d = 20` cubes at **46.2–48.1 avg QTM** in **462 ms/cube on CPU** (ONNX Runtime) and running directly inside web browsers via ONNX Runtime Web with zero server backend.

---

## 6. Methodological Note: Why Equal-QTM Accounting Matters

During development, our initial local harness capped Magi (QTM-12) at 80 QTM moves while capping AlphaCube (HTM-18) at 80 HTM moves. Because HTM half-turns (`U2, R2, ...`) equal 2 QTM, an 80-HTM budget silently allows up to 160 QTM (~105–120 QTM effective budget). Under that biased protocol on 1,000 uniform cubes (`seed=20260001`), AlphaCube-large `1v` appeared to score **99.2%**, whereas enforcing the exact equal 80-QTM budget drops AlphaCube-large `1v` to **97.143%** (100K) / **97.18%** (4K) — reversing the ranking against Magi v3.6 (**97.602%** / **97.55%**). Similarly, running Magi in `float16` rather than its native `bfloat16`, or permitting `alphacube`'s default internal `float16` cast, introduced measurable precision drift. We recommend that all cross-metric Rubik's Cube benchmarks enforce identical QTM budgets and native model dtypes with independent CPU replay verification.

---

## 7. Limitations & Future Work

To keep all claims strictly grounded, we highlight four real limitations of Magi v3.6:

1. **Solution Length vs. HTM-18 Solvers:** AlphaCube-large produces shorter solutions by ~2.5–3.7 QTM (`40.5` vs `44.2` QTM at `8×3`; `45.40` vs `48.10` QTM on 100K uniform `1v FULL`). Its larger capacity (118.9M vs 66.1M) and native HTM-18 action space make half-turns single atomic decisions rather than two consecutive quarter turns.
2. **Longer-Horizon Cycles Still Remain:** Casper's 4-move history window removes 100% of 2-turn cycles (`84,306 → 0`), but cannot observe longer loops (period $\ge 6$), leaving **625** loop misses out of 100,000 uniform cubes (`0.625%`) in `OPEN` mode (reduced to `265` under `FULL` visited-state taboo). Extending Casper with a recurrent state or longer history window trained directly on on-policy mined long cycles is a natural next step.
3. **Domain Supervision of Casper:** Casper is supervised on the finite set of legal length-0..4 Abelian move histories during training (though zero hard rules exist at inference). Discovering equivalent loop avoidance purely from sparse RL reward without enumerating Abelian histories remains open.
4. **Optimality Gap Without Search:** At zero tree search, mean solutions (~44–48 QTM) remain well above God's number (26 QTM / 20 HTM).

---

## 8. Reproducibility

```bash
# 1. Install dependencies & run full mathematical/solver test suite (15 tests)
pip install -r requirements.txt
pip install huggingface_hub
python -m pytest -q tests/test_magi.py

# 2. Reproduce equal-80-QTM Stratified-1,000 + Uniform-4,000 benchmark (auto-downloads v3.6)
python -m scripts.benchmark --models magi_v36 --suite both --out repro_v36.json

# 3. Reproduce head-to-head vs AlphaCube-base / AlphaCube-large (requires `pip install alphacube`)
python -m scripts.benchmark --models magi_v36,ac_base,ac_large --suite both --out repro_all.json
```
