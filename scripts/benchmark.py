"""Reproducible Zero-Search 3x3 Rubik's Cube Benchmark (Equal 80-QTM Budget).

Reproduces the published Magi v3.6 benchmarks bit-exact with independent 54-sticker
CPU replay verification and SHA-256 test-set fingerprints:

  - Stratified-1,000 : seed=2026, 125 cubes/depth across d=4,8,10,12,16,20,26 + WCA-25
  - Uniform-4,000    : seed=20260002, 4,000 uniformly random legal 3x3 cube states

Every model is capped at the EXACT same 80-QTM budget (quarter-turn = 1 QTM,
half-turn = 2 QTM). Zero tree search (no A*, MCTS, beam > 1, or lookup tables).

Usage:
  python -m scripts.benchmark --models magi_v36 --suite both
  python -m scripts.benchmark --models magi_v36,ac_base,ac_large --suite both --out bench_results.json
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.cube.env import GPUCubeEnv
from src.cube.moves import MOVES, MOVE_NAMES
from src.models.checkpoint import load_checkpoint_data
from src.models.magi_net import HistoryAdapter, MagiConfig, MagiNet
from src.training.solver import (
    FastMagiEngine,
    FastV36OpenEngine,
    _abelian_update_single,
    _abelian_valid_mask_single,
)

MAX_QTM = 80
SOLVED_NP = np.arange(54, dtype=np.uint8)
NAME_TO_QTM = {n: i for i, n in enumerate(MOVE_NAMES)}
HTM_FACES = ["U", "D", "L", "R", "F", "B"]
HTM_MOVES = [f + s for f in HTM_FACES for s in ("", "'", "2")]

HF_REPO = "Pratik-3706/Magi"
DEFAULT_V36_HF = "checkpoints/colab_ckpts/v3.6/magi_v36_best.safetensors"
DEFAULT_V25_HF = "magi_v25_step12000.safetensors"


def expand_htm_to_qtm(tokens: list[str]) -> list[int]:
    out = []
    for tok in tokens:
        if tok.endswith("2"):
            m = NAME_TO_QTM[tok[:-1]]
            out.extend([m, m])
        else:
            out.append(NAME_TO_QTM[tok])
    return out


def generate_stratified_suite(
    env: GPUCubeEnv,
    depths: list[int] = (4, 8, 10, 12, 16, 20, 26),
    cubes_per_depth: int = 125,
    seed: int = 2026,
) -> tuple[torch.Tensor, list[tuple[str, int, int]]]:
    """Deterministic stratified suite: canonical QTM walks d=4..26 + WCA-25 HTM scrambles."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    starts = []
    offsets = []

    for d in depths:
        walks, _ = env.generate_canonical_walks(cubes_per_depth, d)
        s0 = len(starts)
        for i in range(cubes_per_depth):
            starts.append(walks[i, d].cpu().clone())
        offsets.append((f"d={d}", s0, len(starts)))

    s0 = len(starts)
    for _ in range(cubes_per_depth):
        seq = []
        pf, p2f = -1, -1
        while len(seq) < 25:
            idx = int(rng.integers(0, 18))
            f = idx // 3
            if f == pf or (p2f == f and (pf // 2 == f // 2)):
                continue
            seq.append(HTM_MOVES[idx])
            p2f, pf = pf, f
        perm = SOLVED_NP.copy()
        for m in expand_htm_to_qtm(seq):
            perm = perm[MOVES[m]]
        starts.append(torch.from_numpy(perm))
    offsets.append(("WCA-25", s0, len(starts)))
    return torch.stack(starts, dim=0), offsets


def sample_uniform_cubes(n: int = 4000, seed: int = 20260002) -> torch.Tensor:
    """Deterministic uniformly random legal 3x3 cube permutations (exact WCA random-state)."""
    rng = np.random.default_rng(seed)
    corners = np.array([
        [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
        [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
    ])
    edges = np.array([
        [5, 10], [7, 19], [3, 37], [1, 46],
        [32, 16], [28, 25], [30, 43], [34, 52],
        [23, 12], [21, 41], [50, 39], [48, 14],
    ])

    def parity(p: np.ndarray) -> np.ndarray:
        i, j = np.triu_indices(p.shape[1], 1)
        return (p[:, i] > p[:, j]).sum(1) % 2

    cp = rng.permuted(np.tile(np.arange(8), (n, 1)), axis=1)
    ep = rng.permuted(np.tile(np.arange(12), (n, 1)), axis=1)
    bad = parity(cp) != parity(ep)
    ep[bad, :2] = ep[bad, :2][:, ::-1]
    states = np.tile(SOLVED_NP, (n, 1))
    for indices, p, base in [(corners, cp, 3), (edges, ep, 2)]:
        ori = rng.integers(base, size=p.shape)
        ori[:, -1] = -ori[:, :-1].sum(1) % base
        states[:, indices] = indices[p[:, :, None], (np.arange(base) + ori[:, :, None]) % base]
    return torch.from_numpy(states)


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()


def build_abelian_tables(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    legal = torch.empty(49, 12, dtype=torch.bool)
    nxt = torch.empty(49, 12, dtype=torch.long)
    for i in range(49):
        axis, q0, q1 = (i // 16, (i // 4) % 4, i % 4) if i != 48 else (-1, 0, 0)
        legal[i] = _abelian_valid_mask_single(axis, q0, q1, torch.device("cpu"))
        for a in range(12):
            ax, lo, hi = _abelian_update_single(axis, q0, q1, a)
            nxt[i, a] = ax * 16 + lo * 4 + hi
    return legal.to(dev), nxt.to(dev)


def verify_cpu_qtm12(starts_np: np.ndarray, trajs_np: np.ndarray, solved_np: np.ndarray, qtm_np: np.ndarray):
    for i in range(len(starts_np)):
        if solved_np[i]:
            s = starts_np[i].copy()
            acts = trajs_np[i][trajs_np[i] >= 0]
            assert len(acts) == qtm_np[i] <= MAX_QTM, f"QTM budget mismatch on cube {i}"
            for a in acts:
                s = s[MOVES[a]]
            assert np.array_equal(s, SOLVED_NP), f"CPU replay verification failed on cube {i}"


def verify_cpu_htm18(
    starts_np: np.ndarray,
    trajs_np: np.ndarray,
    solved_np: np.ndarray,
    qtm_np: np.ndarray,
    ac_perms_np: np.ndarray,
    ac_cost_np: np.ndarray,
):
    for i in range(len(starts_np)):
        if solved_np[i]:
            s = starts_np[i].copy()
            acts = trajs_np[i][trajs_np[i] >= 0]
            cost = int(ac_cost_np[acts].sum())
            assert cost == qtm_np[i] <= MAX_QTM, f"HTM->QTM budget exceeded on cube {i}"
            for a in acts:
                s = s[ac_perms_np[a]]
            assert np.array_equal(s, SOLVED_NP), f"CPU replay verification failed on AC cube {i}"


def resolve_checkpoint(path_or_none: str | None, hf_filename: str) -> str:
    if path_or_none and os.path.isfile(path_or_none):
        return path_or_none
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO, filename=hf_filename)


def load_magi(path: str, dev: torch.device):
    ck = load_checkpoint_data(path, map_location="cpu")
    cfg = MagiConfig(**ck["model_config"])
    cfg.grad_checkpoint = False
    model = MagiNet(cfg)
    model.load_state_dict(ck["model_state"], strict=True)
    model = model.to(dev).eval()
    adapter = None
    if ck.get("adapter_state"):
        adapter = HistoryAdapter()
        adapter.load_state_dict(ck["adapter_state"], strict=True)
        adapter = adapter.to(dev).eval()
    penalty_scale = float(ck.get("penalty_scale", 20.0))
    return model, adapter, penalty_scale, ck


@torch.inference_mode()
def eval_magi(
    env: GPUCubeEnv,
    model: MagiNet,
    LEGAL: torch.Tensor,
    NEXT: torch.Tensor,
    starts: torch.Tensor,
    mode: str,
    num_syms: int = 1,
    restarts: int = 1,
    adapter: HistoryAdapter | None = None,
    penalty_scale: float = 20.0,
    amp_dtype: torch.dtype = torch.bfloat16,
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray, int]:
    dev = env.device
    use_amp = dev.type == "cuda" and amp_dtype != torch.float32
    N = starts.shape[0]
    starts_gpu = starts.to(dev)
    solved_overall = torch.zeros(N, device=dev, dtype=torch.bool)
    final_qtm = torch.zeros(N, device=dev, dtype=torch.long)
    final_trajs = torch.full((N, MAX_QTM), -1, device=dev, dtype=torch.long)
    loop_misses = 0

    sym_ids = env.get_sym_subset(num_syms)
    log_m = float(np.log(max(1, num_syms)))
    rng_gen = torch.Generator(device=dev).manual_seed(777)

    for attempt in range(max(1, restarts)):
        need = torch.where(~solved_overall)[0]
        if need.numel() == 0:
            break
        M = need.shape[0]
        states = starts_gpu[need].clone()
        done = env.is_solved(states)
        solve_len = torch.zeros(M, device=dev, dtype=torch.long)
        ctx = torch.full((M,), 48, device=dev, dtype=torch.long)
        h4 = torch.full((M, 4), 12, device=dev, dtype=torch.long)
        hist = states.new_empty((M, MAX_QTM, 54))
        trajs = torch.full((M, MAX_QTM), -1, device=dev, dtype=torch.long)
        looped = torch.zeros(M, device=dev, dtype=torch.bool)

        for t in range(MAX_QTM):
            active = torch.where(~done)[0]
            if active.numel() == 0:
                break
            cur = states[active]
            A = active.shape[0]
            hist[active, t] = cur

            if num_syms == 1:
                sc_list = []
                for c0 in range(0, A, chunk):
                    sub = cur[c0 : c0 + chunk]
                    feats = env.extract_features(sub)
                    with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                        out = model(feats)
                    lp = F.log_softmax(out["policy_logits"].float(), dim=-1)
                    q = model.expected_q(out["q_logits"], feats["parity"])
                    sc_list.append(0.65 * lp - q)
                scores = torch.cat(sc_list, dim=0)
            else:
                si, sp, mm_s = env.sym_inv[sym_ids], env.sym_perm[sym_ids], env.sym_move[sym_ids]
                sc_list = []
                a_step = max(1, chunk // num_syms)
                for c0 in range(0, A, a_step):
                    sub = cur[c0 : c0 + a_step]
                    a_s = sub.shape[0]
                    gath = torch.gather(sub.unsqueeze(1).expand(a_s, num_syms, 54), 2, si.unsqueeze(0).expand(a_s, num_syms, 54))
                    conj = torch.gather(sp.unsqueeze(0).expand(a_s, num_syms, 54), 2, gath.long()).reshape(a_s * num_syms, 54)
                    feats = env.extract_features(conj)
                    with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                        out = model(feats)
                    eq = torch.gather(model.expected_q(out["q_logits"], feats["parity"]).view(a_s, num_syms, 12), 2, mm_s.unsqueeze(0).expand(a_s, num_syms, 12))
                    lp = torch.gather(F.log_softmax(out["policy_logits"].float(), dim=-1).view(a_s, num_syms, 12), 2, mm_s.unsqueeze(0).expand(a_s, num_syms, 12))
                    pooled_lp = 0.5 * lp.mean(1) + 0.5 * (torch.logsumexp(lp, 1) - log_m)
                    sc_list.append(0.65 * pooled_lp - eq.mean(1))
                scores = torch.cat(sc_list, dim=0)

            if adapter is not None:
                scores = scores.float() - penalty_scale * torch.sigmoid(adapter(h4[active]))

            if attempt > 0:
                noise = torch.randn(scores.shape, device=dev, dtype=scores.dtype, generator=rng_gen)
                scores = scores + noise * (0.12 * (1.0 + 0.5 * (attempt - 1)))

            valid = torch.ones_like(scores, dtype=torch.bool) if mode == "OPEN" else LEGAL[ctx[active]]
            if mode == "FULL" and t > 0:
                same = (hist[active, :t] == cur[:, None]).all(-1)
                banned = torch.where(same & (trajs[active, :t] >= 0), trajs[active, :t], 12)
                used = torch.zeros((A, 13), device=dev, dtype=torch.bool)
                used.scatter_(1, banned, True)
                free = ~used[:, :12]
                both = valid & free
                valid = torch.where(both.any(1, True), both, torch.where(free.any(1, True), free, True))

            acts = scores.masked_fill(~valid, -torch.inf).argmax(dim=1)
            trajs[active, t] = acts
            if adapter is not None:
                h4[active] = torch.cat([h4[active, 1:], acts[:, None]], dim=1)
            if mode != "OPEN":
                ctx[active] = NEXT[ctx[active], acts]

            ns = env.apply_moves(cur, acts)
            states[active] = ns
            looped[active] |= (hist[active, : t + 1] == ns[:, None]).all(-1).any(1)
            now_s = env.is_solved(ns)
            if now_s.any():
                g = active[now_s]
                done[g] = True
                solve_len[g] = t + 1

        if attempt == restarts - 1:
            loop_misses = int((looped & ~done).sum().item())

        newly = torch.where(done)[0]
        if newly.numel() > 0:
            g_idx = need[newly]
            solved_overall[g_idx] = True
            final_qtm[g_idx] = solve_len[newly]
            final_trajs[g_idx] = trajs[newly]

    s_np, q_np, t_np = solved_overall.cpu().numpy(), final_qtm.cpu().numpy(), final_trajs.cpu().numpy()
    verify_cpu_qtm12(starts.cpu().numpy(), t_np, s_np, q_np)
    return s_np, q_np, loop_misses


def build_ac_bridge(env: GPUCubeEnv) -> dict:
    from alphacube.env import Cube3

    c = Cube3(allow_wide=False)
    faces = np.array([0, 3, 4, 1, 5, 2])
    slots = (faces[:, None] * 9 + np.array([6, 3, 0, 7, 4, 1, 8, 5, 2])).ravel()
    ac_perms_list, ac_cost_list = [], []
    for m_name in c.moves:
        if m_name.endswith("2"):
            q = MOVES[NAME_TO_QTM[m_name[:-1]]]
            ac_perms_list.append(q[q])
            ac_cost_list.append(2)
        else:
            ac_perms_list.append(MOVES[NAME_TO_QTM[m_name]])
            ac_cost_list.append(1)
    ac_perms_np = np.stack(ac_perms_list).astype(np.uint8)
    ac_perms = torch.from_numpy(ac_perms_np).to(env.device)

    sym_ac_move = torch.zeros((48, 18), device=env.device, dtype=torch.long)
    for g in range(48):
        conj_m = env.conjugate(ac_perms, torch.full((18,), g, device=env.device, dtype=torch.long))
        for a in range(18):
            sym_ac_move[g, a] = torch.where((ac_perms == conj_m[a].unsqueeze(0)).all(dim=-1))[0][0]

    return {
        "ac_slots": torch.tensor(slots, device=env.device, dtype=torch.long),
        "ac_colors": torch.tensor(faces.argsort(), device=env.device, dtype=torch.long),
        "ac_inv": torch.tensor(c.moves_ix_inference, device=env.device, dtype=torch.long),
        "ac_perms": ac_perms,
        "ac_perms_np": ac_perms_np,
        "ac_cost_np": np.array(ac_cost_list, dtype=np.int64),
        "ac_cost": torch.tensor(ac_cost_list, device=env.device, dtype=torch.long),
        "sym_ac_move": sym_ac_move,
    }


@torch.inference_mode()
def eval_alphacube(
    env: GPUCubeEnv,
    bridge: dict,
    model_id: str,
    starts: torch.Tensor,
    configs: list[tuple[str, str, int, int]],
    chunk: int = 512,
) -> list[tuple[str, np.ndarray, np.ndarray, int]]:
    import alphacube

    alphacube.set_verbose(40)
    alphacube.load(model_id)
    model = alphacube.solver.model.to(env.device).float().eval()
    dev = env.device
    N = starts.shape[0]
    starts_gpu = starts.to(dev)
    starts_np = starts.cpu().numpy()
    ac_slots, ac_colors, ac_inv = bridge["ac_slots"], bridge["ac_colors"], bridge["ac_inv"]
    ac_perms, ac_perms_np = bridge["ac_perms"], bridge["ac_perms_np"]
    ac_cost, ac_cost_np = bridge["ac_cost"], bridge["ac_cost_np"]
    sym_ac_move = bridge["sym_ac_move"]
    ac_face = torch.arange(18, device=dev) // 3

    def ac_fp32(x_ac: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(x_ac.long(), 6).reshape(-1, 324).to(dtype=torch.float32)
        for layer in model.layers:
            x = layer(x)
        return x

    outputs = []
    for label, mode, num_syms, restarts in configs:
        solved_overall = torch.zeros(N, device=dev, dtype=torch.bool)
        final_qtm = torch.zeros(N, device=dev, dtype=torch.long)
        final_trajs = torch.full((N, MAX_QTM), -1, device=dev, dtype=torch.long)
        loop_misses = 0
        sym_ids = env.get_sym_subset(num_syms)
        log_m = float(np.log(max(1, num_syms)))
        rng_gen = torch.Generator(device=dev).manual_seed(777)

        for attempt in range(max(1, restarts)):
            need = torch.where(~solved_overall)[0]
            if need.numel() == 0:
                break
            M = need.shape[0]
            states = starts_gpu[need].clone()
            done = env.is_solved(states)
            stopped = done.clone()
            spent = torch.zeros(M, device=dev, dtype=torch.long)
            prev_f = torch.full((M,), -1, device=dev, dtype=torch.long)
            prev2_f = torch.full((M,), -1, device=dev, dtype=torch.long)
            hist = states.new_empty((M, MAX_QTM, 54))
            trajs = torch.full((M, MAX_QTM), -1, device=dev, dtype=torch.long)
            looped = torch.zeros(M, device=dev, dtype=torch.bool)

            for t in range(MAX_QTM):
                active = torch.where(~stopped)[0]
                if active.numel() == 0:
                    break
                cur = states[active]
                A = active.shape[0]
                hist[active, t] = cur

                if num_syms == 1:
                    lps = []
                    for c0 in range(0, A, chunk):
                        sub = cur[c0 : c0 + chunk]
                        x_ac = ac_colors[sub[:, ac_slots].long() // 9]
                        lps.append(F.log_softmax(ac_fp32(x_ac), dim=-1)[:, ac_inv])
                    scores = torch.cat(lps, dim=0)
                else:
                    si, sp, mm_s = env.sym_inv[sym_ids], env.sym_perm[sym_ids], sym_ac_move[sym_ids]
                    lps = []
                    a_step = max(1, chunk // num_syms)
                    for c0 in range(0, A, a_step):
                        sub = cur[c0 : c0 + a_step]
                        a_s = sub.shape[0]
                        gath = torch.gather(sub.unsqueeze(1).expand(a_s, num_syms, 54), 2, si.unsqueeze(0).expand(a_s, num_syms, 54))
                        conj = torch.gather(sp.unsqueeze(0).expand(a_s, num_syms, 54), 2, gath.long()).reshape(a_s * num_syms, 54)
                        x_ac = ac_colors[conj[:, ac_slots].long() // 9]
                        lp = F.log_softmax(ac_fp32(x_ac), dim=-1).view(a_s, num_syms, 18)
                        lp_o = torch.gather(lp, 2, mm_s.unsqueeze(0).expand(a_s, num_syms, 18))[:, :, ac_inv]
                        lps.append(0.5 * lp_o.mean(1) + 0.5 * (torch.logsumexp(lp_o, 1) - log_m))
                    scores = torch.cat(lps, dim=0)

                if attempt > 0:
                    noise = torch.randn(scores.shape, device=dev, dtype=scores.dtype, generator=rng_gen)
                    scores = scores + noise * (0.12 * (1.0 + 0.5 * (attempt - 1)))

                if mode == "OPEN":
                    valid = torch.ones_like(scores, dtype=torch.bool)
                else:
                    pf = prev_f[active].unsqueeze(1)
                    p2f = prev2_f[active].unsqueeze(1)
                    fg = ac_face.unsqueeze(0)
                    valid = ~(((pf >= 0) & (fg == pf)) | ((p2f >= 0) & (fg == p2f) & ((pf // 2) == (fg // 2))))

                if mode == "FULL" and t > 0:
                    same = (hist[active, :t] == cur[:, None]).all(-1)
                    banned = torch.where(same & (trajs[active, :t] >= 0), trajs[active, :t], 18)
                    used = torch.zeros((A, 19), device=dev, dtype=torch.bool)
                    used.scatter_(1, banned, True)
                    free = ~used[:, :18]
                    both = valid & free
                    valid = torch.where(both.any(1, True), both, torch.where(free.any(1, True), free, True))

                # Equal 80-QTM budget enforcement
                valid = valid & (ac_cost[None, :] <= (MAX_QTM - spent[active, None]))
                can_move = valid.any(dim=1)
                if not can_move.all():
                    stopped[active[~can_move]] = True
                    active = active[can_move]
                    if active.numel() == 0:
                        break
                    cur, scores, valid = cur[can_move], scores[can_move], valid[can_move]

                acts = scores.masked_fill(~valid, -torch.inf).argmax(dim=1)
                trajs[active, t] = acts
                spent[active] += ac_cost[acts]
                if mode != "OPEN":
                    prev2_f[active] = prev_f[active]
                    prev_f[active] = ac_face[acts]

                ns = torch.gather(cur, 1, ac_perms[acts].long())
                states[active] = ns
                looped[active] |= (hist[active, : t + 1] == ns[:, None]).all(-1).any(1)
                now_s = env.is_solved(ns)
                if now_s.any():
                    g = active[now_s]
                    done[g] = True
                    stopped[g] = True
                oob = spent[active] >= MAX_QTM
                if oob.any():
                    stopped[active[oob]] = True

            if attempt == restarts - 1:
                loop_misses = int((looped & ~done).sum().item())

            newly = torch.where(done)[0]
            if newly.numel() > 0:
                g_idx = need[newly]
                solved_overall[g_idx] = True
                final_qtm[g_idx] = spent[newly]
                final_trajs[g_idx] = trajs[newly]

        s_np, q_np, t_np = solved_overall.cpu().numpy(), final_qtm.cpu().numpy(), final_trajs.cpu().numpy()
        verify_cpu_htm18(starts_np, t_np, s_np, q_np, ac_perms_np, ac_cost_np)
        outputs.append((label, s_np, q_np, loop_misses))

    del alphacube.solver.model, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def format_strat_row(name: str, s: np.ndarray, q: np.ndarray, offsets: list, lm: int | None = None) -> dict:
    per_d, deep = {}, []
    for lb, s0, s1 in offsets:
        sl = s[s0:s1]
        per_d[lb] = round(100.0 * float(sl.mean()), 2)
        if lb in ("d=16", "d=20", "d=26", "WCA-25"):
            deep.extend(q[s0:s1][sl].tolist())
    row = {
        "name": name,
        "solved": int(s.sum()),
        "total": int(len(s)),
        "pct": round(100.0 * float(s.mean()), 2),
        "deep_qtm": round(float(np.mean(deep)), 2) if deep else float(MAX_QTM),
        "by_depth": per_d,
    }
    if lm is not None:
        row["loop_misses"] = int(lm)
    d_str = " ".join(f"{k}:{v:.0f}%" for k, v in per_d.items())
    lm_s = f" | lm={lm}" if lm is not None else ""
    print(f"  {name:<24} | {row['pct']:5.1f}% ({row['solved']:>4}/{row['total']}) | deep_QTM={row['deep_qtm']:5.2f}{lm_s} | {d_str}", flush=True)
    return row


def format_unif_row(name: str, s: np.ndarray, q: np.ndarray, lm: int | None = None) -> dict:
    row = {
        "name": name,
        "solved": int(s.sum()),
        "total": int(len(s)),
        "pct": round(100.0 * float(s.mean()), 3),
        "avg_qtm": round(float(q[s].mean()), 2) if s.any() else float(MAX_QTM),
    }
    if lm is not None:
        row["loop_misses"] = int(lm)
    lm_s = f" | loop_misses={lm}" if lm is not None else ""
    print(f"  {name:<24} | {row['pct']:6.2f}% ({row['solved']:>4}/{row['total']}) | avg_QTM={row['avg_qtm']:5.2f}{lm_s}", flush=True)
    return row


def parse_args():
    p = argparse.ArgumentParser(description="Reproducible equal-80-QTM zero-search Rubik's Cube benchmark.")
    p.add_argument("--models", type=str, default="magi_v36", help="Comma-separated: magi_v36,magi_v25,ac_base,ac_large")
    p.add_argument("--suite", type=str, default="both", choices=["stratified", "uniform", "both"])
    p.add_argument("--n-per-depth", type=int, default=125, help="Cubes per depth bucket (x8 = 1,000)")
    p.add_argument("--n-uniform", type=int, default=4000, help="Uniform random legal cubes")
    p.add_argument("--seed-strat", type=int, default=2026)
    p.add_argument("--seed-unif", type=int, default=20260002)
    p.add_argument("--v36-ckpt", type=str, default=None, help="Local path to magi_v36_best.safetensors (auto-downloads from HF if omitted)")
    p.add_argument("--v25-ckpt", type=str, default=None, help="Local path to magi_v25_step12000.safetensors")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out", type=str, default=None, help="Optional path to save JSON report")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.perf_counter()
    env = GPUCubeEnv(args.device)
    dev = env.device
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    LEGAL, NEXT = build_abelian_tables(dev)
    selected = [m.strip().lower() for m in args.models.split(",") if m.strip()]

    gpu_label = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"[Magi Benchmark] Device: {gpu_label} | Magi AMP: {amp_dtype} | Equal Budget: {MAX_QTM} QTM", flush=True)

    report = {
        "meta": {
            "device": gpu_label,
            "magi_amp": str(amp_dtype),
            "max_qtm": MAX_QTM,
            "models": selected,
            "seed_strat": args.seed_strat,
            "seed_unif": args.seed_unif,
        },
        "stratified": [],
        "uniform": [],
    }

    starts_strat, offsets = (None, None)
    starts_unif = None
    if args.suite in ("stratified", "both"):
        starts_strat, offsets = generate_stratified_suite(env, cubes_per_depth=args.n_per_depth, seed=args.seed_strat)
        report["meta"]["stratified_sha256"] = sha256_tensor(starts_strat)
        print(f"Stratified suite: {len(starts_strat):,} cubes | SHA-256: {report['meta']['stratified_sha256'][:16]}...", flush=True)
    if args.suite in ("uniform", "both"):
        starts_unif = sample_uniform_cubes(args.n_uniform, seed=args.seed_unif)
        report["meta"]["uniform_sha256"] = sha256_tensor(starts_unif)
        print(f"Uniform suite   : {len(starts_unif):,} cubes | SHA-256: {report['meta']['uniform_sha256'][:16]}...", flush=True)

    def run_magi_key(tag: str, ckpt_arg: str | None, hf_file: str, modes: list):
        path = resolve_checkpoint(ckpt_arg, hf_file)
        model, adapter, ps, ck = load_magi(path, dev)
        print(f"\n--- {tag} (step={ck.get('step', '?')}, adapter={adapter is not None}) ---", flush=True)
        if starts_strat is not None:
            print("[Stratified]", flush=True)
            for lbl, mode, ns, nr, use_ad in modes:
                s, q, lm = eval_magi(env, model, LEGAL, NEXT, starts_strat, mode, ns, nr,
                                     adapter=(adapter if use_ad else None), penalty_scale=ps, amp_dtype=amp_dtype)
                report["stratified"].append(format_strat_row(f"{tag} ({lbl})", s, q, offsets, lm if mode == "OPEN" else None))
        if starts_unif is not None:
            print("[Uniform]", flush=True)
            for lbl, mode, ns, nr, use_ad in modes:
                s, q, lm = eval_magi(env, model, LEGAL, NEXT, starts_unif, mode, ns, nr,
                                     adapter=(adapter if use_ad else None), penalty_scale=ps, amp_dtype=amp_dtype)
                report["uniform"].append(format_unif_row(f"{tag} ({lbl})", s, q, lm if mode == "OPEN" else None))
        del model, adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "magi_v36" in selected:
        run_magi_key("Magi v3.6", args.v36_ckpt, DEFAULT_V36_HF, [
            ("1v OPEN", "OPEN", 1, 1, True),
            ("1v FULL", "FULL", 1, 1, True),
            ("8x3",     "FULL", 8, 3, False),
        ])

    if "magi_v25" in selected:
        run_magi_key("Magi v2.5", args.v25_ckpt, DEFAULT_V25_HF, [
            ("1v OPEN", "OPEN", 1, 1, False),
            ("1v FULL", "FULL", 1, 1, False),
            ("8x3",     "FULL", 8, 3, False),
        ])

    ac_models = [m for m in ("ac_base", "ac_large") if m in selected]
    if ac_models:
        bridge = build_ac_bridge(env)
        for key in ac_models:
            mid = key.split("_")[1]
            tag = f"AC-{mid}"
            cfgs = [(f"{tag} (1v OPEN)", "OPEN", 1, 1), (f"{tag} (1v FULL)", "FULL", 1, 1), (f"{tag} (8x3)", "FULL", 8, 3)]
            print(f"\n--- {tag} (FP32, exact 80-QTM budget) ---", flush=True)
            if starts_strat is not None:
                print("[Stratified]", flush=True)
                for lbl, s, q, lm in eval_alphacube(env, bridge, mid, starts_strat, cfgs):
                    report["stratified"].append(format_strat_row(lbl, s, q, offsets, lm if "OPEN" in lbl else None))
            if starts_unif is not None:
                print("[Uniform]", flush=True)
                for lbl, s, q, lm in eval_alphacube(env, bridge, mid, starts_unif, cfgs):
                    report["uniform"].append(format_unif_row(lbl, s, q, lm if "OPEN" in lbl else None))

    elapsed = time.perf_counter() - t0
    report["meta"]["elapsed_sec"] = round(elapsed, 1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved report -> {args.out}", flush=True)
    print(f"\nAll solutions independently replay-verified in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
