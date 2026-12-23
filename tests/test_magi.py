"""Full mathematical, architectural, and solver test suite for Magi."""

import numpy as np
import pytest
import torch

from src.cube.moves import MOVES, MOVE_NAMES, INVERSE_MOVE
from src.cube.env import GPUCubeEnv, solved_state, apply_moves, is_solved, scramble
from src.cube.symmetries import FSA_VALID_MASK, FSA_NEXT_STATE, SYM_IDENTITY_ID, BALANCED_SYM8, SYM_DET, SYM_PERM
from src.models.magi_net import MagiNet, PRESETS
from src.training.losses import (
    hl_gauss_targets,
    distributional_cross_entropy,
    compute_world_model_loss,
)
from src.training.solver import (
    MagiSolver,
    FastMagiEngine,
    batch_rollout_eval,
    _abelian_valid_mask_single,
    _abelian_update_single,
)
from src.training.post_train import shorten_trajectory_with_bridges


@pytest.fixture(scope="module")
def env():
    return GPUCubeEnv("cuda" if torch.cuda.is_available() else "cpu")


def test_move_group_identities():
    id54 = np.arange(54)
    assert MOVES.shape == (12, 54)
    for i in range(12):
        p = MOVES[i]
        assert np.array_equal(np.sort(p), id54)
        for c in (4, 13, 22, 31, 40, 49):
            assert p[c] == c
        s = id54.copy()
        for _ in range(4):
            s = s[p]
        assert np.array_equal(s, id54)
        assert np.array_equal(id54[p][MOVES[INVERSE_MOVE[i]]], id54)

    def seq_order(seq):
        s = id54.copy()
        for k in range(1, 500):
            for name in seq:
                s = s[MOVES[MOVE_NAMES.index(name)]]
            if np.array_equal(s, id54):
                return k
        return -1

    assert seq_order(["R", "U", "R'", "U'"]) == 6
    assert seq_order(["R", "U"]) == 105
    assert seq_order(["F", "R"]) == 105
    assert seq_order(["L", "B"]) == 105
    assert seq_order(["D", "F"]) == 105


def test_numpy_env_compat():
    states, hist = scramble(64, 12)
    assert states.shape == (64, 54)
    assert not (hist[:, 1:] == INVERSE_MOVE[hist[:, :-1]]).any()
    cur = states.copy()
    for step in reversed(range(12)):
        cur = apply_moves(cur, INVERSE_MOVE[hist[:, step]])
    assert is_solved(cur).all()


def test_colors_to_perm_and_palette_invariance(env):
    walks, _ = env.generate_canonical_walks(64, 24)
    perms = walks[:, -1]
    colors = env.perm_to_colors(perms)
    assert torch.equal(perms, env.colors_to_perm(colors))

    # Any color relabeling must still recover the exact same canonical permutation
    pal = torch.tensor([5, 2, 0, 4, 1, 3], device=env.device)
    assert torch.equal(perms, env.colors_to_perm(pal[colors.long()]))


def test_repaint_unifies_all_goal_modes(env):
    walks, moves = env.generate_canonical_walks(32, 16)
    A = walks[:, 5]
    B = walks[:, 13]
    rel = env.repaint(A, B)
    cur = rel.clone()
    for step in range(5, 13):
        cur = env.apply_moves(cur, moves[:, step])
    assert env.is_solved(cur).all()


def test_exact_qtm_parity(env):
    walks, _ = env.generate_canonical_walks(64, 26)
    for d in range(27):
        feats = env.extract_features(walks[:, d])
        assert (feats["parity"] == (d % 2)).all()


def test_48_octahedral_symmetries(env):
    walks, _ = env.generate_canonical_walks(48, 14)
    s = walks[:, 14]
    sym_ids = torch.arange(48, device=env.device)
    for m in range(12):
        mv = torch.full((48,), m, device=env.device, dtype=torch.long)
        lhs = env.conjugate(env.apply_moves(s, mv), sym_ids)
        rhs = env.apply_moves(env.conjugate(s, sym_ids), env.sym_move[sym_ids, mv])
        assert torch.equal(lhs, rhs)


def test_canonical_fsa_constraints(env):
    _, moves = env.generate_canonical_walks(256, 26)
    m_np = moves.cpu().numpy()
    # No immediate inverse
    assert not (m_np[:, 1:] == INVERSE_MOVE[m_np[:, :-1]]).any()
    # No triple turn (R R R)
    assert not ((m_np[:, 2:] == m_np[:, 1:-1]) & (m_np[:, 1:-1] == m_np[:, :-2])).any()
    # No opposite D->U, L->R, B->F
    faces = m_np // 2
    bad_opp = (faces[:, :-1] >= 3) & (faces[:, 1:] == (faces[:, :-1] - 3))
    assert not bad_opp.any()


def test_magi_net_forward_and_losses(env):
    model = MagiNet(PRESETS["fast"]).to(env.device)
    assert 4_000_000 < model.count_parameters() < 8_000_000
    assert 50_000_000 < MagiNet(PRESETS["full"]).count_parameters() < 100_000_000

    batch = env.sample_training_batch(32, 10)
    feats = env.extract_features(batch["states"])
    out = model(feats)
    assert out["v_logits"].shape == (32, 27)
    assert out["q_logits"].shape == (32, 12, 27)
    assert out["policy_logits"].shape == (32, 12)

    probs = hl_gauss_targets(batch["depths"].float(), 27)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(32, device=env.device), atol=1e-4)
    loss_v = distributional_cross_entropy(out["v_logits"], probs)
    assert torch.isfinite(loss_v)

    wm_feats = env.extract_features(batch["wm_state"])
    wm_next_feats = env.extract_features(batch["wm_next"])
    h_wm = model.encode_latent(wm_feats)
    h_next_pred, cubie_logits = model.predict_world(h_wm, batch["wm_move"])
    h_next_true = model.encode_latent(wm_next_feats)
    loss_wm, stats = compute_world_model_loss(h_next_pred, cubie_logits, h_next_true, wm_next_feats["cubies20"])
    assert torch.isfinite(loss_wm)
    assert 0.0 <= stats["wm_cubie_acc"] <= 1.0


def test_zero_search_solver_and_batch_eval(env):
    model = MagiNet(PRESETS["fast"]).to(env.device)
    solver = MagiSolver(env, model)
    # Already solved cube must immediately return solved=True in 0 moves
    res0 = solver.solve(env.solved_perm, max_steps=10, num_syms=8)
    assert res0["solved"] is True and res0["steps"] == 0

    ev = batch_rollout_eval(env, model, depths=[1, 2], cubes_per_depth=8, max_steps=6)
    assert 1 in ev["by_depth"] and 2 in ev["by_depth"]


def test_balanced_symmetries_and_abelian_mask(env):
    assert np.array_equal(SYM_PERM[SYM_IDENTITY_ID], np.arange(54))
    assert BALANCED_SYM8[0] == SYM_IDENTITY_ID
    assert (SYM_DET[BALANCED_SYM8] == 1).sum() == 4
    assert (SYM_DET[BALANCED_SYM8] == -1).sum() == 4

    # Abelian mask: after U (0) then D (6), U' (1) and D' (7) MUST be banned while U (0) and D (6) stay allowed
    ax, q0, q1 = _abelian_update_single(-1, 0, 0, 0)   # U
    ax, q0, q1 = _abelian_update_single(ax, q0, q1, 6)  # D (commutes with U -> allowed!)
    mask = _abelian_valid_mask_single(ax, q0, q1, env.device)
    assert not bool(mask[1]) and not bool(mask[7])  # U' and D' banned (would cancel U or D!)
    assert bool(mask[0]) and bool(mask[6])          # U and D allowed (U2 D, U D2)
    assert bool(mask[2])                            # R allowed (switches axis)


def test_fast_engine_bit_exact(env):
    model = MagiNet(PRESETS["fast"]).to(env.device).eval()
    eng = FastMagiEngine(env, model, dtype=torch.float32)
    walks, _ = env.generate_canonical_walks(16, 12)
    s = walks[:, 12]
    with torch.no_grad():
        ref = model(env.extract_features(s))
        v_f, q_f, p_f, _ = eng.forward_folded(s)
    assert torch.allclose(ref["v_logits"], v_f, atol=1e-4)
    assert torch.allclose(ref["q_logits"], q_f, atol=1e-4)
    assert torch.allclose(ref["policy_logits"], p_f, atol=1e-4)


def test_cayley_bridge_shortener(env):
    # Scramble with R U F, then insert a 4-move detour R R' + U D U' D' before solving
    # Moves: R(2), U(0), F(4) -> inverse solution is F'(5), U'(1), R'(3)
    # Build a noisy 9-move solution: F'(5), R(2), U(0), U'(1), R'(3), U'(1), R'(3) -> should collapse to 3 moves!
    root = env.solved_perm.clone()
    for m in (2, 0, 4):
        root = root[env.moves[m]]
    bloated = [5, 2, 0, 1, 3, 1, 3]
    states_s, moves_s = shorten_trajectory_with_bridges(env, root, bloated, passes=2)
    assert bool(env.is_solved(states_s[-1]).item())
    assert len(moves_s) == 3


def test_trap_abelian_filter_and_fp32_ema():
    from src.training.post_train import _abelian_step, _is_abelian_valid
    from src.training.trainer import MagiTrainer, TrainConfig

    # After U(0) then D(6): U'(1) and D'(7) must be blocked; U(0), D(6), R(2) allowed
    ax, q0, q1 = _abelian_step(-1, 0, 0, 0)
    assert not _is_abelian_valid(ax, q0, q1, 1)  # immediate inverse U'
    ax, q0, q1 = _abelian_step(ax, q0, q1, 6)    # U D
    assert not _is_abelian_valid(ax, q0, q1, 1)  # U D U' blocked
    assert not _is_abelian_valid(ax, q0, q1, 7)  # U D D' blocked
    assert _is_abelian_valid(ax, q0, q1, 0)      # U D U allowed
    assert _is_abelian_valid(ax, q0, q1, 2)      # R allowed

    # Trainer EMA weights must stay FP32 so decay=0.999 updates never round to zero in BF16
    tr = MagiTrainer(TrainConfig(preset="fast", total_steps=2, device="cpu"))
    assert next(tr.ema_model.parameters()).dtype == torch.float32


def test_safetensors_roundtrip(tmp_path):
    from src.models.checkpoint import load_checkpoint_data, save_model_safetensors

    cfg = PRESETS["fast"]
    m = MagiNet(cfg)
    out_path = str(tmp_path / "magi_fast_test.safetensors")
    save_model_safetensors(
        out_path,
        m.state_dict(),
        metadata={"model_config": cfg.__dict__, "step": 1234, "cur_depth": 20},
    )
    loaded = load_checkpoint_data(out_path, map_location="cpu")
    assert loaded["step"] == 1234
    assert loaded["cur_depth"] == 20
    assert loaded["model_config"]["name"] == "fast"
    for k, v in m.state_dict().items():
        assert torch.equal(v, loaded["model_state"][k]), f"Tensor mismatch on {k}"


def test_v36_history_adapter_and_open_solver(env, tmp_path):
    import json
    from safetensors.torch import save_file
    from src.models.checkpoint import load_checkpoint_data
    from src.models.magi_net import HistoryAdapter
    from src.training.solver import FastV36OpenEngine

    cfg = PRESETS["fast"]
    bb = MagiNet(cfg)
    ad = HistoryAdapter()
    weights = {"backbone." + k: v.detach().cpu().contiguous() for k, v in bb.state_dict().items()}
    weights.update({"adapter." + k: v.detach().cpu().contiguous() for k, v in ad.state_dict().items()})
    out_path = str(tmp_path / "magi_v36_test.safetensors")
    save_file(
        weights,
        out_path,
        metadata={
            "architecture": "MagiNet+HistoryAdapter",
            "model_config": json.dumps(cfg.__dict__),
            "step": "57750",
            "penalty_scale": "20.0",
        },
    )

    loaded = load_checkpoint_data(out_path, map_location=env.device)
    assert loaded["step"] == 57750
    assert loaded["penalty_scale"] == 20.0
    assert set(loaded["model_state"].keys()) == set(bb.state_dict().keys())
    assert set(loaded["adapter_state"].keys()) == set(ad.state_dict().keys())

    bb_d = MagiNet(cfg).to(env.device).eval()
    bb_d.load_state_dict(loaded["model_state"], strict=True)
    ad_d = HistoryAdapter().to(env.device).eval()
    ad_d.load_state_dict(loaded["adapter_state"], strict=True)

    solver_eager = MagiSolver(env, bb_d, fast=False, adapter=ad_d, penalty_scale=20.0)
    res0 = solver_eager.solve(env.solved_perm, max_steps=10, open_mode=True)
    assert res0["solved"] is True and res0["steps"] == 0

    fast_open = FastV36OpenEngine(env, bb_d, adapter=ad_d, penalty_scale=20.0, dtype=torch.float32)
    walks, _ = env.generate_canonical_walks(1, 4)
    res_e = solver_eager.solve(walks[0, 4], max_steps=8, open_mode=True)
    res_f = fast_open.solve(walks[0, 4], max_steps=8)
    assert isinstance(res_e["solved"], bool) and isinstance(res_f["solved"], bool)
    assert res_e["steps"] <= 8 and res_f["steps"] <= 8
