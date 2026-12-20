"""Full mathematical, architectural, and solver test suite for Magi."""

import numpy as np
import pytest
import torch

from src.cube.moves import MOVES, MOVE_NAMES, INVERSE_MOVE
from src.cube.env import GPUCubeEnv, solved_state, apply_moves, is_solved, scramble
from src.cube.symmetries import FSA_VALID_MASK, FSA_NEXT_STATE
from src.models.magi_net import MagiNet, PRESETS
from src.training.losses import hl_gauss_targets, distributional_cross_entropy, compute_world_model_loss
from src.training.solver import MagiSolver, batch_rollout_eval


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
