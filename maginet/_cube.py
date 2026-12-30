"""Self-contained exact 3x3 Rubik's Cube group, O_h symmetries, strict parser, and GPU/CPU engines.

Security invariants:
  - Strictly bounded Singmaster notation parser (max length, max moves, regex allowlist).
  - Independent pure-NumPy 54-sticker replay verifier for every solution.
"""

from __future__ import annotations

from itertools import permutations, product
import re
from typing import Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Exact 54-sticker quarter-turn moves (U, U', R, R', F, F', D, D', L, L', B, B')
# ---------------------------------------------------------------------------

def _make_move(face_start: int, strips: list[list[int]]) -> np.ndarray:
    matrix = np.arange(9).reshape(3, 3)
    clockwise = np.rot90(matrix, k=-1)
    perm = np.arange(54, dtype=np.int64)
    perm[face_start : face_start + 9] = face_start + clockwise.flatten()
    for i in range(4):
        perm[strips[(i + 1) % 4]] = strips[i]
    return perm


def _invert_move(perm: np.ndarray) -> np.ndarray:
    return perm[perm[perm]]


_U = _make_move(0,  [[18, 19, 20], [36, 37, 38], [45, 46, 47], [9, 10, 11]])
_R = _make_move(9,  [[20, 23, 26], [2, 5, 8],    [51, 48, 45], [29, 32, 35]])
_F = _make_move(18, [[6, 7, 8],    [9, 12, 15],  [29, 28, 27], [44, 41, 38]])
_D = _make_move(27, [[24, 25, 26], [15, 16, 17], [51, 52, 53], [42, 43, 44]])
_L = _make_move(36, [[0, 3, 6],    [18, 21, 24], [27, 30, 33], [53, 50, 47]])
_B = _make_move(45, [[2, 1, 0],    [36, 39, 42], [33, 34, 35], [17, 14, 11]])

MOVE_NAMES: tuple[str, ...] = ("U", "U'", "R", "R'", "F", "F'", "D", "D'", "L", "L'", "B", "B'")
MOVE_TO_ID: dict[str, int] = {name: i for i, name in enumerate(MOVE_NAMES)}
MOVES: np.ndarray = np.stack([
    _U, _invert_move(_U),
    _R, _invert_move(_R),
    _F, _invert_move(_F),
    _D, _invert_move(_D),
    _L, _invert_move(_L),
    _B, _invert_move(_B),
]).astype(np.int64)
INVERSE_MOVE: np.ndarray = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10], dtype=np.int64)

MAX_SCRAMBLE_CHARS = 4096
MAX_SCRAMBLE_QTM = 512
_VALID_TOKEN_RE = re.compile(r"^[URFDLB](?:['2])?$")


def parse_scramble(scramble: str | Sequence[str]) -> list[int]:
    """Strictly validate and parse Singmaster notation into QTM-12 move IDs (0..11).

    Accepts a whitespace-delimited string or sequence of tokens (`U, U', U2, ...`).
    Half-turns (`X2`) expand into two identical quarter-turns `[X, X]`.
    """
    if isinstance(scramble, str):
        if len(scramble) > MAX_SCRAMBLE_CHARS:
            raise ValueError(f"Scramble string too long ({len(scramble)} > {MAX_SCRAMBLE_CHARS} chars).")
        cleaned = scramble.replace("\u2019", "'").replace("\u2032", "'").strip()
        if not cleaned:
            return []
        tokens = cleaned.split()
    elif isinstance(scramble, Sequence) and not isinstance(scramble, (bytes, bytearray)):
        if len(scramble) > MAX_SCRAMBLE_QTM:
            raise ValueError(f"Too many move tokens ({len(scramble)} > {MAX_SCRAMBLE_QTM}).")
        tokens = []
        for item in scramble:
            if not isinstance(item, str):
                raise TypeError(f"Move token must be str, got {type(item).__name__}.")
            tokens.append(item.replace("\u2019", "'").replace("\u2032", "'").strip())
    else:
        raise TypeError(f"Scramble must be a Singmaster string or list of move strings, got {type(scramble).__name__}.")

    actions: list[int] = []
    for tok in tokens:
        if not _VALID_TOKEN_RE.match(tok):
            raise ValueError(f"Invalid Singmaster move token: {tok!r}")
        if tok.endswith("2"):
            m = MOVE_TO_ID[tok[:-1]]
            actions.extend((m, m))
        else:
            actions.append(MOVE_TO_ID[tok])
        if len(actions) > MAX_SCRAMBLE_QTM:
            raise ValueError(f"Scramble exceeds maximum allowed {MAX_SCRAMBLE_QTM} quarter turns.")
    return actions


def apply_move_ids_cpu(perm: np.ndarray, move_ids: Sequence[int]) -> np.ndarray:
    """Apply a sequence of QTM-12 move IDs to a 54-sticker permutation on CPU."""
    state = np.asarray(perm, dtype=np.uint8).copy()
    if state.shape != (54,):
        raise ValueError(f"Expected 54-sticker permutation, got shape {state.shape}.")
    for m in move_ids:
        m_int = int(m)
        if not (0 <= m_int < 12):
            raise ValueError(f"Invalid move ID: {m_int}")
        state = state[MOVES[m_int]]
    return state


def verify_solution_cpu(
    start_perm: np.ndarray,
    move_ids: Sequence[int],
    target_perm: np.ndarray | None = None,
) -> bool:
    """Independently verify that applying `move_ids` transforms `start_perm` into `target_perm` (or solved)."""
    expected = np.arange(54, dtype=np.uint8) if target_perm is None else np.asarray(target_perm, dtype=np.uint8)
    end_perm = apply_move_ids_cpu(start_perm, move_ids)
    return bool(np.array_equal(end_perm, expected))


# ---------------------------------------------------------------------------
# 2. Exact 3D cubie bijection, color<->perm LUTs, algebraic folding & O_h symmetries
# ---------------------------------------------------------------------------

FACE_NORMALS = (
    (0, 1, 0),   # 0: U
    (1, 0, 0),   # 1: R
    (0, 0, 1),   # 2: F
    (0, -1, 0),  # 3: D
    (-1, 0, 0),  # 4: L
    (0, 0, -1),  # 5: B
)


def _sticker_coords():
    pos_list, norm_list = [], []
    for f in range(6):
        n = FACE_NORMALS[f]
        for r in range(3):
            for c in range(3):
                u, v = c - 1, r - 1
                if f == 0:
                    p = (u, 1, v)
                elif f == 1:
                    p = (1, -v, -u)
                elif f == 2:
                    p = (u, -v, 1)
                elif f == 3:
                    p = (u, -1, -v)
                elif f == 4:
                    p = (-1, -v, u)
                else:
                    p = (-u, -v, -1)
                pos_list.append(p)
                norm_list.append(n)
    return pos_list, norm_list


STICKER_POS, STICKER_NORM = _sticker_coords()
_KEY_TO_IDX = {(STICKER_POS[i], STICKER_NORM[i]): i for i in range(54)}
CENTER_SLOTS = np.array([4, 13, 22, 31, 40, 49], dtype=np.int64)
NON_CENTER_SLOTS = np.array([i for i in range(54) if i not in set(CENTER_SLOTS)], dtype=np.int64)


def _build_cubie_tables():
    by_cubie: dict[tuple[int, int, int], list[int]] = {}
    for idx in range(54):
        by_cubie.setdefault(STICKER_POS[idx], []).append(idx)

    corner_triples = []
    for cpos, slots in sorted(by_cubie.items()):
        if len(slots) != 3:
            continue
        primary = [s for s in slots if (s // 9) in (0, 3)][0]
        others = [s for s in slots if s != primary]
        v0 = np.array(STICKER_NORM[primary])
        v1 = np.array(STICKER_NORM[others[0]])
        cvec = np.array(cpos)
        if np.dot(np.cross(v0, v1), cvec) < 0:
            corner_triples.append((primary, others[0], others[1]))
        else:
            corner_triples.append((primary, others[1], others[0]))

    edge_pairs = []
    for _, slots in sorted(by_cubie.items()):
        if len(slots) != 2:
            continue
        ud = [s for s in slots if (s // 9) in (0, 3)]
        primary = ud[0] if ud else [s for s in slots if (s // 9) in (2, 5)][0]
        other = [s for s in slots if s != primary][0]
        edge_pairs.append((primary, other))

    corner_ref_slots = np.array([t[0] for t in corner_triples], dtype=np.int64)
    edge_ref_slots = np.array([p[0] for p in edge_pairs], dtype=np.int64)

    sticker_to_corner = np.full(54, -1, dtype=np.int64)
    for cid, (s0, s1, s2) in enumerate(corner_triples):
        sticker_to_corner[s0] = cid * 3 + 0
        sticker_to_corner[s1] = cid * 3 + 1
        sticker_to_corner[s2] = cid * 3 + 2

    sticker_to_edge = np.full(54, -1, dtype=np.int64)
    for eid, (s0, s1) in enumerate(edge_pairs):
        sticker_to_edge[s0] = eid * 2 + 0
        sticker_to_edge[s1] = eid * 2 + 1

    corner_slot_self, corner_slot_cw, corner_slot_ccw = [], [], []
    corner_color_lut = np.full(6 * 6 * 6, -1, dtype=np.int64)
    for s0, s1, s2 in corner_triples:
        cyc = (s0, s1, s2)
        for k in range(3):
            a, b, c = cyc[k], cyc[(k + 1) % 3], cyc[(k + 2) % 3]
            corner_slot_self.append(a)
            corner_slot_cw.append(b)
            corner_slot_ccw.append(c)
            corner_color_lut[(a // 9) * 36 + (b // 9) * 6 + (c // 9)] = a

    edge_slot_self, edge_slot_other = [], []
    edge_color_lut = np.full(6 * 6, -1, dtype=np.int64)
    for s0, s1 in edge_pairs:
        for a, b in ((s0, s1), (s1, s0)):
            edge_slot_self.append(a)
            edge_slot_other.append(b)
            edge_color_lut[(a // 9) * 6 + (b // 9)] = a

    slot_to_color_pos = {int(s): pos for pos, s in enumerate(NON_CENTER_SLOTS)}
    cubie_to_color_tokens = np.full((20 * 24, 3), -1, dtype=np.int64)
    for k, (s0, s1, s2) in enumerate(corner_triples):
        p0, p1, p2 = slot_to_color_pos[s0], slot_to_color_pos[s1], slot_to_color_pos[s2]
        for cid, (t0, t1, t2) in enumerate(corner_triples):
            t_cyc = (t0, t1, t2)
            for ori in range(3):
                idx = k * 24 + (cid * 3 + ori)
                cubie_to_color_tokens[idx, 0] = p0 * 6 + (t_cyc[ori] // 9)
                cubie_to_color_tokens[idx, 1] = p1 * 6 + (t_cyc[(ori + 1) % 3] // 9)
                cubie_to_color_tokens[idx, 2] = p2 * 6 + (t_cyc[(ori + 2) % 3] // 9)
    for e, (s0, s1) in enumerate(edge_pairs):
        p0, p1 = slot_to_color_pos[s0], slot_to_color_pos[s1]
        for eid, (t0, t1) in enumerate(edge_pairs):
            t_pair = (t0, t1)
            for ori in range(2):
                idx = (8 + e) * 24 + (eid * 2 + ori)
                cubie_to_color_tokens[idx, 0] = p0 * 6 + (t_pair[ori] // 9)
                cubie_to_color_tokens[idx, 1] = p1 * 6 + (t_pair[1 - ori] // 9)

    return (
        corner_ref_slots,
        edge_ref_slots,
        sticker_to_corner,
        sticker_to_edge,
        np.array(corner_slot_self, dtype=np.int64),
        np.array(corner_slot_cw, dtype=np.int64),
        np.array(corner_slot_ccw, dtype=np.int64),
        corner_color_lut,
        np.array(edge_slot_self, dtype=np.int64),
        np.array(edge_slot_other, dtype=np.int64),
        edge_color_lut,
        cubie_to_color_tokens,
    )


(
    CORNER_REF_SLOTS,
    EDGE_REF_SLOTS,
    STICKER_TO_CORNER_STATE,
    STICKER_TO_EDGE_STATE,
    CORNER_SLOT_SELF,
    CORNER_SLOT_CW,
    CORNER_SLOT_CCW,
    CORNER_COLOR_LUT,
    EDGE_SLOT_SELF,
    EDGE_SLOT_OTHER,
    EDGE_COLOR_LUT,
    CUBIE_TO_COLOR_TOKENS,
) = _build_cubie_tables()


def _build_octahedral_symmetries():
    sym_perms, sym_invs, sym_moves, sym_dets = [], [], [], []
    moves_by_tuple = {tuple(MOVES[m].tolist()): m for m in range(12)}

    for axes in permutations((0, 1, 2)):
        for signs in product((-1, 1), repeat=3):
            mat = np.zeros((3, 3), dtype=np.int64)
            for row, (col, sgn) in enumerate(zip(axes, signs)):
                mat[row, col] = sgn
            perm = np.zeros(54, dtype=np.int64)
            for i in range(54):
                p2 = tuple((mat @ STICKER_POS[i]).tolist())
                n2 = tuple((mat @ STICKER_NORM[i]).tolist())
                perm[i] = _KEY_TO_IDX[(p2, n2)]
            inv = np.argsort(perm)
            m_map = np.zeros(12, dtype=np.int64)
            for m in range(12):
                m_map[m] = moves_by_tuple[tuple(perm[MOVES[m][inv]].tolist())]
            sym_perms.append(perm)
            sym_invs.append(inv)
            sym_moves.append(m_map)
            sym_dets.append(int(round(np.linalg.det(mat))))

    sym_perms_a = np.stack(sym_perms).astype(np.int64)
    sym_invs_a = np.stack(sym_invs).astype(np.int64)
    sym_moves_a = np.stack(sym_moves).astype(np.int64)
    sym_dets_a = np.array(sym_dets, dtype=np.int64)

    id54 = np.arange(54, dtype=np.int64)
    sym_identity_id = [g for g in range(48) if np.array_equal(sym_perms_a[g], id54)][0]

    top_faces = (sym_invs_a[:, 4] // 9).tolist()
    by_top_det: dict[tuple[int, int], list[int]] = {}
    for g in range(48):
        by_top_det.setdefault((top_faces[g], int(sym_dets_a[g])), []).append(g)

    bal8 = [sym_identity_id]
    for tf, d_sign in ((1, -1), (2, 1), (3, -1), (4, 1), (5, -1)):
        bal8.append(by_top_det[(tf, d_sign)][0])
    bal8.append(by_top_det[(3, 1)][0])
    bal8.append(by_top_det[(0, -1)][0])

    bal16 = list(bal8)
    for tf in range(6):
        for d_sign in (1, -1):
            for cand in by_top_det[(tf, d_sign)]:
                if cand not in bal16:
                    bal16.append(cand)
                    break
            if len(bal16) == 16:
                break
        if len(bal16) == 16:
            break

    return (
        sym_perms_a,
        sym_invs_a,
        sym_moves_a,
        sym_identity_id,
        np.array(bal8, dtype=np.int64),
        np.array(bal16, dtype=np.int64),
    )


SYM_PERM, SYM_INV, SYM_MOVE, SYM_IDENTITY_ID, BALANCED_SYM8, BALANCED_SYM16 = _build_octahedral_symmetries()


def extract_cubies_and_parity_cpu(perm: np.ndarray) -> tuple[np.ndarray, int]:
    """Extract (cubies20 int64[20], parity int in {0, 1}) on CPU for ONNX Flash inference."""
    p = np.asarray(perm, dtype=np.int64)
    corners = STICKER_TO_CORNER_STATE[p[CORNER_REF_SLOTS]]
    edges = STICKER_TO_EDGE_STATE[p[EDGE_REF_SLOTS]]
    cubies20 = np.concatenate([corners, edges], axis=0).astype(np.int64)
    cpos = corners // 3
    inv = 0
    for i in range(8):
        for j in range(i + 1, 8):
            if cpos[i] > cpos[j]:
                inv += 1
    return cubies20, (inv & 1)


def repaint_cpu(current_perm: np.ndarray, target_perm: np.ndarray) -> np.ndarray:
    """Exact group-relative repaint on CPU: rel = inv(target)[current]."""
    inv_t = np.empty(54, dtype=np.uint8)
    inv_t[np.asarray(target_perm, dtype=np.int64)] = np.arange(54, dtype=np.uint8)
    return inv_t[np.asarray(current_perm, dtype=np.int64)]


class CubeEnv:
    """Torch-native Rubik's Cube simulator supporting CPU and CUDA."""

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.moves = torch.from_numpy(MOVES).to(device=self.device, dtype=torch.long)
        self.solved_perm = torch.arange(54, device=self.device, dtype=torch.uint8)
        self.arange54 = torch.arange(54, device=self.device, dtype=torch.long)

        self.center_slots = torch.from_numpy(CENTER_SLOTS).to(device=self.device, dtype=torch.long)
        self.non_center_slots = torch.from_numpy(NON_CENTER_SLOTS).to(device=self.device, dtype=torch.long)
        self.corner_ref_slots = torch.from_numpy(CORNER_REF_SLOTS).to(device=self.device, dtype=torch.long)
        self.edge_ref_slots = torch.from_numpy(EDGE_REF_SLOTS).to(device=self.device, dtype=torch.long)
        self.sticker_to_corner = torch.from_numpy(STICKER_TO_CORNER_STATE).to(device=self.device, dtype=torch.long)
        self.sticker_to_edge = torch.from_numpy(STICKER_TO_EDGE_STATE).to(device=self.device, dtype=torch.long)

        self.corner_slot_self = torch.from_numpy(CORNER_SLOT_SELF).to(device=self.device, dtype=torch.long)
        self.corner_slot_cw = torch.from_numpy(CORNER_SLOT_CW).to(device=self.device, dtype=torch.long)
        self.corner_slot_ccw = torch.from_numpy(CORNER_SLOT_CCW).to(device=self.device, dtype=torch.long)
        self.corner_color_lut = torch.from_numpy(CORNER_COLOR_LUT).to(device=self.device, dtype=torch.uint8)
        self.edge_slot_self = torch.from_numpy(EDGE_SLOT_SELF).to(device=self.device, dtype=torch.long)
        self.edge_slot_other = torch.from_numpy(EDGE_SLOT_OTHER).to(device=self.device, dtype=torch.long)
        self.edge_color_lut = torch.from_numpy(EDGE_COLOR_LUT).to(device=self.device, dtype=torch.uint8)

        pi, pj = torch.triu_indices(8, 8, offset=1, device=self.device)
        self._parity_i = pi
        self._parity_j = pj

        self.sym_perm = torch.from_numpy(SYM_PERM).to(device=self.device, dtype=torch.uint8)
        self.sym_inv = torch.from_numpy(SYM_INV).to(device=self.device, dtype=torch.long)
        self.sym_move = torch.from_numpy(SYM_MOVE).to(device=self.device, dtype=torch.long)
        self.sym_identity_id = int(SYM_IDENTITY_ID)
        self.balanced_sym8 = torch.from_numpy(BALANCED_SYM8).to(device=self.device, dtype=torch.long)
        self.balanced_sym16 = torch.from_numpy(BALANCED_SYM16).to(device=self.device, dtype=torch.long)

        rng = np.random.default_rng(20260401)
        zob = rng.integers(0, (1 << 63) - 1, size=(54, 54), dtype=np.int64)
        self.zobrist = torch.from_numpy(zob).to(device=self.device, dtype=torch.int64)

    def solved_perms(self, batch_size: int = 1) -> torch.Tensor:
        return self.solved_perm.unsqueeze(0).expand(batch_size, 54).clone()

    def apply_moves(self, perms: torch.Tensor, move_ids: torch.Tensor) -> torch.Tensor:
        return torch.gather(perms, 1, self.moves[move_ids.long()])

    def is_solved(self, perms: torch.Tensor) -> torch.Tensor:
        return (perms == self.solved_perm).all(dim=-1)

    def invert_perms(self, perms: torch.Tensor) -> torch.Tensor:
        inv = torch.empty_like(perms)
        src = self.solved_perm.unsqueeze(0).expand(perms.shape[0], 54)
        inv.scatter_(1, perms.long(), src)
        return inv

    def repaint(self, current_perms: torch.Tensor, target_perms: torch.Tensor) -> torch.Tensor:
        return torch.gather(self.invert_perms(target_perms), 1, current_perms.long())

    def perm_to_colors(self, perms: torch.Tensor) -> torch.Tensor:
        return torch.div(perms, 9, rounding_mode="floor")

    def ensure_perms(self, states: torch.Tensor) -> torch.Tensor:
        states = states.to(device=self.device)
        if states.ndim == 1:
            states = states.unsqueeze(0)
        if states.shape[-1] != 54:
            raise ValueError(f"Expected 54-element cube state, got shape {tuple(states.shape)}.")
        return states.to(dtype=torch.uint8)

    def extract_cubies(self, perms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        corners = self.sticker_to_corner[perms[:, self.corner_ref_slots].long()]
        edges = self.sticker_to_edge[perms[:, self.edge_ref_slots].long()]
        return corners, edges

    def corner_parity(self, corner_states: torch.Tensor) -> torch.Tensor:
        corner_ids = torch.div(corner_states, 3, rounding_mode="floor")
        inversions = (corner_ids[:, self._parity_i] > corner_ids[:, self._parity_j]).sum(dim=1)
        return inversions & 1

    def extract_features(self, perms: torch.Tensor) -> dict[str, torch.Tensor]:
        corners, edges = self.extract_cubies(perms)
        parity = self.corner_parity(corners)
        colors48 = torch.div(perms[:, self.non_center_slots], 9, rounding_mode="floor").long()
        cubies20 = torch.cat([corners, edges], dim=1)
        return {"cubies20": cubies20, "colors48": colors48, "parity": parity}

    def get_sym_subset(self, num_syms: int) -> torch.Tensor:
        if num_syms <= 1:
            return torch.tensor([self.sym_identity_id], device=self.device, dtype=torch.long)
        if num_syms == 8:
            return self.balanced_sym8
        if num_syms == 16:
            return self.balanced_sym16
        if num_syms >= 48:
            return torch.arange(48, device=self.device, dtype=torch.long)
        if num_syms < 8:
            return self.balanced_sym8[:num_syms]
        if num_syms < 16:
            return self.balanced_sym16[:num_syms]
        used = set(self.balanced_sym16.tolist())
        rest = [g for g in range(48) if g not in used]
        need = num_syms - 16
        step = max(1, len(rest) // need)
        return torch.tensor(self.balanced_sym16.tolist() + rest[::step][:need], device=self.device, dtype=torch.long)

    def conjugate(self, perms: torch.Tensor, sym_ids: torch.Tensor) -> torch.Tensor:
        s_inv = torch.gather(perms, 1, self.sym_inv[sym_ids])
        return torch.gather(self.sym_perm[sym_ids], 1, s_inv.long())

    def conjugate_all(self, single_perm: torch.Tensor, num_syms: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        if single_perm.ndim == 2:
            single_perm = single_perm[0]
        sym_ids = self.get_sym_subset(num_syms)
        batch = single_perm.unsqueeze(0).expand(sym_ids.shape[0], 54)
        return self.conjugate(batch, sym_ids), sym_ids

    def hash_states(self, perms: torch.Tensor) -> torch.Tensor:
        if perms.ndim == 1:
            perms = perms.unsqueeze(0)
        return self.zobrist[self.arange54.unsqueeze(0), perms.long()].sum(dim=-1)
