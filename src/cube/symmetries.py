"""Exact 3D Rubik's Cube geometry, 20-cubie bijection, colors<->perm LUT, and 48 O_h symmetries.

All tables are derived programmatically from exact integer 3D coordinates of the 54 stickers
and cross-checked against `src.cube.moves.MOVES` at import time so any geometry mismatch
fails fast immediately.
"""

from itertools import permutations, product
import numpy as np
from src.cube.moves import MOVES, MOVE_NAMES


# Face index -> outward unit normal (x=R, y=U, z=F)
FACE_NORMALS = (
    (0, 1, 0),   # 0: U
    (1, 0, 0),   # 1: R
    (0, 0, 1),   # 2: F
    (0, -1, 0),  # 3: D
    (-1, 0, 0),  # 4: L
    (0, 0, -1),  # 5: B
)


def _sticker_coords():
    """Return (cubie_pos[54], face_normal[54]) in exact integer coordinates."""
    pos_list = []
    norm_list = []
    for f in range(6):
        n = FACE_NORMALS[f]
        for r in range(3):
            for c in range(3):
                u = c - 1  # left -> right
                v = r - 1  # top -> bottom
                if f == 0:    # U
                    p = (u, 1, v)
                elif f == 1:  # R
                    p = (1, -v, -u)
                elif f == 2:  # F
                    p = (u, -v, 1)
                elif f == 3:  # D
                    p = (u, -1, -v)
                elif f == 4:  # L
                    p = (-1, -v, u)
                else:         # B
                    p = (-u, -v, -1)
                pos_list.append(p)
                norm_list.append(n)
    return pos_list, norm_list


STICKER_POS, STICKER_NORM = _sticker_coords()
_KEY_TO_IDX = {(STICKER_POS[i], STICKER_NORM[i]): i for i in range(54)}

# Center slots (fixed under all outer-face quarter turns)
CENTER_SLOTS = np.array([4, 13, 22, 31, 40, 49], dtype=np.int64)
NON_CENTER_SLOTS = np.array([i for i in range(54) if i not in set(CENTER_SLOTS)], dtype=np.int64)


def _build_cubie_tables():
    """Derive 8 corner triples (CW order) and 12 edge pairs + exact bijection LUTs."""
    by_cubie = {}
    for idx in range(54):
        by_cubie.setdefault(STICKER_POS[idx], []).append(idx)

    # 8 corners: sort each corner's 3 stickers so [0] is U/D sticker, then CW looking from outside
    corner_triples = []
    for cpos, slots in sorted(by_cubie.items()):
        if len(slots) != 3:
            continue
        # Primary sticker is on U (face 0) or D (face 3)
        primary = [s for s in slots if (s // 9) in (0, 3)][0]
        others = [s for s in slots if s != primary]
        # Check clockwise ordering looking from outside along +cpos:
        # (n_primary x n_b) . cpos < 0 means primary -> b -> c is clockwise from outside
        v0 = np.array(STICKER_NORM[primary])
        v1 = np.array(STICKER_NORM[others[0]])
        cvec = np.array(cpos)
        if np.dot(np.cross(v0, v1), cvec) < 0:
            triple = (primary, others[0], others[1])
        else:
            triple = (primary, others[1], others[0])
        corner_triples.append(triple)
    assert len(corner_triples) == 8

    # 12 edges: primary sticker is U/D if present, otherwise F/B
    edge_pairs = []
    for cpos, slots in sorted(by_cubie.items()):
        if len(slots) != 2:
            continue
        ud = [s for s in slots if (s // 9) in (0, 3)]
        if ud:
            primary = ud[0]
        else:
            primary = [s for s in slots if (s // 9) in (2, 5)][0]
        other = [s for s in slots if s != primary][0]
        edge_pairs.append((primary, other))
    assert len(edge_pairs) == 12

    # Reference slot indices (length 8 and length 12)
    corner_ref_slots = np.array([t[0] for t in corner_triples], dtype=np.int64)
    edge_ref_slots = np.array([p[0] for p in edge_pairs], dtype=np.int64)

    # Map every original sticker ID (0..53) -> corner state (0..23) or edge state (0..23)
    sticker_to_corner_state = np.full(54, -1, dtype=np.int64)
    for cid, (s0, s1, s2) in enumerate(corner_triples):
        sticker_to_corner_state[s0] = cid * 3 + 0
        sticker_to_corner_state[s1] = cid * 3 + 1
        sticker_to_corner_state[s2] = cid * 3 + 2

    sticker_to_edge_state = np.full(54, -1, dtype=np.int64)
    for eid, (s0, s1) in enumerate(edge_pairs):
        sticker_to_edge_state[s0] = eid * 2 + 0
        sticker_to_edge_state[s1] = eid * 2 + 1

    # Colors -> exact sticker ID LUTs (for converting raw 0..5 color arrays into 0..53 permutations)
    # Corner facelet table: for each of the 24 corner slots, store its (self, cw, ccw) slot indices
    corner_slot_self = []
    corner_slot_cw = []
    corner_slot_ccw = []
    corner_color_lut = np.full(6 * 6 * 6, -1, dtype=np.int64)
    for s0, s1, s2 in corner_triples:
        cyc = (s0, s1, s2)
        for k in range(3):
            a, b, c = cyc[k], cyc[(k + 1) % 3], cyc[(k + 2) % 3]
            corner_slot_self.append(a)
            corner_slot_cw.append(b)
            corner_slot_ccw.append(c)
            code = (a // 9) * 36 + (b // 9) * 6 + (c // 9)
            corner_color_lut[code] = a

    edge_slot_self = []
    edge_slot_other = []
    edge_color_lut = np.full(6 * 6, -1, dtype=np.int64)
    for s0, s1 in edge_pairs:
        for a, b in ((s0, s1), (s1, s0)):
            edge_slot_self.append(a)
            edge_slot_other.append(b)
            code = (a // 9) * 6 + (b // 9)
            edge_color_lut[code] = a

    # Exact algebraic folding table: each of 480 (slot, cubie_state) tokens uniquely
    # determines the 3 corner (or 2 edge) non-center (color_pos * 6 + color) tokens!
    slot_to_color_pos = {int(s): pos for pos, s in enumerate(NON_CENTER_SLOTS)}
    cubie_to_color_tokens = np.full((20 * 24, 3), -1, dtype=np.int64)
    for k, (s0, s1, s2) in enumerate(corner_triples):
        p0, p1, p2 = slot_to_color_pos[s0], slot_to_color_pos[s1], slot_to_color_pos[s2]
        for cid, (t0, t1, t2) in enumerate(corner_triples):
            t_cyc = (t0, t1, t2)
            for ori in range(3):
                c0 = t_cyc[ori] // 9
                c1 = t_cyc[(ori + 1) % 3] // 9
                c2 = t_cyc[(ori + 2) % 3] // 9
                idx = k * 24 + (cid * 3 + ori)
                cubie_to_color_tokens[idx, 0] = p0 * 6 + c0
                cubie_to_color_tokens[idx, 1] = p1 * 6 + c1
                cubie_to_color_tokens[idx, 2] = p2 * 6 + c2
    for e, (s0, s1) in enumerate(edge_pairs):
        p0, p1 = slot_to_color_pos[s0], slot_to_color_pos[s1]
        for eid, (t0, t1) in enumerate(edge_pairs):
            t_pair = (t0, t1)
            for ori in range(2):
                c0 = t_pair[ori] // 9
                c1 = t_pair[1 - ori] // 9
                idx = (8 + e) * 24 + (eid * 2 + ori)
                cubie_to_color_tokens[idx, 0] = p0 * 6 + c0
                cubie_to_color_tokens[idx, 1] = p1 * 6 + c1

    return (
        corner_ref_slots,
        edge_ref_slots,
        sticker_to_corner_state,
        sticker_to_edge_state,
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
    """Derive all 48 exact 3D octahedral symmetries (O_h) and their move conjugations.

    For each symmetry g in O_h (3x3 signed permutation matrix):
      - SYM_PERM[g] maps sticker index i -> j where g(pos_i, norm_i) = (pos_j, norm_j)
      - Conjugating a cube state s by g is: s_conj = SYM_PERM[g][s[SYM_INV[g]]]
      - Conjugating a move m by g gives exact move m' = SYM_MOVE[g, m] such that:
            conj_g(s * m) == conj_g(s) * m'
    """
    sym_perms = []
    sym_invs = []
    sym_moves = []
    sym_dets = []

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

            # Verify every move m conjugates cleanly into an exact move m' in MOVES:
            # conj_g(e * m) = perm[m[inv]]  => must equal MOVES[m']
            m_map = np.zeros(12, dtype=np.int64)
            for m in range(12):
                conj_m = tuple(perm[MOVES[m][inv]].tolist())
                assert conj_m in moves_by_tuple, f"Symmetry conjugation failed for {MOVE_NAMES[m]}"
                m_map[m] = moves_by_tuple[conj_m]

            sym_perms.append(perm)
            sym_invs.append(inv)
            sym_moves.append(m_map)
            sym_dets.append(int(round(np.linalg.det(mat))))

    sym_perms = np.stack(sym_perms).astype(np.int64)   # (48, 54)
    sym_invs = np.stack(sym_invs).astype(np.int64)     # (48, 54)
    sym_moves = np.stack(sym_moves).astype(np.int64)   # (48, 12)
    sym_moves_inv = np.argsort(sym_moves, axis=1).astype(np.int64)  # (48, 12)
    sym_dets = np.array(sym_dets, dtype=np.int64)      # (48,) in {-1, +1}
    assert sym_perms.shape == (48, 54)

    # Identify true identity symmetry (+I, perm == 0..53; note sym 0 is -I inversion!)
    id54 = np.arange(54, dtype=np.int64)
    id_matches = [g for g in range(48) if np.array_equal(sym_perms[g], id54)]
    assert len(id_matches) == 1
    sym_identity_id = id_matches[0]

    # Build balanced O_h subsets (starting with true identity, covering all 6 top faces + both chiralities)
    # top_face[g] = which original face lands on U (center index 4)
    top_faces = (sym_invs[:, 4] // 9).tolist()
    by_top_det: dict[tuple[int, int], list[int]] = {}
    for g in range(48):
        by_top_det.setdefault((top_faces[g], int(sym_dets[g])), []).append(g)

    # 8 balanced views: true identity first, all 6 distinct top faces covered, 4 det=+1 and 4 det=-1
    bal8 = [sym_identity_id]  # (top=0, det=+1)
    # Pick remaining 5 top faces alternating det=-1 and det=+1 so totals reach 3 rot + 3 refl
    for tf, d_sign in ((1, -1), (2, 1), (3, -1), (4, 1), (5, -1)):
        bal8.append(by_top_det[(tf, d_sign)][0])
    # Add 2 more distinct orientations (one det=+1 on top=3/D, one det=-1 on top=0/U) -> 4 rot + 4 refl
    bal8.append(by_top_det[(3, 1)][0])
    bal8.append(by_top_det[(0, -1)][0])
    assert len(set(bal8)) == 8

    # 16 balanced views: extends bal8 to 8 det=+1 and 8 det=-1 covering all 6 top faces cleanly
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
    assert len(set(bal16)) == 16

    return (
        sym_perms,
        sym_invs,
        sym_moves,
        sym_moves_inv,
        sym_dets,
        sym_identity_id,
        np.array(bal8, dtype=np.int64),
        np.array(bal16, dtype=np.int64),
    )


(
    SYM_PERM,
    SYM_INV,
    SYM_MOVE,
    SYM_MOVE_INV,
    SYM_DET,
    SYM_IDENTITY_ID,
    BALANCED_SYM8,
    BALANCED_SYM16,
) = _build_octahedral_symmetries()


def _build_canonical_qtm_fsa():
    """Build 25-state canonical QTM finite-state automaton forbidding redundant move paths.

    States:
      - 0..11:  previous move was m (single turn)
      - 12..23: previous two moves were m, m (double turn -> ban third m)
      - 24:     start state (all 12 moves allowed)

    Forbids:
      1. Immediate inverse (m -> m ^ 1)
      2. Triple same turn (m, m -> m, since m^3 = m')
      3. Non-canonical opposite-face order: after D/L/B (faces 3,4,5), ban U/R/F (faces 0,1,2)
         (since U D == D U, banning U after D kills both duplicate pairs and U D U' collapses).
    """
    valid_mask = np.ones((25, 12), dtype=bool)
    next_state = np.zeros((25, 12), dtype=np.int64)

    for s in range(25):
        for m in range(12):
            if s == 24:
                next_state[s, m] = m
                continue
            prev_m = s % 12
            is_double = s >= 12
            prev_face = prev_m // 2
            cur_face = m // 2

            # Rule 1: ban immediate inverse
            if m == (prev_m ^ 1):
                valid_mask[s, m] = False
            # Rule 2: ban triple turn (U U U == U')
            if is_double and m == prev_m:
                valid_mask[s, m] = False
            # Rule 3: canonical opposite-face order (U before D, R before L, F before B)
            if prev_face >= 3 and cur_face == (prev_face - 3):
                valid_mask[s, m] = False

            # Next FSA state if move m is taken
            if m == prev_m:
                next_state[s, m] = 12 + m
            else:
                next_state[s, m] = m

    # Precompute padded valid-move table + counts for O(1) uniform GPU sampling
    valid_counts = valid_mask.sum(axis=1).astype(np.int64)  # (25,)
    valid_moves = np.zeros((25, 12), dtype=np.int64)
    for s in range(25):
        ms = np.where(valid_mask[s])[0]
        valid_moves[s, : len(ms)] = ms

    return valid_mask, next_state, valid_moves, valid_counts


FSA_VALID_MASK, FSA_NEXT_STATE, FSA_VALID_MOVES, FSA_VALID_COUNTS = _build_canonical_qtm_fsa()
