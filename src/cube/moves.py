import numpy as np

def make_move(face_start, strips):
    matrix = np.arange(9).reshape(3, 3)
    clockwise = np.rot90(matrix, k = -1)

    perm = np.arange(54)
    perm[face_start : face_start + 9] = face_start + clockwise.flatten()
    for i in range(4):
        perm[strips[(i+1) % 4]] = strips[i]
    
    return perm

U = make_move(0,  [[18, 19, 20], [36, 37, 38], [45, 46, 47], [9, 10, 11]])   # F -> L -> B -> R
R = make_move(9,  [[20, 23, 26], [2, 5, 8],    [51, 48, 45], [29, 32, 35]])  # F -> U -> B(rev) -> D
F = make_move(18, [[6, 7, 8],    [9, 12, 15],  [29, 28, 27], [44, 41, 38]])  # U -> R -> D(rev) -> L(rev)
D = make_move(27, [[24, 25, 26], [15, 16, 17], [51, 52, 53], [42, 43, 44]])  # F -> R -> B -> L
L = make_move(36, [[0, 3, 6],    [18, 21, 24], [27, 30, 33], [53, 50, 47]])  # U -> F -> D -> B(rev)
B = make_move(45, [[2, 1, 0],    [36, 39, 42], [33, 34, 35], [17, 14, 11]])  # U(rev) -> L -> D -> R(rev)


def invert_move(perm):
    return perm[perm[perm]]


MOVE_NAMES = ["U", "U'", "R", "R'", "F", "F'", "D", "D'", "L", "L'", "B", "B'"]

MOVES = np.stack([
    U, invert_move(U),
    R, invert_move(R),
    F, invert_move(F),
    D, invert_move(D),
    L, invert_move(L),
    B, invert_move(B),
]).astype(np.int64)

INVERSE_MOVE = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10], dtype=np.int64)
