import numpy as np 
from src.cube.moves import MOVES, INVERSE_MOVE

SOLVED = np.repeat(np.arange(6),9)

def solved_state(batch_size = 1):
    return np.tile(SOLVED, (batch_size, 1))


def apply_moves(states, move_ids):
    perms = MOVES[move_ids] 
    return np.take_along_axis(states, perms, axis = 1)

def is_solved(states):
    return (states == SOLVED).all(axis = 1) 

def scramble(batch_size, depth):
    states = solved_state(batch_size)
    history = np.zeros((batch_size, depth), dtype = np.int64)
    prev = None 
    for step in range (depth):
        if prev is None:
            moves = np.random.randint(0,12, size=batch_size)
        else:
            forbidden = INVERSE_MOVE[prev]
            moves = np.random.randint(0, 11, size=batch_size)
            moves = np.where(moves >= forbidden, moves + 1, moves)
    
        states = apply_moves(states, moves)
        history[:, step] = moves 
        prev = moves 

    return states, history