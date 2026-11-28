"""Gridworld: one FIXED 10x10 maze. An agent takes random actions; walls and the border block moves.

Because the maze never changes, the walls must be stored in the model's weights (like facts in GPT-2).
Tokens: cell 0..99 (cell = row*10 + col), actions 100..103 (U, D, L, R), BOS 104.
Sequence: BOS, p0, a0, p1, a1, ..., p31   (64 tokens).
"""
import json, os
from collections import deque
import numpy as np

N = 10
N_WALLS = 20
ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}  # U D L R
A0, BOS, VOCAB = 100, 104, 105
STEPS = 31


def make_maze(seed=0):
    """Random walls, retried until every free cell is reachable from every other."""
    rng = np.random.default_rng(seed)
    while True:
        walls = set(rng.choice(N * N, N_WALLS, replace=False).tolist())
        free = [c for c in range(N * N) if c not in walls]
        seen, q = {free[0]}, deque([free[0]])
        while q:
            c = q.popleft()
            for a in ACTIONS:
                d = step(c, a, walls)
                if d not in seen:
                    seen.add(d); q.append(d)
        if len(seen) == len(free):
            return sorted(walls)


def step(cell, action, walls):
    r, c = divmod(cell, N)
    dr, dc = ACTIONS[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < N and 0 <= nc < N) or nr * N + nc in walls:
        return cell  # blocked: stay put
    return nr * N + nc


def episodes(n, walls, seed):
    rng = np.random.default_rng(seed)
    free = np.array([c for c in range(N * N) if c not in walls])
    out = np.empty((n, 2 + 2 * STEPS), dtype=np.int64)
    for i in range(n):
        p = int(rng.choice(free))
        seq = [BOS, p]
        for a in rng.integers(0, 4, STEPS):
            p = step(p, int(a), walls)
            seq += [A0 + int(a), p]
        out[i] = seq
    return out


if __name__ == "__main__":
    os.makedirs("data/grid", exist_ok=True)
    walls = make_maze(0)
    ws = set(walls)
    json.dump({"N": N, "walls": walls}, open("data/grid/maze.json", "w"))
    np.save("data/grid/train.npy", episodes(50_000, ws, 1))
    np.save("data/grid/val.npy", episodes(2_000, ws, 2))
    inner = [w for w in walls if 0 < w // N < N - 1 and 0 < w % N < N - 1]
    free = [c for c in range(N * N) if c not in ws]
    blocked = sum(step(c, a, ws) == c for c in free for a in ACTIONS)
    print(f"walls {len(walls)} (inner, not on the edge: {len(inner)}), free cells {len(free)}")
    print(f"transitions (free cell x action): {4 * len(free)}, of which blocked: {blocked}")
    print("maze (# wall, . free):")
    for r in range(N):
        print("  " + "".join("#" if r * N + c in ws else "." for c in range(N)))
