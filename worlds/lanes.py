"""Lane world (E8): our own simple lane-crossing world. 7-wide lanes that wrap around; a 3-row window.

Lane types: grass (tiles grass/tree), road (road/car), water (water/log).
Rules, applied in this order each step:
  1. Player moves: up = forward one lane (the window scrolls, a new random lane appears on top),
     left/right = one column (clipped to 0..6), stay. A tree on the target tile blocks the move.
  2. World moves: every car shifts 1 right, every log shifts 1 left (wrap). A player on a log rides it
     1 left; riding off the left edge = DEAD.
  3. Player on a car or on water (no log) = DEAD. Episode ends.
Tokens: tiles 0..5, columns 6..12, ALIVE 13, DEAD 14, actions 15..18 (up, left, right, stay), BOS 19, PAD 20.
State = [col, status, row0 x7, row1 x7, row2 x7] (row0 = player's lane). 23 tokens.
Sequence: BOS, state0, then per step [action, state]. STEPS steps, PAD after death.
col comes first, so the model must compute "where do I land, what is there" before it writes status.
The ROME key sits at the col token (it predicts status).
"""
import os
import numpy as np

W, STEPS = 7, 6
GRASS, TREE, ROAD, CAR, WATER, LOG = range(6)
C0, ALIVE, DEAD, A0, BOS, PAD, VOCAB = 6, 13, 14, 15, 19, 20, 21
UP, LEFT, RIGHT, STAY = range(4)
SLEN = 2 + 3 * W                    # 23 tokens per state
TILE_NAMES = ["grass", "tree", "road", "car", "water", "log"]


def new_lane(rng):
    kind = rng.choice(3, p=[0.3, 0.35, 0.35])
    if kind == 0:
        return np.where(rng.random(W) < 0.25, TREE, GRASS)
    if kind == 1:
        return np.where(rng.random(W) < 0.3, CAR, ROAD)
    lane = np.where(rng.random(W) < 0.45, LOG, WATER)
    if (lane == LOG).sum() == 0:
        lane[rng.integers(W)] = LOG
    return lane


def step(rows, col, action, rng):
    """rows: list of 3 lanes (row0 = player's). Returns (rows, col, alive)."""
    rows = [r.copy() for r in rows]
    if action == UP:
        if rows[1][col] != TREE:
            rows = rows[1:] + [new_lane(rng)]
    elif action in (LEFT, RIGHT):
        c = min(W - 1, max(0, col + (-1 if action == LEFT else 1)))
        if rows[0][c] != TREE:
            col = c
    on_log = rows[0][col] == LOG
    for i, r in enumerate(rows):
        if (r == CAR).any() or (r == ROAD).all():
            rows[i] = np.roll(r, 1)
        elif (r == LOG).any():
            rows[i] = np.roll(r, -1)
    if on_log:
        col -= 1
        if col < 0:
            return rows, 0, False
    t = rows[0][col]
    return rows, col, t not in (CAR, WATER)


def tokens(rows, col, alive):
    return [C0 + col, ALIVE if alive else DEAD] + [int(t) for r in rows for t in r]


def start(rng):
    g = np.where(rng.random(W) < 0.25, TREE, GRASS)
    col = int(rng.integers(W))
    g[col] = GRASS
    return [g, new_lane(rng), new_lane(rng)], col


def episodes(n, seed):
    rng = np.random.default_rng(seed)
    out = np.full((n, 1 + SLEN + STEPS * (1 + SLEN)), PAD, dtype=np.int64)
    for i in range(n):
        rows, col = start(rng)
        seq = [BOS] + tokens(rows, col, True)
        for _ in range(STEPS):
            a = int(rng.choice(4, p=[0.5, 0.2, 0.2, 0.1]))
            rows, col, alive = step(rows, col, a, rng)
            seq += [A0 + a] + tokens(rows, col, alive)
            if not alive:
                break
        out[i, :len(seq)] = seq
    return out


def decode_states(seq):
    """-> list of (rows, col, alive) and list of actions, until PAD."""
    states, acts = [], []
    j = 1
    while j + SLEN <= len(seq) and seq[j] != PAD:
        s = seq[j: j + SLEN]
        states.append(([np.array(s[2 + k * W: 2 + (k + 1) * W]) for k in range(3)], s[0] - C0, s[1] == ALIVE))
        j += SLEN
        if j < len(seq) and seq[j] != PAD:
            acts.append(seq[j] - A0); j += 1
        else:
            break
    return states, acts


if __name__ == "__main__":
    os.makedirs("data/lanes", exist_ok=True)
    tr, va = episodes(80_000, 1), episodes(2_000, 2)
    np.save("data/lanes/train.npy", tr); np.save("data/lanes/val.npy", va)
    n_steps = ((tr[:, 1 + SLEN::1 + SLEN] >= A0) & (tr[:, 1 + SLEN::1 + SLEN] < BOS)).sum()
    dead = (tr == DEAD).sum()
    # causes of death: tile under the player in the final state
    causes = {"car": 0, "water": 0, "off_edge": 0}
    for s in tr[:5000]:
        st, _ = decode_states(s.tolist())
        rows, col, alive = st[-1]
        if not alive:
            t = rows[0][col]
            causes["car" if t == CAR else "water" if t == WATER else "off_edge"] += 1
    print(f"train {tr.shape}, steps {n_steps}, deaths {dead} ({dead / len(tr):.0%} of episodes)")
    print("death causes (first 5000 episodes):", causes)
