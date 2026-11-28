"""Bouncing ball on a 32x32 grid under constant gravity (1 cell/step^2, pulling y down).

Each step:  vy <- vy - 1;  y <- y + vy;  x <- x + vx;  reflect off the floor/ceiling/side walls
(position mirrored back inside, velocity sign flipped). Fully deterministic given the start state.
Tokens: x 0..31, y 32..63, vx 64..70 (vx = -3..3), vy 71..95 (vy = -12..12), BOS 96.
Sequence: BOS, then 15 states x (x, y, vx, vy) = 61 tokens.
"""
import os
import numpy as np

W = 32
G = 1
VX_MAX, VY_MAX = 3, 12
X0, Y0, VX0, VY0, BOS, VOCAB = 0, 32, 64 + VX_MAX, 71 + VY_MAX, 96, 97
STATES = 15


def reflect(p, v):
    if p < 0:
        return -p, -v
    if p > W - 1:
        return 2 * (W - 1) - p, -v
    return p, v


def energy(y, vy, g=G):
    """Exactly conserved by step(): vy^2 - g*vy + 2*g*y (the discrete version of v^2/2 + g*h)."""
    return vy * vy - g * vy + 2 * g * y


def step(x, y, vx, vy, g=G):
    """Vertical: free flight vy <- vy - g, y <- y + vy. If that would leave the box, the ball
    bounces by time reversal: it stays at y and its velocity becomes g - vy. This keeps energy()
    exactly constant, so speeds never drift (a mirrored bounce gained energy over long runs)."""
    u = vy - g
    yn = y + u
    if yn < 0 or yn > W - 1:
        yn, u = y, g - vy
    x, vx = reflect(x + vx, vx)
    assert abs(u) <= VY_MAX and 0 <= yn < W, (x, yn, vx, u)
    return x, yn, vx, u


def tokens(s):
    x, y, vx, vy = s
    return [X0 + x, Y0 + y, VX0 + vx, VY0 + vy]


def episodes(n, seed):
    rng = np.random.default_rng(seed)
    out = np.empty((n, 1 + 4 * STATES), dtype=np.int64)
    for i in range(n):
        s = (int(rng.integers(0, W)), int(rng.integers(0, W)),
             int(rng.integers(-VX_MAX, VX_MAX + 1)), int(rng.integers(-3, 4)))
        for _ in range(int(rng.integers(0, 40))):  # burn-in: start anywhere along a real trajectory,
            s = step(*s)                            # so fast balls also appear as first states
        seq = [BOS]
        for _ in range(STATES):
            seq += tokens(s)
            s = step(*s)
        out[i] = seq
    return out


def decode(seq):
    body = seq[1:].reshape(-1, 4)
    return [(a - X0, b - Y0, c - VX0, d - VY0) for a, b, c, d in body]


if __name__ == "__main__":
    os.makedirs("data/ball", exist_ok=True)
    tr = episodes(50_000, 1)
    np.save("data/ball/train.npy", tr)
    np.save("data/ball/val.npy", episodes(2_000, 2))
    states = {s for row in tr[:20_000] for s in decode(row)}
    vys = [s[3] for s in states]
    print(f"distinct states in 20k train episodes: {len(states)}")
    print(f"vy range seen: {min(vys)}..{max(vys)}  (token limit +-{VY_MAX})")
