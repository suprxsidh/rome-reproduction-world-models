"""Dreamed rollouts: the model runs on its OWN predictions, compared step by step with the simulator.

python experiments/dream_eval.py results/ckpt/grid_simple_s0.pt [--steps 50 --n 500 --gif]

Context handling: the models were trained on short episodes (grid 31 moves, ball 15 states).
When the context is full, it restarts as BOS + the current state. Both worlds are Markov
(the next state depends only on the current state, and the action), so nothing is lost.
Reusable: rollout_grid / rollout_ball take any model, so edited models are tested the same way.
"""
import argparse, json, os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/worlds")
from models.gpt import GPT  # noqa: E402
import gridworld as GW, ball as BW  # noqa: E402


def load(path, dev):
    s = torch.load(path, map_location=dev)
    m = GPT(**s["cfg"]).to(dev).eval()
    m.load_state_dict(s["model"])
    return m, s


@torch.no_grad()
def next_tokens(model, ctx):
    return model(ctx)[:, -1].argmax(-1)


@torch.no_grad()
def rollout_grid(model, starts, actions, dev):
    """starts [n] cells, actions [n, steps]. Returns predicted cells [n, steps]."""
    n, steps = actions.shape
    T = model.cfg["block_size"]
    ctx = torch.stack([torch.full((n,), GW.BOS), torch.as_tensor(starts)], 1).to(dev)
    out = []
    for k in range(steps):
        ctx = torch.cat([ctx, (GW.A0 + actions[:, k]).to(dev)[:, None]], 1)
        if ctx.shape[1] > T:
            ctx = torch.stack([torch.full((n,), GW.BOS, device=dev), ctx[:, -2], ctx[:, -1]], 1)
        p = next_tokens(model, ctx)
        out.append(p)
        ctx = torch.cat([ctx, p[:, None]], 1)
    return torch.stack(out, 1).cpu()


@torch.no_grad()
def rollout_ball(model, starts, steps, dev):
    """starts [n, 4] token ids of the first state. Returns predicted token ids [n, steps, 4]."""
    n = starts.shape[0]
    T = model.cfg["block_size"]
    ctx = torch.cat([torch.full((n, 1), BW.BOS), starts], 1).to(dev)
    out = []
    for k in range(steps):
        if ctx.shape[1] + 4 > T + 1:
            ctx = torch.cat([torch.full((n, 1), BW.BOS, device=dev), ctx[:, -4:]], 1)
        st = []
        for _ in range(4):
            p = next_tokens(model, ctx)
            st.append(p)
            ctx = torch.cat([ctx, p[:, None]], 1)
        out.append(torch.stack(st, 1))
    return torch.stack(out, 1).cpu()


def truth_grid(starts, actions, walls):
    res = []
    for s, acts in zip(starts.tolist(), actions.tolist()):
        row = []
        for a in acts:
            s = GW.step(s, a, walls); row.append(s)
        res.append(row)
    return torch.tensor(res)


def truth_ball(starts_state, steps, g=BW.G):
    res = []
    for s in starts_state:
        row = []
        for _ in range(steps):
            s = BW.step(*s, g=g); row.append(BW.tokens(s))
        res.append(row)
    return torch.tensor(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--gif", action="store_true")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, s = load(a.ckpt, dev)
    rng = np.random.default_rng(123)
    name = os.path.basename(a.ckpt)[:-3]
    if s["world"] == "grid":
        walls = set(json.load(open(f"{ROOT}/data/grid/maze.json"))["walls"])
        free = [c for c in range(GW.N * GW.N) if c not in walls]
        starts = torch.tensor(rng.choice(free, a.n))
        actions = torch.tensor(rng.integers(0, 4, (a.n, a.steps)))
        pred, true = rollout_grid(model, starts, actions, dev), truth_grid(starts, actions, walls)
        ok = pred == true
    else:
        st = [(int(rng.integers(0, 32)), int(rng.integers(0, 32)), int(rng.integers(-3, 4)), int(rng.integers(-3, 4)))
              for _ in range(a.n)]
        starts = torch.tensor([BW.tokens(x) for x in st])
        pred, true = rollout_ball(model, starts, a.steps, dev), truth_ball(st, a.steps)
        ok = (pred == true).all(-1)
    alive = ok.cumprod(1).float().mean(0)  # fraction of rollouts with NO error up to step k
    res = {"model": name, "n": a.n, "steps": a.steps, "step_acc": ok.float().mean().item(),
           "no_error_at": {k: round(alive[k - 1].item(), 4) for k in (10, 25, 50) if k <= a.steps}}
    print(json.dumps(res))
    os.makedirs(f"{ROOT}/results/dreams", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/dreams/{name}.json", "w"))
    if a.gif:
        sys.path.insert(0, f"{ROOT}/worlds")
        import render
        if s["world"] == "grid":
            seq = [GW.BOS, int(starts[0])]
            for k in range(a.steps):
                seq += [GW.A0 + int(actions[0, k]), int(pred[0, k])]
            render.grid_gif(np.array(seq), walls, f"{ROOT}/results/gifs/{name}_dream.gif", "dream")
        else:
            states = [BW.decode(np.array([0] + [int(t) for t in row]))[0] for row in pred[0]]
            render.ball_gif(states, f"{ROOT}/results/gifs/{name}_dream.gif", "dream")


if __name__ == "__main__":
    main()
