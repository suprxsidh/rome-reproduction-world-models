"""E4 step 2: linear probes. A probe is a tiny linear classifier that reads one fact out of
the hidden state at one layer. The layer where accuracy jumps is where the model computes the fact.

python experiments/e4_probe.py results/ckpt/grid_simple_s0.pt

Probes are read at the position that PREDICTS the next state, where the rule must be applied:
  grid: the action token.  Label "blocked" (the move fails).  The action embedding alone
        cannot know this (it needs cell + action), so layer -1 (embedding) should be near chance.
  ball: the x' token (it predicts y').  Labels "next vy" = y' - y (19 classes), and "bounce".
Layer -1 = embedding, layer l = residual stream after block l. Train/test split by episode.
Probe weights are saved for E5 ("does the probe still see the old rule after an edit?").
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/worlds"); sys.path.insert(0, f"{ROOT}/experiments")
from dream_eval import load  # noqa: E402
from e4_trace import forward  # noqa: E402
import gridworld as GW, ball as BW  # noqa: E402

torch.set_num_threads(4)


def grid_data():
    va = np.load(f"{ROOT}/data/grid/val.npy")
    walls = set(json.load(open(f"{ROOT}/data/grid/maze.json"))["walls"])
    pos = np.arange(2, va.shape[1] - 1, 2)                  # action tokens
    blocked = va[:, pos + 1] == va[:, pos - 1]
    # inner-wall block vs border block, for a finer label
    r, c = np.divmod(va[:, pos - 1], GW.N)
    dr = np.select([va[:, pos] - GW.A0 == k for k in range(4)], [-1, 1, 0, 0])
    dc = np.select([va[:, pos] - GW.A0 == k for k in range(4)], [0, 0, -1, 1])
    onboard = (r + dr >= 0) & (r + dr < GW.N) & (c + dc >= 0) & (c + dc < GW.N)
    return va, pos, {"blocked": blocked.astype(int), "wall_block": (blocked & onboard).astype(int)}


def ball_data():
    va = np.load(f"{ROOT}/data/ball/val.npy")
    pos = 1 + 4 * np.arange(1, BW.STATES)                   # x' tokens (predict y')
    y_prev, y_next, vy_prev = va[:, pos - 3] - BW.Y0, va[:, pos + 1] - BW.Y0, va[:, pos - 1] - BW.VY0
    nvy = y_next - y_prev
    bounce = nvy != vy_prev - BW.G
    # control: cur_vy is the speed BEFORE gravity. next_vy = cur_vy - 1 outside bounces, a pure
    # relabel, so if cur_vy reads out as well, the next_vy probe only shows vy was copied here.
    return va, pos, {"next_vy": (nvy + BW.VY_MAX).astype(int), "cur_vy": (vy_prev + BW.VY_MAX).astype(int),
                     "bounce": bounce.astype(int)}


def fit_probe(Xtr, ytr, Xte, yte, n_cls, steps=400):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    lin = torch.nn.Linear(Xtr.shape[1], n_cls)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(steps):
        loss = F.cross_entropy(lin(Xtr), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        acc = (lin(Xte).argmax(-1) == yte).float().mean().item()
    return acc, {"W": lin.weight.detach(), "b": lin.bias.detach(), "mu": mu, "sd": sd}


def main():
    path = sys.argv[1]
    m, s = load(path, "cpu")
    name = os.path.basename(path)[:-3]
    va, pos, labels = grid_data() if s["world"] == "grid" else ball_data()
    feats = {}
    for chunk in np.array_split(np.arange(len(va)), 8):
        _, st = forward(m, torch.from_numpy(va[chunk, :-1]), cache=True)
        for l in range(-1, m.cfg["n_layer"]):
            feats.setdefault(l, []).append(st[("resid", l)][:, pos])
    n_ep = len(va); split = int(0.8 * n_ep)
    res = {"model": name, "probes": {}}
    saved = {}
    for lab, y in labels.items():
        y = torch.from_numpy(y)
        n_cls = int(y.max()) + 1
        ytr, yte = y[:split].reshape(-1), y[split:].reshape(-1)
        majority = (yte == torch.bincount(ytr, minlength=n_cls).argmax()).float().mean().item()
        row = {"majority": round(majority, 4)}
        for l, f in feats.items():
            X = torch.cat(f)
            Xtr, Xte = X[:split].reshape(-1, X.shape[-1]), X[split:].reshape(-1, X.shape[-1])
            acc, w = fit_probe(Xtr, ytr, Xte, yte, n_cls)
            row[str(l)] = round(acc, 4)
            saved[(lab, l)] = w
        res["probes"][lab] = row
        print(f"{name} {lab:10s} majority {majority:.3f} | " +
              "  ".join(f"L{l}={row[str(l)]:.3f}" for l in feats))
    os.makedirs(f"{ROOT}/results/e4", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/e4/probe_{name}.json", "w"), indent=1)
    torch.save(saved, f"{ROOT}/results/e4/probe_{name}.pt")


if __name__ == "__main__":
    main()
