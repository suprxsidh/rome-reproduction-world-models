"""E4 step 1: causal tracing on the world models (same idea as E1 on GPT-2).

python experiments/e4_trace.py results/ckpt/grid_simple_s0.pt

1. Clean run: the model predicts the next state.
2. Corrupt run: add noise (3x the embedding std) to the CURRENT-state tokens. The prediction breaks.
3. Repair run: copy ONE clean hidden piece (resid / mlp / attn output, one layer, one position)
   into the corrupt run. If P(right answer) comes back, that piece carries the rule.

Grid case:  BOS, cell, action  -> next cell.   Corrupt the cell token (position 1).
Ball case:  BOS, x, y, vx, vy, x' -> y'.       Corrupt the state tokens (positions 1-4).
            y' = y + vy - 1 in free flight, so y' is where gravity shows.

Artifact control (the GPT-2 layer-0 worry): "resid" repair at layer -1 means the clean
embedding itself. If that repairs as much as the layer-0 MLP, layer 0 is just re-sending
token identity, not storing the rule.
"""
import json, os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/worlds"); sys.path.insert(0, f"{ROOT}/experiments")
from dream_eval import load  # noqa: E402
import gridworld as GW, ball as BW  # noqa: E402

torch.set_num_threads(4)
N_NOISE, NOISE_MULT = 10, 3.0


@torch.no_grad()
def forward(m, idx, noise=None, cpos=None, patch=None, cache=False):
    """Manual forward. noise [B, len(cpos), d] is added to the embeddings at positions cpos.
    patch = (kind, layer, pos, clean_tensor[B, d]). Returns logits (and clean cache)."""
    x = m.wte(idx) + m.wpe(torch.arange(idx.shape[1]))
    if noise is not None:
        x[:, cpos] += noise
    store = {}
    if cache:
        store[("resid", -1)] = x.clone()
    if patch and patch[0] == "resid" and patch[1] == -1:
        x[:, patch[2]] = patch[3]
    for l, b in enumerate(m.blocks):
        a = b.attn(b.ln1(x))
        if patch and patch[:2] == ("attn", l):
            a[:, patch[2]] = patch[3]
        x = x + a
        h = b.mlp(b.ln2(x))
        if patch and patch[:2] == ("mlp", l):
            h[:, patch[2]] = patch[3]
        x = x + h
        if patch and patch[:2] == ("resid", l):
            x[:, patch[2]] = patch[3]
        if cache:
            store[("attn", l)], store[("mlp", l)], store[("resid", l)] = a.clone(), h.clone(), x.clone()
    logits = m.head(m.ln_f(x))
    return (logits, store) if cache else logits


def grid_cases(walls):
    rows = []
    inner = set(walls)
    for c in range(GW.N * GW.N):
        if c in inner:
            continue
        for a in range(4):
            nxt = GW.step(c, a, walls)
            r, cc = divmod(c, GW.N)
            dr, dc = GW.ACTIONS[a]
            onboard = 0 <= r + dr < GW.N and 0 <= cc + dc < GW.N
            group = "free move" if nxt != c else ("wall block" if onboard else "border block")
            rows.append(([GW.BOS, c, GW.A0 + a], nxt, group))
    return rows, [1], 2       # cases, corrupt positions, answer position (logits index)


def ball_cases(n=400, seed=0):
    va = np.load(f"{ROOT}/data/ball/val.npy")
    rng = np.random.default_rng(seed)
    rows = []
    for i in rng.choice(len(va), n, replace=False):
        k = int(rng.integers(0, BW.STATES - 1))
        s = va[i, 1 + 4 * k: 5 + 4 * k].tolist()
        s2 = va[i, 5 + 4 * k: 9 + 4 * k].tolist()
        y, vy, y2 = s[1] - BW.Y0, s[3] - BW.VY0, s2[1] - BW.Y0
        group = "free flight" if y2 == y + vy - BW.G else "bounce"
        rows.append(([BW.BOS] + s + [s2[0]], s2[1], group))
    return rows, [1, 2, 3, 4], 5


def main():
    path = sys.argv[1]
    m, s = load(path, "cpu")
    name = os.path.basename(path)[:-3]
    if s["world"] == "grid":
        walls = json.load(open(f"{ROOT}/data/grid/maze.json"))["walls"]
        cases, cpos, apos = grid_cases(walls)
    else:
        cases, cpos, apos = ball_cases()
    idx = torch.tensor([c[0] for c in cases])
    ans = torch.tensor([c[1] for c in cases])
    groups = np.array([c[2] for c in cases])
    B, T = idx.shape
    d, L = m.cfg["d"], m.cfg["n_layer"]

    clean_logits, clean = forward(m, idx, cache=True)
    p_clean = clean_logits[:, apos].softmax(-1)[torch.arange(B), ans]
    ok = (clean_logits[:, apos].argmax(-1) == ans).numpy()

    std = m.wte.weight.std().item()
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(N_NOISE, B, len(cpos), d, generator=g) * NOISE_MULT * std
    idx_r = idx.repeat(N_NOISE, 1)
    noise_r = noise.reshape(N_NOISE * B, len(cpos), d)

    def p_of(patch=None):
        if patch is not None:
            patch = (patch[0], patch[1], patch[2], clean[(patch[0], patch[1])][:, patch[2]].repeat(N_NOISE, 1))
        lg = forward(m, idx_r, noise_r, cpos, patch)
        p = lg[:, apos].softmax(-1)[torch.arange(N_NOISE * B), ans.repeat(N_NOISE)]
        return p.view(N_NOISE, B).mean(0)

    p_corrupt = p_of()
    res = {"model": name, "n_cases": B, "clean_correct": float(ok.mean()), "positions": list(range(apos + 1)),
           "groups": {}, "grid": {}}
    keys = [("resid", -1, t) for t in range(apos + 1)]
    keys += [(k, l, t) for k in ("resid", "mlp", "attn") for l in range(L) for t in range(apos + 1)]
    restored = {key: p_of(key) for key in keys}

    for grp in sorted(set(groups)) + ["all"]:
        sel = ok & ((groups == grp) if grp != "all" else True)
        sel = torch.from_numpy(sel)
        pc, pk = p_clean[sel].mean().item(), p_corrupt[sel].mean().item()
        res["groups"][grp] = {"n": int(sel.sum()), "p_clean": round(pc, 4), "p_corrupt": round(pk, 4)}
        res["grid"][grp] = {f"{k}|{l}|{t}": round(v[sel].mean().item(), 4) for (k, l, t), v in restored.items()}

    os.makedirs(f"{ROOT}/results/e4", exist_ok=True)
    json.dump(res, open(f"{ROOT}/results/e4/trace_{name}.json", "w"), indent=1)
    # short text summary: best repair per kind, per group
    for grp, info in res["groups"].items():
        print(f"{name} [{grp}] n={info['n']} clean {info['p_clean']:.3f} corrupt {info['p_corrupt']:.3f}")
        grid = res["grid"][grp]
        for kind in ("resid", "mlp", "attn"):
            best = sorted(((v, k) for k, v in grid.items() if k.startswith(kind + "|")), reverse=True)[:3]
            print("   ", kind, "  ".join(f"L{k.split('|')[1]}@pos{k.split('|')[2]}={v:.3f}" for v, k in best))
    print(f"clean correct: {ok.mean():.3f}")


if __name__ == "__main__":
    main()
