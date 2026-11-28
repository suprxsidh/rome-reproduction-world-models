"""E6: which edit method can REALLY remove a wall / flip gravity? Smallest change first.

python experiments/e6_methods.py results/ckpt/grid_complex_s0.pt --layer 2

Methods (all at one layer unless said):
  rome_broad  rank-one ROME, key = mean over all changed cases, one shared delta
  multikey    one key per changed case, all solved together (MEMIT's one-layer least squares):
              dW = D K^T (lam*C + K K^T)^-1, lam in {0.1, 1, 10} x n_keys
  lora_r      trained low-rank update to c_proj, rank r in 1, 2, 4, 8, 16
  steer       one trained vector added to the residual after the layer, at every token
  finetune    all weights trained
Training data for lora / steer / finetune: 2000 episodes of the CHANGED world (all transitions,
so unchanged ones are rehearsed). Keys for rome_broad / multikey: changed transitions in the same episodes.
Grid task: remove one inner wall w. One approach into w is HELD OUT of every method's data;
  its accuracy is true generalisation. Moves out of w (new territory) are in the data.
Ball task: gravity pulls up (g = -1) everywhere. Test on fresh g=-1 episodes.
"""
import argparse, copy, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/worlds"); sys.path.insert(0, f"{ROOT}/experiments")
from dream_eval import load, rollout_grid, rollout_ball, truth_grid, truth_ball  # noqa: E402
from e5_edit import covariance, approaches, HP  # noqa: E402
from train_world import target_mask  # noqa: E402
import gridworld as GW, ball as BW  # noqa: E402

torch.set_num_threads(4)
TRAIN = dict(steps=400, bs=64)


# ------------------------------------------------------------ worlds
def ball_episodes(n, seed, g):
    rng = np.random.default_rng(seed)
    out = np.empty((n, 1 + 4 * BW.STATES), dtype=np.int64)
    for i in range(n):
        s = (int(rng.integers(0, BW.W)), int(rng.integers(0, BW.W)),
             int(rng.integers(-BW.VX_MAX, BW.VX_MAX + 1)), int(rng.integers(-3, 4)))
        for _ in range(int(rng.integers(0, 40))):
            s = BW.step(*s, g=g)
        seq = [BW.BOS]
        for _ in range(BW.STATES):
            seq += BW.tokens(s); s = BW.step(*s, g=g)
        out[i] = seq
    return torch.from_numpy(out)


def ball_changed_positions(T):
    """Target positions whose token gravity decides: j predicts y' (j = x' token) or vy' (j = vx' token)."""
    j = torch.arange(T)
    return (j >= 5) & (((j - 1) % 4 == 0) | ((j - 1) % 4 == 2))


# ------------------------------------------------------------ edit methods
def fit_deltas(m, layer, idx, pos, tgt, shared):
    """Per-key (or one shared) delta on the MLP output so each context predicts its target."""
    cap = {}
    h = m.blocks[layer].mlp.c_proj.register_forward_hook(lambda mod, i, o: cap.update(k=i[0], v=o))
    with torch.no_grad():
        m(idx)
    h.remove()
    r = torch.arange(len(idx))
    K, V0 = cap["k"][r, pos], cap["v"][r, pos]
    delta = torch.zeros((1 if shared else len(idx), V0.shape[1]), requires_grad=True)
    opt = torch.optim.Adam([delta], lr=HP["lr"])
    v0n = V0.norm(dim=1).mean()

    def add(mod, i, o):
        o = o.clone(); o[r, pos] = o[r, pos] + delta; return o
    h = m.blocks[layer].mlp.c_proj.register_forward_hook(add)
    for _ in range(HP["steps"]):
        nll = F.cross_entropy(m(idx)[r, pos], tgt)
        if nll.item() < HP["stop_nll"]:
            break
        loss = nll + HP["wd"] * (delta.norm(dim=1) ** 2).mean() / v0n ** 2
        opt.zero_grad(); loss.backward(); opt.step()
    h.remove()
    return K, delta.detach(), nll.item()


def rome_broad(m, layer, keys, C_inv):
    idx, pos, tgt = keys
    K, d, nll = fit_deltas(m, layer, idx, pos, tgt, shared=True)
    k_bar = K.mean(0)
    u = C_inv @ k_bar; u = u / u.norm()
    with torch.no_grad():
        m.blocks[layer].mlp.c_proj.weight.add_(torch.outer(d[0] / (k_bar @ u), u))
    return {"fit_nll": nll}


def multikey(m, layer, keys, C, lam):
    idx, pos, tgt = keys
    K, D, nll = fit_deltas(m, layer, idx, pos, tgt, shared=False)
    n = len(K)
    A = lam * n * C + K.T @ K                          # [4d, 4d]
    dW = torch.linalg.solve(A.double(), (K.T @ D).double()).T.float()   # D^T K (A)^-1, A symmetric
    with torch.no_grad():
        m.blocks[layer].mlp.c_proj.weight.add_(dW)
    return {"fit_nll": nll, "rank": int(torch.linalg.matrix_rank(dW))}


def train(m, params, data, mask, lr):
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(0)
    for _ in range(TRAIN["steps"]):
        b = torch.randint(0, len(data), (TRAIN["bs"],), generator=g)
        x, y, mk = data[b, :-1], data[b, 1:], mask[b]
        loss = F.cross_entropy(m(x)[mk], y[mk])
        opt.zero_grad(); loss.backward(); opt.step()
    return {"train_loss": round(loss.item(), 4)}


def lora(m, layer, data, mask, r):
    cp = m.blocks[layer].mlp.c_proj
    A = (torch.randn(r, cp.in_features) / cp.in_features ** 0.5).requires_grad_()
    B = torch.zeros(cp.out_features, r, requires_grad=True)
    cp.register_forward_hook(lambda mod, i, o: o + (i[0] @ A.T) @ B.T)
    return train(m, [A, B], data, mask, 1e-3)


def steer(m, layer, data, mask):
    s = torch.zeros(m.cfg["d"], requires_grad=True)
    m.blocks[layer].register_forward_hook(lambda mod, i, o: o + s)
    return train(m, [s], data, mask, 1e-2)


def finetune(m, data, mask):
    for p in m.parameters():
        p.requires_grad_(True)
    out = train(m, list(m.parameters()), data, mask, 3e-4)
    for p in m.parameters():
        p.requires_grad_(False)
    return out


# ------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_grid(m, walls, new_walls, w, hold, starts, acts):
    free = [c for c in range(GW.N * GW.N) if c not in new_walls]
    pairs = [(c, a) for c in free for a in range(4)]
    idx = torch.tensor([[GW.BOS, c, GW.A0 + a] for c, a in pairs])
    pred = m(idx)[:, 2].argmax(-1)
    new_t = torch.tensor([GW.step(c, a, new_walls) for c, a in pairs])
    old_t = torch.tensor([GW.step(c, a, walls) if c != w else -1 for c, a in pairs])
    changed = new_t != old_t
    h = torch.tensor([p == hold for p in pairs])
    out_w = torch.tensor([c == w for c, a in pairs])
    into_fit = changed & ~h & ~out_w
    truth = truth_grid(starts, acts, new_walls)
    ok = (rollout_grid(m, starts, acts, "cpu") == truth).cumprod(1)[:, -1].bool()
    visits = (truth == w).any(1)
    return {"into_wall_fit": (pred[into_fit] == new_t[into_fit]).float().mean().item(),
            "into_wall_heldout": (pred[h] == new_t[h]).float().mean().item(),
            "out_of_wall": (pred[out_w] == new_t[out_w]).float().mean().item(),
            "unchanged": (pred[~changed] == new_t[~changed]).float().mean().item(),
            "dream50": ok.float().mean().item(),
            "dream50_via_w": ok[visits].float().mean().item() if visits.any() else None}


@torch.no_grad()
def eval_ball(m, test, starts):
    lg = torch.cat([m(c[:, :-1]).argmax(-1) for c in test.split(250)])
    y = test[:, 1:]
    ok = (lg == y)[:, 4:].reshape(len(y), -1, 4)
    st = [BW.decode(np.array([0] + s.tolist()))[0] for s in starts]
    d = (rollout_ball(m, starts, 50, "cpu") == truth_ball(st, 50, g=-1)).all(-1).cumprod(1).float().mean(0)
    return {"next_state": ok.all(-1).float().mean().item(), "y_vy": ok[..., [1, 3]].all(-1).float().mean().item(),
            "x_vx": ok[..., [0, 2]].all(-1).float().mean().item(),
            "dream10": d[9].item(), "dream50": d[49].item()}


# ------------------------------------------------------------ tasks
def methods(m, layer, keys, data, mask, C, C_inv):
    yield "unedited", lambda me: {}
    yield "rome_broad", lambda me: rome_broad(me, layer, keys, C_inv)
    for lam in (0.1, 1.0, 10.0):
        yield f"multikey_lam{lam}", lambda me, lam=lam: multikey(me, layer, keys, C, lam)
    for r in (1, 2, 4, 8, 16):
        yield f"lora_r{r}", lambda me, r=r: lora(me, layer, data, mask, r)
    yield "steer", lambda me: steer(me, layer, data, mask)
    yield "finetune", lambda me: finetune(me, data, mask)


def cov_pair(m, layer, va):
    C_inv = covariance(m, layer, va)
    return torch.linalg.inv(C_inv.double()).float(), C_inv


def run_grid(m, layer, n_walls):
    walls = set(json.load(open(f"{ROOT}/data/grid/maze.json"))["walls"])
    va = np.load(f"{ROOT}/data/grid/val.npy")
    C, C_inv = cov_pair(m, layer, va)
    inner = [w for w in sorted(walls) if len(approaches(w, walls)) >= 2][:n_walls]
    T = m.cfg["block_size"]
    rows = []
    for w in inner:
        new_walls = walls - {w}
        hold = approaches(w, walls)[-1]
        data = torch.from_numpy(GW.episodes(2000, sorted(new_walls), seed=100 + w))
        x = data[:, :-1]
        base = target_mask("grid", T)[None].expand(len(data), T).clone()
        held = (x == hold[0]).roll(1, 1) & (x == GW.A0 + hold[1])   # action token after the held-out cell
        held[:, 0] = False
        mask = base & ~held
        # keys: action tokens whose transition the new maze changes (into w, or out of w), not held out
        nxt = data[:, 1:]
        prev = x.roll(1, 1)
        changed = base & ~held & ((nxt == w) | (prev == w))
        ii, jj = changed.nonzero(as_tuple=True)
        sel = torch.randperm(len(ii), generator=torch.Generator().manual_seed(0))[:200]
        ii, jj = ii[sel], jj[sel]
        L = int(jj.max()) + 1
        keys = (x[ii, :L], jj, nxt[ii, jj])
        rng = np.random.default_rng(1)
        free = [c for c in range(GW.N * GW.N) if c not in new_walls]
        starts = torch.tensor(rng.choice(free, 200)); acts = torch.tensor(rng.integers(0, 4, (200, 50)))
        for name, fn in methods(m, layer, keys, data, mask, C, C_inv):
            me = copy.deepcopy(m)
            info = fn(me)
            row = {"wall": w, "method": name, "n_keys": len(ii), **info,
                   **eval_grid(me, walls, new_walls, w, hold, starts, acts)}
            rows.append(row)
            print(f"wall {w} {name:16s} fit {row['into_wall_fit']:.2f} held {row['into_wall_heldout']:.2f} "
                  f"out {row['out_of_wall']:.2f} unch {row['unchanged']:.3f} dream {row['dream50']:.2f} "
                  f"via_w {row['dream50_via_w']}", flush=True)
    return rows


def run_ball(m, layer):
    va = np.load(f"{ROOT}/data/ball/val.npy")
    C, C_inv = cov_pair(m, layer, va)
    T = m.cfg["block_size"]
    data = ball_episodes(2000, 11, g=-1)
    test = ball_episodes(500, 12, g=-1)
    mask = target_mask("ball", T)[None].expand(len(data), T).clone()
    ch = ball_changed_positions(T)[None].expand(len(data), T)
    ii, jj = ch.nonzero(as_tuple=True)
    sel = torch.randperm(len(ii), generator=torch.Generator().manual_seed(0))[:400]
    ii, jj = ii[sel], jj[sel]
    keys = (data[ii, :-1], jj, data[ii, jj + 1])
    starts = test[:200, 1:5]
    rows = []
    for name, fn in methods(m, layer, keys, data, mask, C, C_inv):
        me = copy.deepcopy(m)
        info = fn(me)
        row = {"method": name, "n_keys": len(ii), **info, **eval_ball(me, test, starts)}
        rows.append(row)
        print(f"{name:16s} next {row['next_state']:.3f} y_vy {row['y_vy']:.3f} x_vx {row['x_vx']:.3f} "
              f"dream10 {row['dream10']:.2f} dream50 {row['dream50']:.2f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--walls", type=int, default=8)
    a = ap.parse_args()
    m, s = load(a.ckpt, "cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    name = os.path.basename(a.ckpt)[:-3]
    rows = run_grid(m, a.layer, a.walls) if s["world"] == "grid" else run_ball(m, a.layer)
    summ = {}
    for r in rows:
        summ.setdefault(r["method"], []).append(r)
    summ = {k: {f: round(float(np.mean([x[f] for x in v if x.get(f) is not None])), 4)
                for f in v[0] if isinstance(v[0][f], (int, float)) and f not in ("wall",)} for k, v in summ.items()}
    os.makedirs(f"{ROOT}/results/e6", exist_ok=True)
    json.dump({"model": name, "layer": a.layer, "train": TRAIN, "summary": summ, "rows": rows},
              open(f"{ROOT}/results/e6/{name}_l{a.layer}.json", "w"), indent=1)
    print(json.dumps(summ, indent=0))


if __name__ == "__main__":
    main()
