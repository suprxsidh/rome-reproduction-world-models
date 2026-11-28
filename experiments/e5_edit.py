"""E5: ROME edits on the world models. Every layer is swept. Each edit is undone before the next.

python experiments/e5_edit.py results/ckpt/grid_complex_s0.pt

Same method as rome/rome_full.py, minus the KL "essence" term (no "{subject} is a" prompt exists here),
with one change found in E4: the key is read at the token that
PREDICTS the next state (grid: the action token; ball: the x' token), not at the state token.
  key k*  = c_proj input at that token, averaged over the fit contexts (different histories)
  v*      = MLP output + delta, delta fitted by Adam: NLL(target) + 0.5*|delta|^2/|v0|^2, |delta| <= 4|v0|
  insert  = W += (delta / (k_p . u)) u^T,  u = C^-1 k* / |C^-1 k*|,  C = key second moment on val data

Edit kinds
  grid remove: one inner wall w, edited from ONE approach (cell c, action a). Target: next cell = w.
  grid add:    one free cell f becomes a wall, edited from ONE approach. Target: stay in place.
               (control: "remove" makes the agent stand on a cell it never stood on; "add" does not)
  ball flip:   one mid-air state. Target: y' = y + vy + 1 (gravity pulls UP for this state).
Metrics (argmax, plain context unless said)
  efficacy       edited case gives the target. eff_hist: on held-out histories.
  generalisation grid: other approaches into the same cell follow the new rule.
                 ball: other mid-air states now go up (a global law should move everywhere).
  specificity    grid: all other (cell, action) pairs keep the old answer.
                 ball: x' and vx' stay right; other states keep normal gravity.
  coherence      grid: 50-step dreams vs the new maze (unedited model vs same maze for reference).
                 ball: 10-step dream from the edited state vs the flipped-gravity simulator.
  probe          grid: does the E4 "blocked" probe still say blocked after the edit? (suppress vs overwrite)
"""
import copy, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/worlds"); sys.path.insert(0, f"{ROOT}/experiments")
from dream_eval import load, rollout_grid, rollout_ball, truth_grid, truth_ball  # noqa: E402
from e4_trace import forward  # noqa: E402
import gridworld as GW, ball as BW  # noqa: E402

torch.set_num_threads(4)
HP = dict(steps=200, lr=0.05, wd=0.5, clamp=4.0, stop_nll=0.05, n_fit=10, n_test=10,
          ft_steps=100, ft_lr=5e-4, ft_stop=0.03, ftl_eps_frac=0.006, n_prefix=0)
# n_prefix (ball, ROME): extra fit contexts = state s after a random prefix from another episode.
# Paper analogue: ~20 random text prefixes before the subject. Never overlaps the paraphrase test set.
# FT/FT+L as paper App. E.1: c_proj only, lr 5e-4, stop 0.03, the single edit prompt.
# eps: paper uses 5e-4 on GPT-2 XL; GPT-2 small c_proj std is 0.088, so 5e-4/0.088 = 0.006 x std(W).


def pad(ctxs):
    T = max(len(c) for c in ctxs)
    return torch.tensor([c + [0] * (T - len(c)) for c in ctxs]), torch.tensor([len(c) - 1 for c in ctxs])


def keys_and_out(m, layer, idx, pos):
    cap = {}
    h = m.blocks[layer].mlp.c_proj.register_forward_hook(lambda mod, i, o: cap.update(k=i[0], v=o))
    with torch.no_grad():
        m(idx)
    h.remove()
    r = torch.arange(len(idx))
    return cap["k"][r, pos], cap["v"][r, pos]


def covariance(m, layer, va):
    C, n = 0, 0
    for chunk in torch.from_numpy(va[:, :-1]).split(250):
        cap = {}
        h = m.blocks[layer].mlp.c_proj.register_forward_hook(lambda mod, i, o: cap.update(k=i[0]))
        with torch.no_grad():
            m(chunk)
        h.remove()
        k = cap["k"].reshape(-1, cap["k"].shape[-1]).double()
        C, n = C + k.T @ k, n + len(k)
    C = C / n
    return torch.linalg.inv(C + 1e-4 * C.diagonal().mean() * torch.eye(len(C), dtype=C.dtype)).float()


def rome(m, layer, fit_ctxs, target, C_inv):
    """Edits m in place. fit_ctxs[0] is the plain context. Returns (final nll, delta norm ratio)."""
    idx, pos = pad(fit_ctxs)
    ks, vs = keys_and_out(m, layer, idx, pos)
    k_star, k_p, v0 = ks.mean(0), ks[0], vs[0]
    delta = torch.zeros_like(v0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=HP["lr"])
    r = torch.arange(len(idx))
    tgt = torch.full((len(idx),), target)

    def add(mod, i, o):
        o = o.clone(); o[r, pos] = o[r, pos] + delta; return o
    h = m.blocks[layer].mlp.c_proj.register_forward_hook(add)
    for _ in range(HP["steps"]):
        nll = F.cross_entropy(m(idx)[r, pos], tgt)
        loss = nll + HP["wd"] * delta.norm() / v0.norm() ** 2   # official ROME form
        if nll.item() < HP["stop_nll"]:
            break
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            mx = HP["clamp"] * v0.norm()
            if delta.norm() > mx:
                delta.mul_(mx / delta.norm())
    h.remove()
    u = C_inv @ k_star
    u = u / u.norm()
    with torch.no_grad():
        m.blocks[layer].mlp.c_proj.weight.add_(torch.outer(delta.detach() / (k_p @ u), u))
    return nll.item(), (delta.norm() / v0.norm()).item()


METHOD = "rome"
FT_ALL = False   # E8 type-FT sets True: fine-tune on every fit context


def ft(m, layer, fit_ctxs, target, eps_frac=None):
    """Paper baselines. FT: fine-tune ONE layer's MLP (c_fc + c_proj) on the edit contexts.
    FT+L: same, but every weight may move at most eps = eps_frac * std(W) (an L-inf limit, as in the paper)."""
    idx, pos = pad(fit_ctxs if FT_ALL else fit_ctxs[:1])   # paper: the edit prompt only; FT_ALL (E8 type-FT): all
    r = torch.arange(len(idx)); tgt = torch.full((len(idx),), target)
    mlp = m.blocks[layer].mlp
    ps = [mlp.c_proj.weight]
    w0 = [p.detach().clone() for p in ps]
    eps = [eps_frac * p.std().item() for p in ps] if eps_frac else None
    for p in ps:
        p.requires_grad_(True)
    opt = torch.optim.Adam(ps, lr=HP["ft_lr"])
    for _ in range(HP["ft_steps"]):
        nll = F.cross_entropy(m(idx)[r, pos], tgt)
        if nll.item() < HP["ft_stop"]:
            break
        opt.zero_grad(); nll.backward(); opt.step()
        if eps:
            with torch.no_grad():
                for p, p0, e in zip(ps, w0, eps):
                    p.copy_(p0 + (p - p0).clamp(-e, e))
    for p in ps:
        p.requires_grad_(False)
    change = sum((p - p0).norm() ** 2 for p, p0 in zip(ps, w0)) ** 0.5 / sum(p0.norm() ** 2 for p0 in w0) ** 0.5
    return nll.item(), change.item()


def edit(m, layer, fit_ctxs, target, C_inv):
    if METHOD == "rome":
        return rome(m, layer, fit_ctxs, target, C_inv)
    return ft(m, layer, fit_ctxs, target, HP["ftl_eps_frac"] if METHOD == "ftl" else None)


@torch.no_grad()
def probs(m, ctxs):
    idx, pos = pad(ctxs)
    return m(idx)[torch.arange(len(idx)), pos].softmax(-1)


def paper_scores(P, new, old):
    """Paper scoring: success = P(new) > P(old) (score S), magnitude = mean P(new) - P(old) (M).
    P [n, vocab]; new, old: int or [n] tensors. Returns (S, M)."""
    r = torch.arange(len(P))
    pn, po = P[r, new], P[r, old]
    return float((pn > po).float().mean()), float((pn - po).mean())


@torch.no_grad()
def predict(m, ctxs):
    idx, pos = pad(ctxs)
    return m(idx)[torch.arange(len(idx)), pos].argmax(-1)


# ---------------------------------------------------------------- grid
def grid_histories(va, c, a, rng):
    out = []
    for row in va:
        for i in range(3, len(row) - 2, 2):   # i=1 would equal the plain context [BOS, c, a]
            if row[i] == c and row[i + 1] == GW.A0 + a:
                out.append(row[: i + 2].tolist()); break
    rng.shuffle(out)
    return out


def approaches(cell, walls):
    """(c, a) pairs whose move lands on `cell` if it were free."""
    out = []
    r, cc = divmod(cell, GW.N)
    for a, (dr, dc) in GW.ACTIONS.items():
        pr, pc = r - dr, cc - dc
        if 0 <= pr < GW.N and 0 <= pc < GW.N and pr * GW.N + pc not in walls:
            out.append((pr * GW.N + pc, a))
    return out


def run_grid(m, name, va, probes):
    walls = set(json.load(open(f"{ROOT}/data/grid/maze.json"))["walls"])
    rng = np.random.default_rng(0)
    free = sorted(c for c in range(GW.N * GW.N) if c not in walls)
    inner = [w for w in sorted(walls) if len(approaches(w, walls)) >= 2]
    add_cells = [int(f) for f in rng.choice([f for f in free if len(approaches(f, walls)) >= 3], len(inner), replace=False)]
    jobs = [("remove", w) for w in inner] + [("add", f) for f in add_cells]
    pairs = [(c, a) for c in free for a in range(4)]
    plain = [[GW.BOS, c, GW.A0 + a] for c, a in pairs]
    L = m.cfg["n_layer"]
    covs = {l: covariance(m, l, va) for l in range(L)}
    d_rng = np.random.default_rng(1)
    d_actions = torch.tensor(d_rng.integers(0, 4, (100, 50)))
    rows = []
    for kind, cell in jobs:
        new_walls = walls - {cell} if kind == "remove" else walls | {cell}
        appr = approaches(cell, walls)
        c, a = appr[0]
        target = cell if kind == "remove" else c
        hist = grid_histories(va, c, a, rng)
        fit, test = [[GW.BOS, c, GW.A0 + a]] + hist[: HP["n_fit"]], hist[HP["n_fit"]: HP["n_fit"] + HP["n_test"]]
        new_truth = torch.tensor([GW.step(c2, a2, new_walls) for c2, a2 in pairs])
        old_truth = torch.tensor([GW.step(c2, a2, walls) for c2, a2 in pairs])
        changed = new_truth != old_truth
        e_i = pairs.index((c, a))
        others = torch.tensor([pairs.index(p) for p in appr[1:]])
        spec_mask = ~changed.clone(); spec_mask[e_i] = False
        new_free = [f for f in free if f not in new_walls] + ([cell] if kind == "remove" else [])
        starts = torch.tensor(d_rng.choice([f for f in new_free if f != cell], 100))
        truth = truth_grid(starts, d_actions, new_walls)
        base_dream = (rollout_grid(m, starts, d_actions, "cpu") == truth).cumprod(1)[:, -1].float().mean().item()
        for layer in range(L):
            me = copy.deepcopy(m)
            nll, dn = edit(me, layer, fit, target, covs[layer])
            pred = predict(me, plain)
            Pp = probs(me, plain)
            old = int(old_truth[e_i])
            es, em = paper_scores(Pp[e_i:e_i + 1], target, old)
            ps, pm = paper_scores(probs(me, test), target, old) if test else (None, None)
            si = (spec_mask & (old_truth != target)).nonzero()[:, 0]  # drop neighbours whose answer IS the target   # neighbours: their true answer must beat the edit's new answer
            ns, nm = paper_scores(Pp[si], old_truth[si], target)
            row = {"kind": kind, "ES": es, "EM": em, "PS": ps, "PM": pm, "NS": ns, "NM": nm, "cell": cell, "edit": [c, a], "layer": layer, "fit_nll": round(nll, 4),
                   "delta_ratio": round(dn, 3),
                   "efficacy": int(pred[e_i] == target),
                   "eff_hist": float((predict(me, test) == target).float().mean()) if test else None,
                   "generalisation": float((pred[others] == new_truth[others]).float().mean()),
                   "specificity": float((pred[spec_mask] == old_truth[spec_mask]).float().mean()),
                   "dream50": (rollout_grid(me, starts, d_actions, "cpu") == truth).cumprod(1)[:, -1].float().mean().item(),
                   "dream50_unedited": base_dream}
            if kind == "remove":   # suppress vs overwrite: probe "blocked" at layers >= edit layer
                _, st = forward(me, torch.tensor([[GW.BOS, c, GW.A0 + a]]), cache=True)
                pr = {}
                for l2 in range(layer, L):
                    w = probes[("blocked", l2)]
                    x = (st[("resid", l2)][0, 2] - w["mu"]) / w["sd"]
                    pr[l2] = round(float((w["W"] @ x + w["b"]).softmax(-1)[1]), 3)
                row["probe_p_blocked"] = pr
            rows.append(row)
        print(kind, cell, "layers:", " ".join(f"L{r['layer']} eff{r['efficacy']} gen{r['generalisation']:.2f} "
                                              f"spec{r['specificity']:.3f}" for r in rows[-L:]), flush=True)
    return rows


# ---------------------------------------------------------------- ball
def run_ball(m, name, va):
    rng = np.random.default_rng(0)
    mid = []
    for i in range(len(va)):
        for k in range(3, BW.STATES - 1):   # k >= 3: room for 2+ paraphrase histories
            s = BW.decode(va[i])[k]
            x, y, vx, vy = s
            if 0 <= y + vy - 1 <= BW.W - 1 and 0 <= y + vy + 1 <= BW.W - 1 and abs(vy + 1) <= BW.VY_MAX:
                mid.append((i, k, s))
    pick = [mid[j] for j in rng.choice(len(mid), 230, replace=False)]
    edits, others = pick[:30], pick[30:]

    def ctx(s):
        return [BW.BOS] + BW.tokens(s) + [BW.X0 + BW.reflect(s[0] + s[2], s[2])[0]]
    o_ctx = [ctx(s) for _, _, s in others]
    up = torch.tensor([BW.Y0 + s[1] + s[3] + 1 for _, _, s in others])
    down = torch.tensor([BW.Y0 + s[1] + s[3] - 1 for _, _, s in others])
    # x' and vx' checks on full clean transitions (normal gravity)
    full = [[BW.BOS] + BW.tokens(s) + BW.tokens(BW.step(*s)) for _, _, s in others]
    fidx = torch.tensor(full)
    L = m.cfg["n_layer"]
    covs = {l: covariance(m, l, va) for l in range(L)}
    rows = []
    for i, k, s in edits:
        x, y, vx, vy = s
        target = BW.Y0 + y + vy + 1
        hist = va[i, : 1 + 4 * (k + 1) + 1].tolist()
        fit = [ctx(s), hist]
        for _ in range(HP["n_prefix"]):   # unrelated history from another episode, then state s
            o = int(rng.integers(len(va)))
            while o == i:
                o = int(rng.integers(len(va)))
            j = int(rng.integers(1, k + 1))
            fit.append([BW.BOS] + va[o, 1: 1 + 4 * j].tolist() + ctx(s)[1:])
        para = [[BW.BOS] + va[i, 1 + 4 * j: 1 + 4 * (k + 1) + 1].tolist() for j in range(1, k)]  # shorter histories, same state
        flip = truth_ball([s], 10, g=-1)[0]
        for layer in range(L):
            me = copy.deepcopy(m)
            nll, dn = edit(me, layer, fit, target, covs[layer])
            po = predict(me, o_ctx)
            with torch.no_grad():
                lg = me(fidx).argmax(-1)
            xv_ok = ((lg[:, 4] == fidx[:, 5]) & (lg[:, 6] == fidx[:, 7])).float().mean().item()
            dream = rollout_ball(me, torch.tensor([BW.tokens(s)]), 10, "cpu")[0]
            match = (dream == flip).all(-1).int()
            old = BW.Y0 + y + vy - BW.G
            es, em = paper_scores(probs(me, [ctx(s)]), target, old)
            ps, pm = paper_scores(probs(me, para), target, old)
            ns, nm = paper_scores(probs(me, o_ctx), down, up)   # other states keep normal gravity
            rows.append({"ES": es, "EM": em, "PS": ps, "PM": pm, "NS": ns, "NM": nm,
                         "state": [int(v) for v in s], "layer": layer, "fit_nll": round(nll, 4), "delta_ratio": round(dn, 3),
                         "efficacy": int(predict(me, [ctx(s)])[0] == target),
                         "paraphrase": float((predict(me, para) == target).float().mean()),
                         "generalisation": float((po == up).float().mean()),
                         "other_states_normal": float((po == down).float().mean()),
                         "x_vx_ok": xv_ok,
                         "dream_first_step_flipped": int(match[0]),
                         "dream_steps_flipped_of10": int(match.sum())})
        print("flip", s, "layers:", " ".join(f"L{r['layer']} eff{r['efficacy']} gen{r['generalisation']:.2f} "
                                             f"norm{r['other_states_normal']:.2f}" for r in rows[-L:]), flush=True)
    return rows


def summarise(rows):
    out = {}
    for r in rows:
        key = f"{r.get('kind', 'flip')}|L{r['layer']}"
        out.setdefault(key, []).append(r)
    summ = {}
    for key, rs in out.items():
        summ[key] = {"n": len(rs)}
        for f in rs[0]:
            v = [r[f] for r in rs if isinstance(r.get(f), (int, float)) and not isinstance(r.get(f), bool)]
            if f in ("layer", "cell") or not v or f == "state":
                continue
            a = np.array(v, float)
            summ[key][f] = [round(a.mean(), 4), round(1.96 * a.std(ddof=1) / np.sqrt(len(a)), 4) if len(a) > 1 else 0]
    return summ


def main():
    global METHOD
    path = sys.argv[1]
    METHOD = sys.argv[2] if len(sys.argv) > 2 else "rome"
    if METHOD == "ftl" and len(sys.argv) > 3:   # paper sweeps eps (Fig. 17); so do we
        HP["ftl_eps_frac"] = float(sys.argv[3])
    if METHOD == "rome" and len(sys.argv) > 3:   # ball: number of random-prefix fit contexts
        HP["n_prefix"] = int(sys.argv[3])
    m, s = load(path, "cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    name = os.path.basename(path)[:-3]
    va = np.load(f"{ROOT}/data/{s['world']}/val.npy")
    if s["world"] == "grid":
        rows = run_grid(m, name, va, torch.load(f"{ROOT}/results/e4/probe_{name}.pt"))
    else:
        rows = run_ball(m, name, va)
    summ = summarise(rows)
    os.makedirs(f"{ROOT}/results/e5", exist_ok=True)
    json.dump({"model": name, "hp": HP, "summary": summ, "rows": rows}, open(f"{ROOT}/results/e5/{name}_{METHOD}" + (f"{HP['ftl_eps_frac']}" if METHOD == "ftl" else "") + (f"_p{HP['n_prefix']}" if HP["n_prefix"] else "") + ".json", "w"), indent=1)
    for key, v in summ.items():
        print(key, {f: v[f][0] for f in v if f != "n"})


if __name__ == "__main__":
    main()
