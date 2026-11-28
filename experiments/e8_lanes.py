"""E8: lane world. Causal tracing + ROME/FT edit "water kills" -> "water is safe".

python experiments/e8_lanes.py results/ckpt/lanes_complex_s0.pt [trace|rome|ft]

Case = one transition: [BOS, state_t (23), action, col'] -> status (ALIVE/DEAD), read at the col' token.
Subject token = the tile token in state_t that ends up under the player (the paper's "subject").
Tracing (paper style): noise on the subject token only; restore one piece (resid/mlp/attn, one layer)
at the subject, action or col' position. Groups: water death, car death, log landing, ground landing.
All scoring uses real episode histories: a bare mid-game state at position 1 is out of distribution
(training always starts on grass); the unedited model misjudged ~20% of water deaths that way.
Edit: one water-death case, target ALIVE (old DEAD). Key at col'. Fit = its episode history + 20
random-prefix contexts (state_t after another episode's steps).
  ES  edit prompt (its own episode history)
  PS  same transition after 10 NEW random prefixes (paper paraphrase)
  GS  OTHER water deaths (other states/columns/layouts), own histories, now ALIVE > DEAD. Type-level carry-over.
  NS  car deaths stay DEAD, safe landings stay ALIVE (200 other transitions, own histories)
"""
import copy, json, os, sys
import numpy as np
import torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f"{ROOT}/worlds"); sys.path.insert(0, f"{ROOT}/experiments")
from dream_eval import load  # noqa: E402
import e5_edit as E  # noqa: E402
import lanes as LW  # noqa: E402

torch.set_num_threads(4)
N_NOISE, NOISE_MULT = 10, 3.0
GROUPS = ["water death", "car death", "log landing", "ground landing"]


def transitions(va):
    """All transitions in val: dict(ep, j0 = index of state_t start, plain ctx, hist ctx, group, subj pos)."""
    out = []
    for e, seq in enumerate(va.tolist()):
        j = 1
        while j + 2 * LW.SLEN + 1 <= len(seq) and seq[j + LW.SLEN] != LW.PAD:
            st, a = seq[j: j + LW.SLEN], seq[j + LW.SLEN] - LW.A0
            nxt = seq[j + LW.SLEN + 1: j + 2 * LW.SLEN + 1]
            col0, col1, alive = st[0] - LW.C0, nxt[0] - LW.C0, nxt[1] == LW.ALIVE
            rows = [st[2 + k * LW.W: 2 + (k + 1) * LW.W] for k in range(3)]
            nrow0 = nxt[2: 2 + LW.W]
            t = nrow0[col1]
            # which lane did the player end in (before scroll): moved up iff new row0 == old row1 after shift
            r = 1 if (a == LW.UP and rows[1][col0] != LW.TREE) else 0
            lane = rows[r]
            src = (col1 - 1) % LW.W if LW.CAR in lane or all(x == LW.ROAD for x in lane) else \
                  (col1 + 1) % LW.W if LW.LOG in lane else col1
            if not alive and t == LW.WATER: g = "water death"
            elif not alive and t == LW.CAR: g = "car death"
            elif alive and t == LW.LOG: g = "log landing"
            elif alive and t in (LW.GRASS, LW.ROAD): g = "ground landing"
            else: g = None                              # off-edge deaths, rare cases
            if g:
                plain = [LW.BOS] + st + [LW.A0 + a, nxt[0]]
                out.append(dict(ep=e, j=j, plain=plain, hist=seq[: j + LW.SLEN + 2], group=g,
                                subj=1 + 2 + r * LW.W + src, status=nxt[1]))
            if not alive:
                break
            j += LW.SLEN + 1
    return out


@torch.no_grad()
def fwd(m, idx, noise=None, cpos=None, patch=None, cache=False):
    """Like e4_trace.forward but positions are per row: cpos [B], patch = (kind, layer, pos[B], clean[B, d])."""
    r = torch.arange(len(idx))
    x = m.wte(idx) + m.wpe(torch.arange(idx.shape[1]))
    if noise is not None:
        x[r, cpos] += noise
    st = {}
    if cache:
        st[("resid", -1)] = x.clone()
    if patch and patch[:2] == ("resid", -1):
        x[r, patch[2]] = patch[3]
    for l, b in enumerate(m.blocks):
        a = b.attn(b.ln1(x))
        if patch and patch[:2] == ("attn", l):
            a[r, patch[2]] = patch[3]
        x = x + a
        h = b.mlp(b.ln2(x))
        if patch and patch[:2] == ("mlp", l):
            h[r, patch[2]] = patch[3]
        x = x + h
        if patch and patch[:2] == ("resid", l):
            x[r, patch[2]] = patch[3]
        if cache:
            st[("attn", l)], st[("mlp", l)], st[("resid", l)] = a.clone(), h.clone(), x.clone()
    lg = m.head(m.ln_f(x))
    return (lg, st) if cache else lg


def trace(m, name, cases):
    rng = np.random.default_rng(0)
    pick = []
    for g in GROUPS:   # first moves only: there the bare state IS the real history (in-distribution)
        cs = [c for c in cases if c["group"] == g and c["j"] == 1]
        pick += [cs[i] for i in rng.choice(len(cs), min(100, len(cs)), replace=False)]
    idx = torch.tensor([c["plain"] for c in pick])
    ans = torch.tensor([c["status"] for c in pick])
    subj = torch.tensor([c["subj"] for c in pick])
    grp = np.array([c["group"] for c in pick])
    B, T = idx.shape
    apos = T - 1
    L, d = m.cfg["n_layer"], m.cfg["d"]
    lg, clean = fwd(m, idx, cache=True)
    ok = (lg[:, apos].argmax(-1) == ans).numpy()
    std = m.wte.weight.std().item()
    noise = torch.randn(N_NOISE * B, d, generator=torch.Generator().manual_seed(0)) * NOISE_MULT * std
    idx_r, subj_r, ans_r = idx.repeat(N_NOISE, 1), subj.repeat(N_NOISE), ans.repeat(N_NOISE)
    posd = {"subject": subj, "action": torch.full((B,), T - 2), "col'": torch.full((B,), apos)}

    def p_of(kind=None, l=None, where=None):
        patch = None
        if kind:
            pv = posd[where]
            patch = (kind, l, pv.repeat(N_NOISE), clean[(kind, l)][torch.arange(B), pv].repeat(N_NOISE, 1))
        o = fwd(m, idx_r, noise, subj_r, patch)
        return o[torch.arange(N_NOISE * B), apos].softmax(-1)[torch.arange(N_NOISE * B), ans_r].view(N_NOISE, B).mean(0)

    p_clean = lg[:, apos].softmax(-1)[torch.arange(B), ans]
    p_cor = p_of()
    keys = [("resid", -1, w) for w in posd] + [(k, l, w) for k in ("resid", "mlp", "attn") for l in range(L) for w in posd]
    rest = {k: p_of(*k) for k in keys}
    res = {"model": name, "clean_correct": float(ok.mean()), "groups": {}, "grid": {}}
    for g in GROUPS + ["all"]:
        sel = torch.from_numpy(ok & ((grp == g) if g != "all" else True))
        res["groups"][g] = {"n": int(sel.sum()), "p_clean": round(p_clean[sel].mean().item(), 4),
                            "p_corrupt": round(p_cor[sel].mean().item(), 4)}
        res["grid"][g] = {f"{k}|{l}|{w}": round(v[sel].mean().item(), 4) for (k, l, w), v in rest.items()}
    json.dump(res, open(f"{ROOT}/results/e4/trace_{name}.json", "w"), indent=1)
    for g in GROUPS:
        info, gr = res["groups"][g], res["grid"][g]
        best = {k: max(((v, kk) for kk, v in gr.items() if kk.startswith(k + "|")), default=None) for k in ("mlp", "attn")}
        print(f"{name} [{g}] n={info['n']} clean {info['p_clean']:.2f} corrupt {info['p_corrupt']:.2f} "
              f"best mlp {best['mlp'][0]:.2f} @{best['mlp'][1]}  best attn {best['attn'][0]:.2f} @{best['attn'][1]}", flush=True)


def prefixed(plain, va, rng, exclude):
    o = int(rng.integers(len(va)))
    while o == exclude or va[o, 1 + LW.SLEN] == LW.PAD:
        o = int(rng.integers(len(va)))
    n = int((va[o, 1 + LW.SLEN::LW.SLEN + 1] != LW.PAD).sum())   # steps available in that episode
    j = int(rng.integers(1, max(2, n)))
    return [LW.BOS] + va[o, 1: 1 + j * (LW.SLEN + 1)].tolist() + plain[1:]


def edit_run(m, name, cases, va, method, group="water death"):
    """method: rome | ft | rometype (ROME, k* and delta fitted over 20 OTHER cases of the same group:
    the subject = the tile type, as the paper averages over contexts of one subject). Still one rank-one edit."""
    E.METHOD = "ft" if method in ("ft", "fttype") else "rome"
    E.FT_ALL = method == "fttype"   # type-FT: same 21 fit cases as type-ROME, fine-tuned on all
    rng = np.random.default_rng(0)
    water = [c for c in cases if c["group"] == group]
    other = [c for c in cases if c["group"] != group]
    order = rng.permutation(len(water))
    edits, gen = [water[i] for i in order[:30]], [water[i] for i in order[30:230]]
    pool = [water[i] for i in order[230:]]   # type-ROME fit cases, never in the GS test set
    neigh = [other[i] for i in rng.choice(len(other), 200, replace=False)]
    n_ctx = [c["hist"] for c in neigh]
    n_true = torch.tensor([c["status"] for c in neigh])
    n_flip = torch.where(n_true == LW.ALIVE, LW.DEAD, LW.ALIVE)
    g_ctx = [c["hist"] for c in gen]
    L = m.cfg["n_layer"]
    covs = {l: E.covariance(m, l, va) for l in range(L)}
    gs0, _ = E.paper_scores(E.probs(m, g_ctx), LW.ALIVE, LW.DEAD)      # unedited baselines
    ns0, _ = E.paper_scores(E.probs(m, n_ctx), n_true, n_flip)
    rows = []
    for c in edits:
        if method in ("rometype", "fttype"):
            fit = [c["hist"]] + [pool[i]["hist"] for i in rng.choice(len(pool), 20, replace=False)]
        else:
            fit = [c["hist"]] + [prefixed(c["plain"], va, rng, c["ep"]) for _ in range(20)]
        para = [prefixed(c["plain"], va, np.random.default_rng(1000 + c["ep"]), c["ep"]) for _ in range(10)]
        for layer in range(L):
            me = copy.deepcopy(m)
            nll, dn = E.edit(me, layer, fit, LW.ALIVE, covs[layer])
            es, em = E.paper_scores(E.probs(me, [c["hist"]]), LW.ALIVE, LW.DEAD)
            ps, pm = E.paper_scores(E.probs(me, para), LW.ALIVE, LW.DEAD)
            gs, gm = E.paper_scores(E.probs(me, g_ctx), LW.ALIVE, LW.DEAD)
            ns, nm = E.paper_scores(E.probs(me, n_ctx), n_true, n_flip)
            rows.append(dict(layer=layer, ES=es, EM=em, PS=ps, PM=pm, GS=gs, GM=gm, GS_unedited=gs0,
                             NS=ns, NS_unedited=ns0, NM=nm, fit_nll=round(nll, 4), change=round(dn, 3), ep=c["ep"], j=c["j"]))
        print(f"edit ep{c['ep']}: " + " ".join(f"L{r['layer']} ES{r['ES']:.0f} PS{r['PS']:.2f} GS{r['GS']:.2f} NS{r['NS']:.2f}"
                                             for r in rows[-L:]), flush=True)
    return rows


def main():
    path, what = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "trace"
    m, s = load(path, "cpu")
    for p in m.parameters():
        p.requires_grad_(False)
    name = os.path.basename(path)[:-3]
    va = np.load(f"{ROOT}/data/lanes/val.npy")
    cases = transitions(va)
    print(name, {g: sum(c["group"] == g for c in cases) for g in GROUPS}, flush=True)
    if what == "trace":
        os.makedirs(f"{ROOT}/results/e4", exist_ok=True)
        trace(m, name, cases)
    else:
        grp = sys.argv[3] if len(sys.argv) > 3 else "water"
        rows = edit_run(m, name, cases, va, what, f"{grp} death")
        os.makedirs(f"{ROOT}/results/e8", exist_ok=True)
        json.dump({"model": name, "method": what, "hp": E.HP, "rows": rows},
                  open(f"{ROOT}/results/e8/{name}_{what}" + ("" if grp == "water" else f"_{grp}") + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
