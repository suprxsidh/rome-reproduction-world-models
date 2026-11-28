"""Locked result: R1-R4 over seeds 0-2. Writes results/e5/seed_table.md and results/figs/fig_seeds_layer.png.

python analysis/seed_table.py

Ball ROME uses the 22-context runs (*_rome_p20.json). Scores as in the paper (ES/PS/NS = % right answer
beats the other one; S = harmonic mean). Mean +- std over 3 seeds.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2]
GROUP = {"grid": ("wall block", 2), "ball": ("free flight", 5)}   # trace group, predicting token


def hmean(*x):
    return len(x) / sum(1 / max(v, 1e-9) for v in x)


def trace(n, w):
    d = json.load(open(f"{ROOT}/results/e4/trace_{n}.json"))
    g, t = GROUP[w]
    gr = d["grid"][g]
    L = max(int(k.split("|")[1]) for k in gr) + 1
    return np.array([gr[f"mlp|{l}|{t}"] for l in range(L)])


def sweep(n, meth):
    """{kind: array [L, 4] of S, ES, PS, NS}"""
    rows = json.load(open(f"{ROOT}/results/e5/{n}_{meth}.json"))["rows"]
    out = {}
    for kind in sorted({r.get("kind", "flip") for r in rows}):
        kr = [r for r in rows if r.get("kind", "flip") == kind]
        L = max(r["layer"] for r in kr) + 1
        a = []
        for l in range(L):
            lr = [r for r in kr if r["layer"] == l]
            e, p, q = (100 * np.mean([r[f] for r in lr]) for f in ("ES", "PS", "NS"))
            a.append([hmean(e, p, q), e, p, q])
        out[kind] = np.array(a)
    return out


def ms(v):
    return f"{np.mean(v):.1f} ±{np.std(v):.1f}"


lines = ["| Model | Edit | MLP repair (traced layer) | ROME best layer: S / ES / PS / NS | ROME at traced layer: S | FT best layer: S / NS |",
         "|---|---|---|---|---|---|"]
figdata = {}
for w in ["grid", "ball"]:
    for z in ["simple", "complex"]:
        rome = "rome_p20" if w == "ball" else "rome"
        tr = [trace(f"{w}_{z}_s{s}", w) for s in SEEDS]
        R = [sweep(f"{w}_{z}_s{s}", rome) for s in SEEDS]
        F = [sweep(f"{w}_{z}_s{s}", "ft") for s in SEEDS]
        for kind in R[0]:
            tl = [int(t.argmax()) for t in tr]
            rb = [r[kind][r[kind][:, 0].argmax()] for r in R]
            rt = [r[kind][l, 0] for r, l in zip(R, tl)]
            fb = [f[kind][f[kind][:, 0].argmax()] for f in F]
            bl = [int(r[kind][:, 0].argmax()) for r in R]
            lines.append(f"| {w} {z} | {kind} | {ms([t.max() * 100 for t in tr])} (L{'/'.join(map(str, tl))}) | "
                         f"{ms([b[0] for b in rb])} / {ms([b[1] for b in rb])} / {ms([b[2] for b in rb])} / {ms([b[3] for b in rb])} "
                         f"(L{'/'.join(map(str, bl))}) | {ms(rt)} | {ms([b[0] for b in fb])} / {ms([b[3] for b in fb])} |")
            if z == "complex":
                figdata[(w, kind)] = (np.mean(tr, 0), np.mean([r[kind][:, 0] for r in R], 0),
                                      np.mean([f[kind][:, 0] for f in F], 0))
open(f"{ROOT}/results/e5/seed_table.md", "w").write(
    "Locked result, seeds 0-2 (mean ±std). Layer lists are per seed.\n\n" + "\n".join(lines) + "\n")
print("\n".join(lines))

fig, axes = plt.subplots(1, len(figdata), figsize=(4 * len(figdata), 3.4))
for ax, ((w, kind), (tr, rs, fs)) in zip(axes, figdata.items()):
    x = np.arange(len(tr))
    ax.plot(x, tr * 100, "k:", marker="s", ms=4, label="tracing: MLP repair %")
    ax.plot(x, rs, "-", color="tab:blue", marker="o", ms=4, label="ROME edit score S")
    ax.plot(x, fs, "--", color="tab:orange", marker="o", ms=4, label="FT edit score S")
    ax.set_title(f"{w} (6 layers): {kind}", fontsize=9)
    ax.set_xlabel("layer"); ax.set_ylim(-5, 105); ax.set_xticks(x)
axes[0].set_ylabel("%  (mean of 3 seeds)")
axes[-1].legend(fontsize=7, loc="lower left")
fig.suptitle("Where tracing points vs where editing works best", fontsize=10)
fig.tight_layout()
fig.savefig(f"{ROOT}/results/figs/fig_seeds_layer.png", dpi=110)
print("saved results/figs/fig_seeds_layer.png")
