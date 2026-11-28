"""Locked result: E8 lane world. Writes results/e8/e8_table.md and results/figs/fig_e8_layer.png.

python analysis/e8_table.py

Scores as in the paper (ES/PS/NS/GS = % where the new answer beats the old one; S = harmonic mean of ES, PS, NS).
Best layer = layer with highest S, chosen per seed. Each layer row set = 30 edit cases. Mean over seeds 0-2.
R1 repair = MLP restored at the col' token (prediction token), best layer, from the water-death trace group.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2]
METHODS = ["rome", "ft", "rometype", "fttype"]
NAMES = {"rome": "ROME", "ft": "FT", "rometype": "type-ROME", "fttype": "type-FT"}
EDITS = {"water": "", "car": "_car"}


def hmean(*x):
    return len(x) / sum(1 / max(v, 1e-9) for v in x)


def sweep(n, meth, edit):
    """array [L, 5] of S, ES, PS, NS, GS (percent)"""
    rows = json.load(open(f"{ROOT}/results/e8/{n}_{meth}{EDITS[edit]}.json"))["rows"]
    L = max(r["layer"] for r in rows) + 1
    a = []
    for l in range(L):
        lr = [r for r in rows if r["layer"] == l]
        e, p, q, g = (100 * np.mean([r[f] for r in lr]) for f in ("ES", "PS", "NS", "GS"))
        a.append([hmean(e, p, q), e, p, q, g])
    return np.array(a)


def trace(n):
    t = json.load(open(f"{ROOT}/results/e4/trace_{n}.json"))
    g = t["grid"]["water death"]
    L = max(int(k.split("|")[1]) for k in g if k.startswith("mlp")) + 1
    return np.array([g[f"mlp|{l}|col'"] for l in range(L)])


def best(a):
    return a[a[:, 0].argmax()], int(a[:, 0].argmax())


out = []
fig_data = {}
for z in ["complex", "simple"]:
    names = [f"lanes_{z}_s{s}" for s in SEEDS]
    out.append(f"\n## {z} model\n")
    tr = [trace(n) for n in names]
    out.append("R1 trace repair (MLP at col' token, best layer, water death): " +
               ", ".join(f"s{s} {t.max():.2f} (L{t.argmax()})" for s, t in zip(SEEDS, tr)) + "\n")
    out.append("| Edit | Method | S | ES | PS | NS | GS | best layer per seed |")
    out.append("|---|---|---|---|---|---|---|---|")
    R = {}
    for edit in EDITS:
        for m in METHODS:
            sw = [sweep(n, m, edit) for n in names]
            R[(edit, m)] = sw
            b = [best(a) for a in sw]
            mean = np.mean([x[0] for x in b], 0)
            out.append(f"| {edit} | {NAMES[m]} | " + " | ".join(f"{v:.1f}" for v in mean) +
                       " | " + "/".join(f"L{x[1]}" for x in b) + " |")
    out.append("\nR4 per seed (single-case edit, ROME vs FT; pass = ROME S >= FT S and ROME NS > FT NS):\n")
    out.append("| Edit | Seed | ROME S / NS | FT S / NS | R4 |")
    out.append("|---|---|---|---|---|")
    for edit in EDITS:
        for i, s in enumerate(SEEDS):
            r, f = best(R[(edit, "rome")][i])[0], best(R[(edit, "ft")][i])[0]
            ok = r[0] >= f[0] and r[3] > f[3]
            out.append(f"| {edit} | {s} | {r[0]:.1f} / {r[3]:.1f} | {f[0]:.1f} / {f[3]:.1f} | {'pass' if ok else 'fail'} |")
    if z == "complex":
        fig_data = (np.mean(tr, 0), {e: (np.mean([a[:, 0] for a in R[(e, 'rome')]], 0),
                                         np.mean([a[:, 0] for a in R[(e, 'ft')]], 0)) for e in EDITS})

open(f"{ROOT}/results/e8/e8_table.md", "w").write(
    "Locked result, E8 lanes, seeds 0-2 (mean over seeds, best layer per seed, scores in %).\n" + "\n".join(out) + "\n")
print("\n".join(out))

tr, d = fig_data
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, (edit, (rs, fs)) in zip(axes, d.items()):
    x = np.arange(len(tr))
    ax.plot(x, tr * 100, "k:", marker="s", ms=4, label="tracing: MLP repair % (water)")
    ax.plot(x, rs, "-", color="tab:blue", marker="o", ms=4, label="ROME edit score S")
    ax.plot(x, fs, "--", color="tab:orange", marker="o", ms=4, label="FT edit score S")
    ax.set_title(f"lanes (6 layers): {edit} edit", fontsize=9)
    ax.set_xlabel("layer"); ax.set_ylim(-5, 105); ax.set_xticks(x)
axes[0].set_ylabel("%  (mean of 3 seeds)")
axes[0].legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(f"{ROOT}/results/figs/fig_e8_layer.png", dpi=110)
print("saved results/figs/fig_e8_layer.png")
