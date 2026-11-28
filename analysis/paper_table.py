"""Paper Table 1 + Figure (layer sweep) for world models. Reads results/e5/{model}_{method}.json.

python analysis/paper_table.py

Scores as in the paper: ES / PS / NS = % of cases where the right answer beats the other one
(edit: new beats old; neighbours: true answer beats the edit's new answer). S = harmonic mean.
Two layer choices are reported: the layer causal tracing picks (best MLP repair, E4), and the
layer with the best S in the sweep (chosen after the fact, so it is optimistic).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ["grid_simple_s0", "grid_complex_s0", "ball_simple_s0", "ball_complex_s0"]
METHODS = ["rome", "ft", "ftl0.006", "ftl0.03", "ftl0.1"]
TRACE_LAYER = {"grid_simple_s0": 1, "grid_complex_s0": 5, "ball_simple_s0": 1, "ball_complex_s0": 5}


def stats(rows, f):
    v = np.array([r[f] for r in rows if r.get(f) is not None], float)
    return 100 * v.mean(), 196 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def hmean(*xs):
    return len(xs) / sum(1 / max(x, 1e-9) for x in xs)


def load(model, method):
    p = f"{ROOT}/results/e5/{model}_{method}.json"
    return json.load(open(p))["rows"] if os.path.exists(p) else None


lines, sweep = [], {}
lines.append("| Model | Edit | Method | Layer | S | ES | PS | NS | Dreams OK |")
lines.append("|---|---|---|---|---|---|---|---|---|")
for model in MODELS:
    for method in METHODS:
        rows = load(model, method)
        if rows is None or "ES" not in rows[0]:
            lines.append(f"| {model} | - | {method} | - | missing | | | | |"); continue
        for kind in sorted({r.get("kind", "flip") for r in rows}):
            kr = [r for r in rows if r.get("kind", "flip") == kind]
            L = max(r["layer"] for r in kr) + 1
            per = {}
            for l in range(L):
                lr = [r for r in kr if r["layer"] == l]
                es, ps, ns = (stats(lr, f)[0] for f in ("ES", "PS", "NS"))
                per[l] = (hmean(es, ps, ns), lr)
            sweep[(model, kind, method)] = {l: tuple(stats(per[l][1], f)[0] for f in ("ES", "PS", "NS")) for l in per}
            best = max(per, key=lambda l: per[l][0])
            for tag, l in (("trace", TRACE_LAYER[model]), ("best", best)):
                S, lr = per[l]
                cells = [f"{stats(lr, f)[0]:.1f} ±{stats(lr, f)[1]:.1f}" for f in ("ES", "PS", "NS")]
                dfield = "dream50" if "dream50" in lr[0] else "dream_steps_flipped_of10"
                d = np.mean([r[dfield] for r in lr])
                dtxt = f"{d:.2f} (unedited {np.mean([r['dream50_unedited'] for r in lr]):.2f})" if dfield == "dream50" \
                    else f"{d:.1f}/10 steps flipped"
                lines.append(f"| {model.replace('_s0', '')} | {kind} | {method.upper()} | L{l} ({tag}) | {S:.1f} | "
                             + " | ".join(cells) + f" | {dtxt} |")
os.makedirs(f"{ROOT}/results/figs", exist_ok=True)
open(f"{ROOT}/results/e5/paper_table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# layer sweep figure: one panel per (model, kind), lines = metric x method
keys = sorted({(m, k) for m, k, _ in sweep}, key=lambda x: (MODELS.index(x[0]), x[1]))
if keys:
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.6), squeeze=False)
    style = {"rome": "-", "ft": "--", "ftl0.006": ":", "ftl0.03": ":", "ftl0.1": "-."}
    color = {"ES": "tab:blue", "PS": "tab:orange", "NS": "tab:green"}
    for ax, (model, kind) in zip(axes[0], keys):
        for method in METHODS:
            s = sweep.get((model, kind, method))
            if not s:
                continue
            ls = sorted(s)
            for i, f in enumerate(("ES", "PS", "NS")):
                ax.plot(ls, [s[l][i] for l in ls], style[method], color=color[f], marker="o", ms=3,
                        label=f"{f} {method.upper()}")
        ax.set_title(f"{model.replace('_s0', '')}: {kind}", fontsize=9)
        ax.set_xlabel("edited layer"); ax.set_ylim(-5, 105); ax.set_xticks(ls)
    axes[0][0].set_ylabel("score (%)")
    axes[0][-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{ROOT}/results/figs/fig_layer_sweep.png", dpi=110)
    print("saved results/figs/fig_layer_sweep.png")
