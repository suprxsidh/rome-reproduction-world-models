"""Paper Figure 1 for world models: P(right answer) after repairing one piece, by token (rows) and layer (cols).
Three panels per model: residual stream, MLP output, attention output. Reads results/e4/trace_*.json.

python analysis/fig_trace.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = {"grid": ["BOS", "cell*", "action"], "ball": ["BOS", "x*", "y*", "vx*", "vy*", "x'"]}
GROUP = {"grid": "wall block", "ball": "free flight"}

fig, axes = plt.subplots(4, 3, figsize=(12, 13))
for r, name in enumerate(["grid_simple_s0", "grid_complex_s0", "ball_simple_s0", "ball_complex_s0"]):
    d = json.load(open(f"{ROOT}/results/e4/trace_{name}.json"))
    world = name.split("_")[0]
    g = GROUP[world]
    grid, info = d["grid"][g], d["groups"][g]
    L = max(int(k.split("|")[1]) for k in grid) + 1
    T = len(d["positions"])
    for c, kind in enumerate(["resid", "mlp", "attn"]):
        M = np.array([[grid[f"{kind}|{l}|{t}"] for l in range(L)] for t in range(T)])
        ax = axes[r, c]
        im = ax.imshow(M, vmin=0, vmax=1, cmap={"resid": "Purples", "mlp": "Greens", "attn": "Reds"}[kind], aspect="auto")
        ax.set_yticks(range(T)); ax.set_yticklabels(TOK[world])
        ax.set_xticks(range(L)); ax.set_xlabel("layer")
        ax.set_title(f"{name.replace('_s0', '')}: repair {kind}\n({g}, n={info['n']}, clean {info['p_clean']:.2f}, "
                     f"corrupt {info['p_corrupt']:.2f})", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("Causal tracing on world models (* = corrupted token). Colour = P(right next state) after repair", fontsize=11)
fig.tight_layout()
os.makedirs(f"{ROOT}/results/figs", exist_ok=True)
fig.savefig(f"{ROOT}/results/figs/fig1_trace_world.png", dpi=110)
print("saved results/figs/fig1_trace_world.png")
