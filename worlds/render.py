"""Render token sequences as GIFs. Usage: python worlds/render.py  (renders one val episode per world).

Functions take a decoded list of states, so later we can render model "dreams" the same way.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
sys.path.insert(0, os.path.dirname(__file__))
import gridworld as G, ball as B  # noqa: E402

ARROW = {G.A0: "up", G.A0 + 1: "down", G.A0 + 2: "left", G.A0 + 3: "right"}


def grid_gif(seq, walls, path, title=""):
    cells, acts = seq[1::2], list(seq[2::2]) + [None]
    fig, ax = plt.subplots(figsize=(4, 4.3))
    img = np.zeros((G.N, G.N))
    for w in walls:
        img[divmod(w, G.N)] = 1
    def draw(i):
        ax.clear()
        ax.imshow(img, cmap="Greys", vmin=0, vmax=1.4)
        r, c = divmod(int(cells[i]), G.N)
        ax.plot(c, r, "o", color="#d9480f", ms=14)
        ax.set_xticks([]); ax.set_yticks([])
        a = ARROW.get(acts[i], "") if acts[i] is not None else ""
        ax.set_title(f"{title} step {i}  next: {a}", fontsize=10)
    FuncAnimation(fig, draw, frames=len(cells)).save(path, writer=PillowWriter(fps=3))
    plt.close(fig)


def ball_gif(states, path, title=""):
    fig, ax = plt.subplots(figsize=(4, 4.3))
    def draw(i):
        ax.clear()
        ax.set_xlim(-0.5, B.W - 0.5); ax.set_ylim(-0.5, B.W - 0.5)
        tr = states[max(0, i - 5): i + 1]
        ax.plot([s[0] for s in tr], [s[1] for s in tr], "-", color="#a0a0a8")
        x, y, vx, vy = states[i]
        ax.plot(x, y, "o", color="#6741d9", ms=12)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{title} step {i}  v=({vx},{vy})", fontsize=10)
    FuncAnimation(fig, draw, frames=len(states)).save(path, writer=PillowWriter(fps=4))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("results/gifs", exist_ok=True)
    walls = json.load(open("data/grid/maze.json"))["walls"]
    grid_gif(np.load("data/grid/val.npy")[0], walls, "results/gifs/grid_real.gif", "real")
    ball_gif(B.decode(np.load("data/ball/val.npy")[0]), "results/gifs/ball_real.gif", "real")
    print("wrote results/gifs/grid_real.gif, results/gifs/ball_real.gif")
