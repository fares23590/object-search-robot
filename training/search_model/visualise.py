"""Draw search decisions as pretend room maps: where the frontiers are,
which one the teacher picked, which one your network picked, and how sure it was.

Usage:
    python visualise.py                      # 6 decisions -> figures/search_decisions.png
    python visualise.py --n 9 --seed 3       # different examples
    python visualise.py --show               # also open a window (needs WSLg / a display)

The positions are made up from the features (distance and turn angle), so the
picture is a sketch of each decision, not a real map.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from features import FEATURES
from make_dataset import random_frontiers, teacher_choice

F = {name: i for i, name in enumerate(FEATURES)}


def model_probs(sess, x):
    scores = sess.run(None, {"features": x.astype(np.float32)})[0]
    p = np.exp(scores - scores.max())
    return p / p.sum()


def layout(rng, x):
    """Place each frontier around the robot from its distance and turn angle."""
    side = rng.choice([-1.0, 1.0], len(x))
    ang = np.pi / 2 + side * x[:, F["turn_rad"]]      # robot faces up the page
    r = x[:, F["dist_m"]]
    return np.stack([r * np.cos(ang), r * np.sin(ang)], 1), ang


def draw(ax, rng, x, teacher, p):
    from matplotlib.patches import Circle, FancyArrow, Rectangle

    pos, ang = layout(rng, x)
    ax.set_facecolor("#e6e6e6")                         # grey = unexplored
    ax.add_patch(Circle((0, 0), 7.5, color="white", zorder=0))   # explored space around the robot

    for i, (px, py) in enumerate(pos):
        # unexplored area behind the frontier, sized by unknown_area_m2
        rad = np.sqrt(max(x[i, F["unknown_area_m2"]], 0.3) / np.pi)
        cx, cy = px + rad * np.cos(ang[i]), py + rad * np.sin(ang[i])
        ax.add_patch(Circle((cx, cy), rad, color="#cfcfcf", zorder=1))
        # the frontier itself, as long as size_m, across the direction of travel
        t = np.array([-np.sin(ang[i]), np.cos(ang[i])]) * x[i, F["size_m"]] / 2
        ax.plot([px - t[0], px + t[0]], [py - t[1], py + t[1]], color="#555", lw=2, zorder=2)
        # furniture the detector saw nearby (high hint_score)
        if x[i, F["hint_score"]] > 0.5:
            ax.add_patch(Rectangle((cx - 0.3, cy - 0.2), 0.6, 0.4, color="#b5651d", zorder=3))
        # frontier dot, coloured by the network's probability
        ax.scatter(px, py, s=90, c=[p[i]], cmap="viridis", vmin=0, vmax=1,
                   edgecolors="black", linewidths=0.6, zorder=4)
        ax.annotate(f"{i}: {p[i]:.0%}", (px, py), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, zorder=6)

    best = int(np.argmax(p))
    ax.scatter(*pos[teacher], s=380, facecolors="none", edgecolors="#d62728", linewidths=2,
               zorder=5, label="teacher's pick")
    ax.scatter(*pos[best], s=170, marker="*", color="#ff7f0e", edgecolors="black",
               linewidths=0.6, zorder=6, label="network's pick")
    ax.add_patch(FancyArrow(0, -0.4, 0, 0.8, width=0.25, color="#1f77b4", zorder=7, label="robot"))

    ok = "agree" if best == teacher else "disagree"
    ask = " · would ask Gemini" if p[best] < 0.6 else ""
    ax.set_title(f"{len(x)} frontiers · {ok} · sure {p[best]:.0%}{ask}", fontsize=9)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/search_model.onnx")
    ap.add_argument("--n", type=int, default=6, help="number of decisions to draw")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="figures/search_decisions.png")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import onnxruntime as ort

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(args.seed)
    cols = 3
    rows = int(np.ceil(args.n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows + 0.6))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes[args.n:]:
        ax.axis("off")
    for ax in axes[:args.n]:
        x = random_frontiers(rng, int(rng.integers(3, 9)))
        draw(ax, rng, x, teacher_choice(rng, x), model_probs(sess, x))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Search model decisions (dots coloured by the network's probability; brown = furniture seen)",
                 fontsize=10, y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
