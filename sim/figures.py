"""Make report figures for a training run.

Usage (after train.py and evaluate.py):
    python figures.py --run ppo_v1
Writes to figures/:
    <run>_learning.png    success rate and drive time during training
    <run>_comparison.png  PPO vs baseline vs random on the same unseen rooms (from evaluate.py)
    <run>_paths.png       PPO and baseline paths drawn over the same rooms
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from drivers import load_driver
from navsim.env import NavEnv

C_PPO, C_BASE, C_RAND = "#2f6fb5", "#e08a2c", "#9a9a9a"
C_OK, C_CRASH, C_TIME = "#4c9a52", "#c8443c", "#e3b23c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})


def learning_curve(run, out, baseline_rate):
    path = Path("runs") / run / "evaluations.npz"
    if not path.exists():
        print(f"skip learning curve: {path} not found (run train.py first)")
        return
    d = np.load(path)
    steps = d["timesteps"] / 1e3
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    if "successes" in d.files:
        rate = d["successes"].mean(1) * 100
        k = min(5, len(rate))
        smooth = np.convolve(np.pad(rate, (k - 1, 0), mode="edge"), np.ones(k) / k, mode="valid")
        a1.plot(steps, rate, color=C_PPO, lw=1, alpha=0.35)
        a1.plot(steps, smooth, color=C_PPO, lw=2.2, label=f"PPO policy ({k}-point average)")
        if baseline_rate is not None:
            a1.axhline(baseline_rate * 100, color=C_BASE, ls="--", lw=1.5, label="classical baseline")
        a1.set_ylim(0, 100)
        a1.set_ylabel("reached goal (%)")
        a1.set_title("Success rate on evaluation rooms")
        a1.legend(frameon=False, loc="lower right")
    a1.set_xlabel("training steps (thousands)")
    seconds = d["ep_lengths"].mean(1) * 0.1
    a2.plot(steps, seconds, color=C_PPO, lw=2)
    a2.set_xlabel("training steps (thousands)")
    a2.set_ylabel("episode length (s)")
    a2.set_title("Time per drive (shorter is better)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def read_eval(run, path=None):
    path = Path(path) if path else Path("results") / f"eval_{run}.csv"
    if not path.exists():
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def comparison(rows, out, n_rooms):
    names = [r["driver"] for r in rows]
    ok = np.array([float(r["success_rate"]) for r in rows]) * 100
    crash = np.array([float(r["crash_rate"]) for r in rows]) * 100
    tout = np.array([float(r["timeout_rate"]) for r in rows]) * 100
    times = [float(r["mean_time_s"]) if r["mean_time_s"] not in ("", "nan") else np.nan for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(names))[::-1]
    a1.barh(y, ok, color=C_OK, label="reached goal")
    a1.barh(y, crash, left=ok, color=C_CRASH, label="crashed")
    a1.barh(y, tout, left=ok + crash, color=C_TIME, label="ran out of time")
    for yi, v in zip(y, ok):
        if v >= 8:
            a1.text(v / 2, yi, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold")
    a1.set_yticks(y, names)
    a1.set_xlim(0, 100)
    a1.set_xlabel(f"share of {n_rooms} unseen rooms (%)")
    a1.set_title("Outcome of each drive")
    a1.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ppo_shades = iter([C_PPO, "#173f6e", "#6f9fd6", "#0b2547"])
    colors = [next(ppo_shades) if "PPO" in n else C_BASE if "baseline" in n else C_RAND for n in names]
    t = np.nan_to_num(times)
    a2.barh(y, t, color=colors)
    for yi, v, raw in zip(y, t, times):
        a2.text(v + 0.3, yi, "-" if np.isnan(raw) else f"{v:.1f} s", va="center")
    a2.set_yticks(y, [""] * len(names))
    a2.set_xlabel("seconds")
    a2.set_title("Time to goal (successful drives)")
    a2.set_xlim(0, max(t.max() * 1.25, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def drive(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs))
        done = term or trunc
    return np.array(env.trail), env.result


def paths(drivers, out, seed, n=4):
    """drivers: list of (label, colour, policy). Same room and physics for every driver."""
    env = NavEnv()
    cols = 2
    fig, axes = plt.subplots(n // cols, cols, figsize=(9, 4.3 * n // cols))
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        s = seed + k
        runs = [(label, color, *drive(env, pol, s)) for label, color, pol in drivers]
        w = env.world
        for cx, cy, bw, bh in w.boxes:
            ax.add_patch(Rectangle((cx - bw / 2, cy - bh / 2), bw, bh, color="#a9b0b7"))
        for x0, y0, x1, y1 in w.segments:
            ax.plot([x0, x1], [y0, y1], color="#2d343c", lw=1.5)
        ax.add_patch(Circle(env.goal, env.sim.goal_tolerance, color=C_OK, alpha=0.8))
        title = []
        for label, color, trail, result in runs:
            ax.plot(trail[:, 0], trail[:, 1], color=color, lw=2, label=label)
            if result == "crash":
                ax.plot(*trail[-1], "x", color=C_CRASH, ms=10, mew=3)
            title.append(f"{'PPO' if 'PPO' in label else 'baseline'}: {result}")
        ax.plot(*runs[0][2][0], "o", color="black", ms=6)
        ax.set_title("  ·  ".join(title), fontsize=9, fontweight="normal")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    h, l = np.atleast_1d(axes).ravel()[0].get_legend_handles_labels()
    fig.suptitle("Paths on unseen rooms (black dot = start, green = goal, x = crash)", y=0.995, fontsize=10)
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=len(l), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="ppo_v1", help="name used with train.py --name")
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--eval", help="evaluate.py CSV to chart (default results/eval_<run>.csv)")
    args = ap.parse_args()
    Path("figures").mkdir(exist_ok=True)

    rows = read_eval(args.run, args.eval)
    base = next((float(r["success_rate"]) for r in rows or [] if "baseline" in r["driver"]), None)
    learning_curve(args.run, f"figures/{args.run}_learning.png", base)
    if rows:
        tag = Path(args.eval).stem.replace("eval_", "") if args.eval else args.run
        comparison(rows, f"figures/{tag}_comparison.png", n_rooms=rows[0].get("episodes", "the"))
    else:
        print(f"skip comparison: results/eval_{args.run}.csv not found (run evaluate.py first)")

    model = Path("runs") / args.run / "best_model.zip"
    drivers = [("Classical baseline", C_BASE, load_driver("baseline"))]
    if model.exists():
        drivers.insert(0, ("PPO policy", C_PPO, load_driver("ppo", model)))
    else:
        print(f"paths: {model} not found, drawing the baseline only")
    paths(drivers, f"figures/{args.run}_paths.png", args.seed)


if __name__ == "__main__":
    main()
