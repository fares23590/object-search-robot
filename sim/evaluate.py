"""Compare drivers on the same unseen rooms: trained PPO policy vs classical baseline vs random.

Usage:
    python evaluate.py --model runs/ppo_v1/best_model.zip --episodes 100
    python evaluate.py --model runs/ppo_v1/best_model.zip --model runs/ppo_v2/best_model.zip
Results are printed as a table and saved to results/eval_<names>.csv for your report.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from navsim.baseline import baseline_action
from navsim.env import NavEnv


def run(env, drive, episodes, seed):
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)      # same rooms for every driver
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(drive(obs))
            done = term or trunc
        rows.append((info["success"], info["collision"], not (info["success"] or info["collision"]),
                     info["steps"] * env.sim.dt, info["path_length"]))
    return np.array(rows, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[],
                    help="trained PPO model .zip; repeat to compare several (leave out for baseline vs random)")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=100_000, help="unseen rooms: training never uses these seeds")
    ap.add_argument("--no-randomise", action="store_true", help="turn off motor/slip/delay randomisation")
    args = ap.parse_args()

    env = NavEnv()
    env.sim.randomise = not args.no_randomise
    drivers = {}
    from drivers import load_driver
    for path in args.model:
        name = "PPO policy" if len(args.model) == 1 else f"PPO {Path(path).parent.name}"
        drivers[name] = load_driver("ppo", path)
    drivers["Classical baseline"] = baseline_action
    rng = np.random.default_rng(0)
    drivers["Random"] = lambda obs: rng.uniform(-1, 1, 2)

    print(f"{args.episodes} unseen rooms, randomisation {'off' if args.no_randomise else 'on'}\n")
    print(f"{'Driver':20s} {'success':>8s} {'crash':>7s} {'timeout':>8s} {'time to goal':>13s} {'path':>7s}")
    out_rows = []
    for name, drive in drivers.items():
        r = run(env, drive, args.episodes, args.seed)
        ok = r[:, 0] == 1
        t = r[ok, 3].mean() if ok.any() else float("nan")
        p = r[ok, 4].mean() if ok.any() else float("nan")
        ts, ps = (f"{t:.1f} s", f"{p:.2f} m") if ok.any() else ("-", "-")
        print(f"{name:20s} {r[:, 0].mean():8.0%} {r[:, 1].mean():7.0%} {r[:, 2].mean():8.0%} {ts:>13s} {ps:>7s}")
        out_rows.append([name, r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean(), t, p, args.episodes])

    tag = "+".join(Path(m).parent.name for m in args.model) or "baselines"
    Path("results").mkdir(exist_ok=True)
    with open(f"results/eval_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["driver", "success_rate", "crash_rate", "timeout_rate", "mean_time_s", "mean_path_m", "episodes"])
        w.writerows(out_rows)
    print(f"\nsaved results/eval_{tag}.csv  (time and path are averages over successful runs)")


if __name__ == "__main__":
    main()
