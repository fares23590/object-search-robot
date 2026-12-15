"""Make a training set of search decisions.

Each decision = a list of frontiers (one feature row each) + the index of the
frontier the teacher picked.

For now the teacher is a hand-written rule with some randomness, so you can
build and test the whole pipeline before the robot exists. Later, replace
`teacher_choice` with Gemini's choices collected in the simulator or on the
robot (save them in the same .npz format) and retrain.

Usage:
    python make_dataset.py --n 20000 --out data/synthetic.npz
"""
import argparse
from pathlib import Path

import numpy as np

from features import FEATURES, MAX_FRONTIERS, N_FEATURES


def random_frontiers(rng, k):
    """k random but realistic frontiers, shape (k, N_FEATURES)."""
    x = np.empty((k, N_FEATURES), dtype=np.float32)
    x[:, 0] = rng.uniform(0.3, 6.0, k)                    # dist_m
    x[:, 1] = rng.gamma(2.0, 0.4, k).clip(0.2, 3.0)        # size_m
    x[:, 2] = rng.gamma(1.5, 3.0, k).clip(0.0, 15.0)       # unknown_area_m2
    x[:, 3] = rng.beta(0.7, 2.5, k)                        # hint_score (mostly low, a few high)
    x[:, 4] = rng.uniform(0.0, np.pi, k)                   # turn_rad
    x[:, 5] = rng.beta(1.2, 2.5, k)                        # seen_fraction
    x[:, 6] = rng.poisson(0.4, k).clip(0, 3)               # n_visits
    return x


def teacher_choice(rng, x, temperature=0.35):
    """Placeholder teacher: a sensible rule plus noise, like a not-perfect expert."""
    utility = (
        2.0 * x[:, 3]                       # go where the object is likely
        + 0.25 * np.log1p(x[:, 2])          # big unexplored areas are worth more
        + 0.30 * np.minimum(x[:, 1], 2.0)   # wide openings are easier to explore
        - 0.35 * x[:, 0]                    # far away costs time
        - 0.25 * x[:, 4]                    # turning costs time
        - 1.00 * x[:, 5]                    # already looked there
        - 0.50 * x[:, 6]                    # already visited
    )
    gumbel = -np.log(-np.log(rng.uniform(1e-9, 1.0, len(utility))))
    return int(np.argmax(utility + temperature * gumbel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="number of decisions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synthetic.npz")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    X = np.zeros((args.n, MAX_FRONTIERS, N_FEATURES), dtype=np.float32)
    mask = np.zeros((args.n, MAX_FRONTIERS), dtype=bool)
    y = np.zeros(args.n, dtype=np.int64)
    for i in range(args.n):
        k = int(rng.integers(2, MAX_FRONTIERS + 1))
        x = random_frontiers(rng, k)
        X[i, :k], mask[i, :k] = x, True
        y[i] = teacher_choice(rng, x)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, mask=mask, y=y, features=np.array(FEATURES))
    print(f"saved {args.n} decisions to {args.out}")


if __name__ == "__main__":
    main()
