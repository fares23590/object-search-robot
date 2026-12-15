"""Watch a driver in the simulator: your trained policy, the classical baseline, or random actions.

Usage:
    python watch.py --model runs/ppo_v1/best_model.zip      # trained policy, live window
    python watch.py --baseline                               # hand-written rule
    python watch.py --random                                 # untrained behaviour, for comparison
    python watch.py --model runs/ppo_v1/best_model.zip --gif figures/ppo_v1.gif --episodes 3
"""
import argparse
from pathlib import Path

import numpy as np

from navsim.baseline import baseline_action
from navsim.env import NavEnv


def make_driver(args, env):
    if args.model:
        from stable_baselines3 import PPO
        model = PPO.load(args.model, device="cpu")
        return lambda obs: model.predict(obs, deterministic=True)[0]
    if args.baseline:
        return baseline_action
    rng = np.random.default_rng(0)
    return lambda obs: rng.uniform(-1, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--model")
    who.add_argument("--baseline", action="store_true")
    who.add_argument("--random", action="store_true")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=100_000, help="rooms from this seed on are never used in training")
    ap.add_argument("--gif", help="save the drives as an animated GIF instead of opening a window")
    args = ap.parse_args()

    env = NavEnv(render_mode="rgb_array" if args.gif else "human")
    drive = make_driver(args, env)
    frames = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(drive(obs))
            done = term or trunc
            if args.gif and env.steps % 2 == 0:
                frames.append(env.render())
        result = "reached goal" if info["success"] else "crashed" if info["collision"] else "ran out of time"
        print(f"episode {ep + 1}: {result} after {info['steps']} steps ({info['path_length']:.1f} m)")
    env.close()

    if args.gif:
        from PIL import Image
        Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
        size = max(f.shape[1] for f in frames), max(f.shape[0] for f in frames)
        imgs = []
        for f in frames:
            canvas = Image.new("RGB", size, (245, 245, 245))
            canvas.paste(Image.fromarray(f), (0, 0))
            imgs.append(canvas)
        imgs[0].save(args.gif, save_all=True, append_images=imgs[1:], duration=100, loop=0)
        print(f"saved {args.gif} ({len(imgs)} frames)")


if __name__ == "__main__":
    main()
