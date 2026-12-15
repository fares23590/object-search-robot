"""Side-by-side video: the trained PPO policy and the classical baseline drive the same rooms
with the same physics, at the same time.

Usage:
    python compare.py --model runs/ppo_v1/best_model.zip --episodes 3
    python compare.py --model runs/ppo_v1/best_model.zip --out figures/compare.mp4
Saves a GIF (smaller, plays anywhere) or an MP4 (sharper), depending on --out.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from drivers import load_driver
from navsim.env import NavEnv

HEAD = 44


def label(img, title, color):
    head = np.full((HEAD, img.shape[1], 3), 255, np.uint8)
    cv2.rectangle(head, (0, HEAD - 5), (img.shape[1], HEAD), color, -1)
    cv2.putText(head, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 45, 50), 2, cv2.LINE_AA)
    return np.vstack([head, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--out", default="figures/compare.gif")
    ap.add_argument("--scale", type=float, default=0.5, help="GIF size factor (MP4 is full size)")
    args = ap.parse_args()

    sides = [("PPO policy (learned)", (181, 111, 47), load_driver("ppo", args.model)),
             ("Classical baseline (hand-written)", (44, 138, 224), load_driver("baseline"))]
    envs = []
    for _ in sides:
        e = NavEnv(render_mode="rgb_array")
        e.show_panel = False
        envs.append(e)

    frames = []
    for ep in range(args.episodes):
        obs = [e.reset(seed=args.seed + ep)[0] for e in envs]     # same room, start, goal, physics
        done = [False] * len(envs)
        while not all(done):
            for i, (e, (_, _, policy)) in enumerate(zip(envs, sides)):
                if not done[i]:
                    obs[i], _, term, trunc, _ = e.step(policy(obs[i]))
                    done[i] = term or trunc
            panels = [label(cv2.cvtColor(e.render(), cv2.COLOR_RGB2BGR), title, color)
                      for e, (title, color, _) in zip(envs, sides)]
            h = max(p.shape[0] for p in panels)
            panels = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in panels]
            gap = np.full((h, 12, 3), 255, np.uint8)
            frames.append(np.hstack([panels[0], gap, panels[1]]))
        frames += [frames[-1]] * 12      # hold the final frame for 1.2 s
        print(f"room {ep + 1}: " + ", ".join(f"{t.split()[0]} {e.result}" for e, (t, _, _) in zip(envs, sides)))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    H, W = max(f.shape[0] for f in frames), max(f.shape[1] for f in frames)
    frames = [cv2.copyMakeBorder(f, 0, H - f.shape[0], 0, W - f.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
              for f in frames]
    if args.out.endswith(".mp4"):
        vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        for f in frames:
            vw.write(f)
        vw.release()
    else:
        from PIL import Image
        size = (int(W * args.scale), int(H * args.scale))
        imgs = [Image.fromarray(cv2.cvtColor(cv2.resize(f, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
                for f in frames[::2]]          # every other frame keeps the file small
        imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=200, loop=0)
    print(f"saved {args.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
