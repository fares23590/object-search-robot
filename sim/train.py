"""Train the RL driving policy with PPO (Stable-Baselines3) in the 2D simulator.

Usage:
    python train.py --steps 50000 --name quicktest            # 2-3 minute check that it works
    python train.py --steps 1000000 --name ppo_v1 --watch 50000   # real run, shows a test drive every 50k steps
    python train.py --steps 1000000 --name ppo_v2 --crash-penalty 20 --near-dist 0.5   # more careful

Outputs go to runs/<name>/: best_model.zip (best evaluation score), final_model.zip, eval logs.
Watch the numbers: rollout/success_rate should climb from ~0 towards 0.8+.
"""
import argparse
import json
from collections import deque
from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from navsim.config import SimConfig
from navsim.env import NavEnv


class RateCallback(BaseCallback):
    """Adds success and collision rates (last 100 episodes) to the training printout."""

    def __init__(self):
        super().__init__()
        self.success, self.collision = deque(maxlen=100), deque(maxlen=100)

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done:
                self.success.append(info.get("success", False))
                self.collision.append(info.get("collision", False))
        if self.success:
            self.logger.record("rollout/success_rate", sum(self.success) / len(self.success))
            self.logger.record("rollout/collision_rate", sum(self.collision) / len(self.collision))
        return True


class WatchCallback(BaseCallback):
    """Every `every` steps, drive one episode in a window with the policy as it is now."""

    def __init__(self, every):
        super().__init__()
        self.every, self.next, self.env = every, every, None

    def _on_step(self):
        if self.num_timesteps < self.next:
            return True
        self.next += self.every
        if self.env is None:
            self.env = NavEnv(render_mode="human")
        obs, _ = self.env.reset()
        done = False
        while not done:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = self.env.step(action)
            done = term or trunc
        result = "reached goal" if info["success"] else "crashed" if info["collision"] else "ran out of time"
        print(f"[watch] after {self.num_timesteps:,} steps: {result}")
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--name", default="ppo_v1")
    ap.add_argument("--envs", type=int, default=8, help="simulators running side by side")
    ap.add_argument("--subproc", action="store_true", help="run simulators in separate processes")
    ap.add_argument("--watch", type=int, default=0, help="show a test drive every N steps (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crash-penalty", type=float, default=10.0)
    ap.add_argument("--goal-bonus", type=float, default=10.0)
    ap.add_argument("--near-dist", type=float, default=0.35, help="metres; closer than this is penalised")
    ap.add_argument("--near-penalty", type=float, default=0.05)
    args = ap.parse_args()

    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    sim = SimConfig(crash_penalty=args.crash_penalty, goal_bonus=args.goal_bonus,
                    near_dist=args.near_dist, near_penalty=args.near_penalty)
    (out / "settings.json").write_text(json.dumps({**vars(args), "sim": asdict(sim)}, indent=2))
    venv_cls = SubprocVecEnv if args.subproc else DummyVecEnv
    env = make_vec_env(NavEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=venv_cls, env_kwargs={"sim": sim})
    eval_env = make_vec_env(NavEnv, n_envs=1, seed=args.seed + 10_000, env_kwargs={"sim": sim})

    try:
        import tensorboard  # noqa: F401
        tb = str(Path("runs") / "tensorboard")
    except ImportError:
        tb = None

    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, n_epochs=10, learning_rate=3e-4,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[128, 128]), device="cpu", seed=args.seed,
                tensorboard_log=tb, verbose=1)

    callbacks = [RateCallback(),
                 EvalCallback(eval_env, n_eval_episodes=20, eval_freq=max(25_000 // args.envs, 1),
                              best_model_save_path=str(out), log_path=str(out), deterministic=True)]
    if args.watch:
        callbacks.append(WatchCallback(args.watch))

    model.learn(total_timesteps=args.steps, callback=CallbackList(callbacks), tb_log_name=args.name)
    model.save(out / "final_model")
    print(f"\nsaved {out}/final_model.zip and {out}/best_model.zip")


if __name__ == "__main__":
    main()
