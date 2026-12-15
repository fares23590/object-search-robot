"""Shared helpers: load a driver (trained PPO, classical baseline or random) as a function obs -> action."""
import numpy as np

from navsim.baseline import baseline_action


def load_driver(kind, model_path=None, seed=0):
    if kind == "ppo":
        from stable_baselines3 import PPO
        model = PPO.load(model_path, device="cpu")
        return lambda obs: model.predict(obs, deterministic=True)[0]
    if kind == "baseline":
        return baseline_action
    rng = np.random.default_rng(seed)
    return lambda obs: rng.uniform(-1, 1, 2)
