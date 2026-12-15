"""Classical baseline (no learning): turn towards the goal, pushed away from close obstacles.

Used to show whether the RL policy is actually better than a simple hand-written rule.
"""
import numpy as np


def baseline_action(obs, n_beams=36, max_range=6.0):
    ranges = obs[:n_beams] * max_range
    angles = np.linspace(-np.pi, np.pi, n_beams, endpoint=False)
    sin_b, cos_b = obs[n_beams + 1], obs[n_beams + 2]
    # attraction to the goal plus repulsion from anything within 0.8 m
    fx, fy = cos_b, sin_b
    close = ranges < 0.8
    if close.any():
        k = (0.8 - ranges[close]) / 0.8
        fx -= 1.5 * np.sum(k * np.cos(angles[close]))
        fy -= 1.5 * np.sum(k * np.sin(angles[close]))
    heading = np.arctan2(fy, fx)
    front = ranges[np.abs(angles) < np.radians(30)].min()
    v = np.clip((front - 0.25) / 0.6, -0.3, 1.0) * max(np.cos(heading), 0.0)
    w = np.clip(1.5 * heading, -1.0, 1.0)
    return np.array([v, w], dtype=np.float32)
