"""Simulated 2D lidar: cast rays from the robot and find the nearest wall hit."""
import numpy as np


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def cast(origin, angles, segments, max_range):
    """Distance along each ray (N,) to the nearest segment, capped at max_range."""
    d = np.stack([np.cos(angles), np.sin(angles)], 1)[:, None, :]     # (N,1,2)
    a, e = segments[None, :, :2], (segments[:, 2:] - segments[:, :2])[None]
    ap = a - origin
    denom = cross(d, e)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(ap, e) / denom
        u = cross(ap, d) / denom
    hit = (np.abs(denom) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    return np.where(hit, t, np.inf).min(1).clip(max=max_range)


class Lidar:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rel_angles = np.linspace(-np.pi, np.pi, cfg.n_beams, endpoint=False)

    def scan(self, rng, pose, segments, noise_std=None):
        """Returns (what the robot reads, the true distances). Readings include noise and dropouts."""
        x, y, th = pose
        true = cast(np.array([x, y]), th + self.rel_angles, segments, self.cfg.max_range)
        std = self.cfg.noise_std if noise_std is None else noise_std
        r = true + rng.normal(0, std, true.shape)
        r[rng.random(r.shape) < self.cfg.dropout] = self.cfg.max_range
        return r.clip(0.0, self.cfg.max_range), true
