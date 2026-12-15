"""Tracked (skid-steer) robot motion with acceleration limits, motor error and turn slip.

The policy commands a forward speed v and a turn rate w. The Pico turns these into
left/right track speeds; here we model what actually happens: the motors respond
with limited acceleration, may be stronger or weaker than expected (gain), and the
tracks skid when turning so the real turn rate is lower than commanded (slip).
"""
import numpy as np


class Robot:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset(np.zeros(2), 0.0)

    def reset(self, xy, theta):
        self.x, self.y, self.th = float(xy[0]), float(xy[1]), float(theta)
        self.v = self.w = 0.0

    @property
    def pose(self):
        return np.array([self.x, self.y, self.th])

    def step(self, v_cmd, w_cmd, dt, gain=1.0, slip=0.0):
        c = self.cfg
        self.v += np.clip(v_cmd - self.v, -c.max_acc * dt, c.max_acc * dt)
        self.w += np.clip(w_cmd - self.w, -c.max_alpha * dt, c.max_alpha * dt)
        v_real = gain * self.v
        w_real = gain * self.w * (1.0 - slip)
        self.th = (self.th + w_real * dt + np.pi) % (2 * np.pi) - np.pi
        self.x += v_real * np.cos(self.th) * dt
        self.y += v_real * np.sin(self.th) * dt
        return abs(v_real) * dt
