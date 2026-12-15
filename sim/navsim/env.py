"""Gymnasium environment: drive the tracked robot to a goal without hitting anything.

Observation (41 numbers, all roughly in -1..1):
    36 lidar ranges / max_range, goal distance / 5, sin and cos of goal bearing,
    current forward speed / max_v, current turn rate / max_w
Action (2 numbers in -1..1): forward speed command, turn-rate command
"""
from collections import deque

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import LidarConfig, RobotConfig, SimConfig
from .lidar import Lidar
from .render import draw
from .robot import Robot
from .world import World


class NavEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, sim=None, robot=None, lidar=None):
        self.sim, self.rcfg, self.lcfg = sim or SimConfig(), robot or RobotConfig(), lidar or LidarConfig()
        self.robot, self.lidar = Robot(self.rcfg), Lidar(self.lcfg)
        n = self.lcfg.n_beams + 5
        self.observation_space = spaces.Box(-1.5, 1.5, (n,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.render_mode = render_mode
        self.world = None
        self.episode = 0

    # ---------- helpers ----------
    def _goal_polar(self):
        dx, dy = self.goal - np.array([self.robot.x, self.robot.y])
        dist = float(np.hypot(dx, dy))
        bearing = (np.arctan2(dy, dx) - self.robot.th + np.pi) % (2 * np.pi) - np.pi
        return dist, bearing

    def _obs(self):
        self.scan, self.true_scan = self.lidar.scan(self.np_random, self.robot.pose, self.world.segments, self.noise)
        dist, bearing = self._goal_polar()
        extra = [min(dist / 5.0, 1.5), np.sin(bearing), np.cos(bearing),
                 self.robot.v / self.rcfg.max_v, self.robot.w / self.rcfg.max_w]
        return np.concatenate([self.scan / self.lcfg.max_range, extra]).astype(np.float32)

    def _scale(self, a):
        a = np.clip(a, -1, 1)
        v = a[0] * (self.rcfg.max_v if a[0] >= 0 else self.rcfg.max_reverse)
        return v, a[1] * self.rcfg.max_w

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng, s = self.np_random, self.sim
        for _ in range(100):   # keep drawing rooms until start and goal are free and connected
            self.world = World(rng, s, self.rcfg.radius)
            start = self.world.sample_free(rng, self.rcfg.radius + 0.15)
            goal = self.world.sample_free(rng, self.rcfg.radius + 0.10)
            if start is None or goal is None or np.linalg.norm(goal - start) < s.min_start_goal:
                continue
            if self.world.reachable(start, goal):
                break
        else:
            raise RuntimeError("could not make a room with a reachable goal; check SimConfig")
        self.goal = goal
        self.robot.reset(start, rng.uniform(-np.pi, np.pi))
        if s.randomise:
            self.gain = rng.uniform(*s.motor_gain)
            self.slip = rng.uniform(*s.turn_slip)
            self.noise = rng.uniform(*s.lidar_noise)
            delay = int(rng.integers(s.delay_steps[0], s.delay_steps[1] + 1))
        else:
            self.gain, self.slip, self.noise, delay = 1.0, 0.0, self.lcfg.noise_std, 0
        self.delay = delay
        self.queue = deque([np.zeros(2)] * delay)
        self.steps, self.path_len = 0, 0.0
        self.episode += 1
        self.last_reward, self.ep_reward, self.result = 0.0, 0.0, None
        self.prev_action = np.zeros(2)
        self.prev_dist = self._goal_polar()[0]
        self.trail = [(self.robot.x, self.robot.y)]
        obs = self._obs()
        if self.render_mode == "human":
            self.render()
        return obs, {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        self.queue.append(action)
        v, w = self._scale(self.queue.popleft())          # delayed command reaches the motors
        self.path_len += self.robot.step(v, w, self.sim.dt, self.gain, self.slip)
        self.steps += 1
        self.trail.append((self.robot.x, self.robot.y))

        obs = self._obs()
        dist, _ = self._goal_polar()
        clearance = self.world.clearance(np.array([self.robot.x, self.robot.y]))[0]
        collided = clearance < self.rcfg.radius
        reached = dist < self.sim.goal_tolerance

        reward = 10.0 * (self.prev_dist - dist)                     # progress towards the goal
        reward -= 0.01                                              # time penalty
        near, s = self.scan.min(), self.sim
        if near < s.near_dist:                                      # too close to obstacles
            reward -= s.near_penalty * (s.near_dist - near) / s.near_dist
        reward -= 0.02 * float(np.sum((action - self.prev_action) ** 2))   # smoothness
        if collided:
            reward -= s.crash_penalty
        if reached:
            reward += s.goal_bonus
        self.prev_dist, self.prev_action = dist, action
        self.last_reward = reward
        self.ep_reward += reward

        terminated = bool(collided or reached)
        truncated = self.steps >= self.sim.max_steps
        if terminated or truncated:
            self.result = "goal" if reached else "crash" if collided else "timeout"
        info = {"success": bool(reached), "is_success": bool(reached), "collision": bool(collided),
                "steps": self.steps, "path_length": self.path_len}
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    # ---------- drawing ----------
    def render(self):
        img = draw(self, panel=getattr(self, "show_panel", True))
        if self.render_mode == "human":
            cv2.imshow("navsim", img)
            hold = 800 if self.result else int(1000 / self.metadata["render_fps"])
            cv2.waitKey(hold)
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def close(self):
        if self.render_mode == "human":
            cv2.destroyAllWindows()
