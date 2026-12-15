"""All simulator settings in one place. Units: metres, seconds, radians."""
from dataclasses import dataclass


@dataclass
class RobotConfig:
    radius: float = 0.15        # footprint circle around the chassis (about 25 x 22 cm)
    max_v: float = 0.40         # forward speed limit, m/s
    max_reverse: float = 0.12   # reverse speed limit, m/s
    max_w: float = 2.0          # turn-rate limit, rad/s
    max_acc: float = 1.0        # m/s^2
    max_alpha: float = 6.0      # rad/s^2


@dataclass
class LidarConfig:
    n_beams: int = 36           # one ray every 10 degrees (the LD06 gives ~450; we downsample)
    max_range: float = 6.0      # clipped for the policy (the LD06 reaches 12 m)
    noise_std: float = 0.015    # metres; LD06 accuracy is about 30 mm
    dropout: float = 0.02       # chance a ray returns nothing (reads max range)


@dataclass
class SimConfig:
    dt: float = 0.1             # 10 Hz decisions, like the real robot's command rate
    max_steps: int = 500        # 50 s per episode
    room_size: tuple = (4.0, 8.0)
    n_obstacles: tuple = (3, 9)
    obstacle_size: tuple = (0.25, 1.2)
    min_start_goal: float = 1.5
    goal_tolerance: float = 0.25
    # reward settings (train.py can change these)
    goal_bonus: float = 10.0
    crash_penalty: float = 10.0
    near_dist: float = 0.35      # start penalising closer than this, metres
    near_penalty: float = 0.05   # penalty per step at contact, scaled down to 0 at near_dist
    # domain randomisation: each episode draws new values from these ranges
    randomise: bool = True
    motor_gain: tuple = (0.8, 1.2)      # motors 20% weaker or stronger than expected
    delay_steps: tuple = (0, 2)         # 0-200 ms command delay
    turn_slip: tuple = (0.0, 0.3)       # tracks lose up to 30% of the turn rate when skidding
    lidar_noise: tuple = (0.005, 0.03)
