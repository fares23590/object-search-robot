"""Features that describe one frontier (an edge between mapped and unmapped space).

The robot builds one row of these features for every frontier it could drive to.
The search model scores each row, and the robot drives to the best one.
Keep this list identical on the laptop (training) and on the Pi (running).
"""

FEATURES = [
    "dist_m",           # path distance from the robot to the frontier, metres
    "size_m",           # length of the frontier, metres
    "unknown_area_m2",  # unexplored area behind the frontier, square metres
    "hint_score",       # 0-1: how likely the target is near here, from objects the detector saw
                        #      (e.g. a table or sofa near the frontier when looking for keys)
    "turn_rad",         # how far the robot must turn to face it, radians (0 to pi)
    "seen_fraction",    # 0-1: how much of the area the camera has already looked at
    "n_visits",         # how many times the robot has already been near it
]
N_FEATURES = len(FEATURES)
MAX_FRONTIERS = 16      # decisions with more frontiers keep the 16 nearest
