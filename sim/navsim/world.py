"""Random rooms: outer walls plus box-shaped furniture, stored as line segments."""
import numpy as np


def box_segments(cx, cy, w, h):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def point_segment_distance(points, segs):
    """Distance from each point (P,2) to its nearest segment (M,4) -> (P,)."""
    a, b = segs[:, :2], segs[:, 2:]
    ab = b - a
    ap = points[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1).min(1)


class World:
    def __init__(self, rng, cfg, robot_radius):
        self.w = rng.uniform(*cfg.room_size)
        self.h = rng.uniform(*cfg.room_size)
        segs = box_segments(self.w / 2, self.h / 2, self.w, self.h)
        self.boxes = []
        for _ in range(rng.integers(*cfg.n_obstacles)):
            bw, bh = rng.uniform(*cfg.obstacle_size, 2)
            cx, cy = rng.uniform(bw / 2, self.w - bw / 2), rng.uniform(bh / 2, self.h - bh / 2)
            self.boxes.append((cx, cy, bw, bh))
            segs += box_segments(cx, cy, bw, bh)
        self.segments = np.array(segs, dtype=np.float64)
        self.robot_radius = robot_radius

    def clearance(self, points):
        points = np.atleast_2d(points)
        d = point_segment_distance(points, self.segments)
        inside_box = np.zeros(len(points), bool)
        for cx, cy, bw, bh in self.boxes:
            inside_box |= (abs(points[:, 0] - cx) < bw / 2) & (abs(points[:, 1] - cy) < bh / 2)
        return np.where(inside_box, -1.0, d)

    def sample_free(self, rng, margin, n_tries=500):
        for _ in range(n_tries):
            p = rng.uniform([0, 0], [self.w, self.h])
            if self.clearance(p)[0] > margin:
                return p
        return None

    def reachable(self, start, goal, cell=0.05):
        """Flood fill on a grid of free cells: can the robot get from start to goal?"""
        import cv2
        nx, ny = int(np.ceil(self.w / cell)), int(np.ceil(self.h / cell))
        xs, ys = (np.arange(nx) + 0.5) * cell, (np.arange(ny) + 0.5) * cell
        gx, gy = np.meshgrid(xs, ys)
        free = self.clearance(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(ny, nx) > self.robot_radius
        grid = np.where(free, 0, 1).astype(np.uint8)
        mask = np.zeros((ny + 2, nx + 2), np.uint8)
        si = (int(start[0] / cell), int(start[1] / cell))
        gi = (int(goal[0] / cell), int(goal[1] / cell))
        if grid[si[1], si[0]] or grid[gi[1], gi[0]]:
            return False
        cv2.floodFill(grid, mask, si, 2)
        return grid[gi[1], gi[0]] == 2
