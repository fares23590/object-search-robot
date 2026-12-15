"""Draw the simulator: the room on the left, a dashboard on the right. Returns a BGR image."""
import cv2
import numpy as np

PX, M, PANEL, MIN_H = 80, 24, 300, 600        # pixels per metre, margin, panel width, min height
INK, QUIET, GRID = (40, 45, 50), (120, 125, 130), (232, 232, 228)
BG, BOX, WALL = (247, 247, 245), (160, 168, 176), (45, 52, 60)
RAY, HIT, CLOSE = (120, 200, 255), (40, 140, 240), (40, 40, 220)
ROBOT, TRACK, GOAL, TRAIL = (190, 110, 30), (50, 50, 50), (70, 170, 70), (180, 70, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TRACK_WIDTH = 0.19                               # metres between track centres
RESULT = {"goal": ("GOAL REACHED", (60, 160, 60)), "crash": ("CRASH", (40, 40, 210)),
          "timeout": ("TIME UP", (30, 140, 230))}


def text(img, s, org, scale=0.45, color=INK, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def bar(img, x, y, w, frac, label, value, color):
    """Centred bar from -1..1, with a label on the left and the value on the right."""
    text(img, label, (x, y + 11), 0.42, QUIET)
    bx, bw = x + 70, w - 140
    cv2.rectangle(img, (bx, y), (bx + bw, y + 14), (225, 225, 222), -1)
    mid = bx + bw // 2
    end = int(mid + np.clip(frac, -1, 1) * bw / 2)
    cv2.rectangle(img, (min(mid, end), y), (max(mid, end), y + 14), color, -1)
    cv2.line(img, (mid, y - 2), (mid, y + 16), QUIET, 1)
    text(img, value, (bx + bw + 8, y + 11), 0.42)


def draw(env, panel=True):
    w, h = env.world.w, env.world.h
    mw, mh = int(w * PX) + 2 * M, int(h * PX) + 2 * M
    H = max(mh, MIN_H)
    img = np.full((H, mw + (PANEL if panel else 0), 3), 255, np.uint8)
    img[:, :mw] = BG
    oy = (H - mh) // 2
    P = lambda x, y: (int(M + x * PX), int(oy + mh - M - y * PX))

    # 1 m grid and scale bar
    for gx in range(int(w) + 1):
        cv2.line(img, P(gx, 0), P(gx, h), GRID, 1)
    for gy in range(int(h) + 1):
        cv2.line(img, P(0, gy), P(w, gy), GRID, 1)
    sx, sy = P(0, 0)
    cv2.line(img, (sx, sy + 14), (sx + PX, sy + 14), INK, 2)
    text(img, "1 m", (sx + PX + 6, sy + 18), 0.4)

    # furniture and walls
    for cx, cy, bw, bh in env.world.boxes:
        cv2.rectangle(img, P(cx - bw / 2, cy - bh / 2), P(cx + bw / 2, cy + bh / 2), BOX, -1)
    for x0, y0, x1, y1 in env.world.segments:
        cv2.line(img, P(x0, y0), P(x1, y1), WALL, 2, cv2.LINE_AA)

    # goal, trail, lidar
    x, y, th = env.robot.pose
    cv2.circle(img, P(*env.goal), int(env.sim.goal_tolerance * PX), GOAL, -1, cv2.LINE_AA)
    cv2.circle(img, P(*env.goal), int(env.sim.goal_tolerance * PX) + 6, GOAL, 1, cv2.LINE_AA)
    if len(env.trail) > 1:
        cv2.polylines(img, [np.array([P(*p) for p in env.trail], np.int32)], False, TRAIL, 2, cv2.LINE_AA)
    ranges = np.minimum(env.scan, env.true_scan)
    angles = env.lidar.rel_angles + th
    for r, a in zip(ranges, angles):
        end = P(x + r * np.cos(a), y + r * np.sin(a))
        cv2.line(img, P(x, y), end, RAY, 1, cv2.LINE_AA)
        if r < env.lcfg.max_range - 1e-6:
            cv2.circle(img, end, 3, CLOSE if r < 0.35 else HIT, -1, cv2.LINE_AA)

    # robot: chassis with a track on each side, heading arrow, footprint circle
    c, s = np.cos(th), np.sin(th)
    def body(dx, dy):  # robot frame (forward, left) -> image
        return P(x + dx * c - dy * s, y + dx * s + dy * c)
    def rect(l, wd, off, color):
        pts = np.array([body(sx * l / 2, off + sy * wd / 2) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))], np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    cv2.circle(img, P(x, y), int(env.rcfg.radius * PX), ROBOT, 1, cv2.LINE_AA)
    rect(0.25, 0.05, TRACK_WIDTH / 2, TRACK)
    rect(0.25, 0.05, -TRACK_WIDTH / 2, TRACK)
    rect(0.20, 0.14, 0.0, ROBOT)
    cv2.arrowedLine(img, P(x, y), body(0.2, 0), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

    # result banner
    if env.result in RESULT:
        label, color = RESULT[env.result]
        (tw, th_), _ = cv2.getTextSize(label, FONT, 1.1, 3)
        bx, by = (mw - tw) // 2, 50
        cv2.rectangle(img, (bx - 14, by - th_ - 12), (bx + tw + 14, by + 12), color, -1)
        text(img, label, (bx, by), 1.1, (255, 255, 255), 3)

    if not panel:   # map only: a small time label instead of the dashboard
        text(img, f"t {env.steps * env.sim.dt:4.1f} s", (M, oy + 17), 0.5)
        return img

    # ---------- dashboard ----------
    x0, yy, pw = mw + 16, 30, PANEL - 32
    text(img, f"navsim  -  episode {env.episode}", (x0, yy), 0.55, INK, 1)
    yy += 26
    text(img, f"time {env.steps * env.sim.dt:5.1f} s  of {env.sim.max_steps * env.sim.dt:.0f} s", (x0, yy))
    yy += 20
    dist, bearing = env._goal_polar()
    text(img, f"goal {dist:4.2f} m away, {np.degrees(bearing):+4.0f} deg", (x0, yy))
    yy += 20
    text(img, f"reward {env.last_reward:+5.2f}   total {env.ep_reward:+6.1f}", (x0, yy))

    yy += 30
    text(img, "COMMANDS AND SPEEDS", (x0, yy), 0.42, QUIET)
    yy += 12
    vmax, wmax = env.rcfg.max_v, env.rcfg.max_w
    bar(img, x0, yy, pw, env.robot.v / vmax, "forward", f"{env.robot.v:+.2f} m/s", ROBOT)
    yy += 22
    bar(img, x0, yy, pw, env.robot.w / wmax, "turn", f"{env.robot.w:+.2f} r/s", ROBOT)
    lim = vmax + wmax * TRACK_WIDTH / 2
    left = env.robot.v - env.robot.w * TRACK_WIDTH / 2
    right = env.robot.v + env.robot.w * TRACK_WIDTH / 2
    yy += 22
    bar(img, x0, yy, pw, left / lim, "left track", f"{left:+.2f} m/s", TRACK)
    yy += 22
    bar(img, x0, yy, pw, right / lim, "right trk", f"{right:+.2f} m/s", TRACK)

    # lidar polar view, robot facing up
    yy += 40
    text(img, "LIDAR (robot facing up, 3 m ring)", (x0, yy), 0.42, QUIET)
    cxp, cyp, R = x0 + pw // 2, yy + 92, 80
    for frac in (1 / 3, 2 / 3, 1.0):
        cv2.circle(img, (cxp, cyp), int(R * frac), GRID, 1, cv2.LINE_AA)
    for r, a in zip(env.scan, env.lidar.rel_angles):
        rr = min(r, 3.0) / 3.0 * R
        px_, py_ = int(cxp - rr * np.sin(a)), int(cyp - rr * np.cos(a))
        cv2.circle(img, (px_, py_), 3, CLOSE if r < 0.35 else HIT, -1, cv2.LINE_AA)
    cv2.circle(img, (cxp, cyp), 5, ROBOT, -1, cv2.LINE_AA)
    gr = min(dist, 3.0) / 3.0 * R
    cv2.arrowedLine(img, (cxp, cyp), (int(cxp - gr * np.sin(bearing)), int(cyp - gr * np.cos(bearing))),
                    GOAL, 2, cv2.LINE_AA, tipLength=0.15)
    near = float(env.scan.min())
    yy = cyp + R + 22
    text(img, f"closest obstacle {near:4.2f} m", (x0, yy), 0.45, CLOSE if near < 0.35 else INK)

    yy += 30
    text(img, "THIS EPISODE'S PHYSICS", (x0, yy), 0.42, QUIET)
    yy += 20
    text(img, f"motor gain {env.gain:.2f}   turn slip {env.slip:.2f}", (x0, yy))
    yy += 20
    text(img, f"delay {env.delay * env.sim.dt * 1000:.0f} ms   lidar noise {env.noise * 1000:.0f} mm", (x0, yy))
    return img
