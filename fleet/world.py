"""A small arena with fixed obstacles and pedestrians who walk between fixed points."""
import math
from dataclasses import dataclass

import numpy as np

ARENA = 20.0
DT = 0.1        # sim tick
PRED_DT = 0.2   # prediction step (2 ticks)
H = 8           # history samples in, future steps out
TICKS = 600
ROBOT_R = 0.3
PED_R = 0.25
POIS = [(2, 2), (18, 3), (10, 10), (3, 17), (17, 16), (10, 3)]
OBST = [(6, 6, 1.2), (14, 8, 1.5), (8, 14, 1.0)]


@dataclass
class World:
    seed: int
    gt: np.ndarray    # (TICKS, peds, 2) pedestrian positions every DT
    start: tuple      # x, y, theta
    goal: tuple       # x, y


def sim_peds(rng, n, ticks=TICKS):
    k = len(POIS)
    pos = [[POIS[j][0] + rng.normal(0, 0.8), POIS[j][1] + rng.normal(0, 0.8)] for j in rng.integers(k, size=n)]
    goal = [int(g) for g in rng.integers(k, size=n)]
    head = [float(h) for h in rng.uniform(-math.pi, math.pi, n)]
    vmax = [float(v) for v in rng.uniform(0.8, 1.4, n)]
    pause = [float(p) for p in rng.uniform(0, 2, n)]
    out = np.zeros((ticks, n, 2))
    for t in range(ticks):
        for i in range(n):
            px, py = pos[i]
            gx, gy = POIS[goal[i]]
            dx, dy = gx - px, gy - py
            dist = math.hypot(dx, dy)
            if pause[i] > 0:
                pause[i] -= DT
            elif dist < 0.6:
                pause[i] = float(rng.uniform(0.5, 3.0))
                goal[i] = int(rng.integers(k))
            else:
                ux, uy = dx / dist, dy / dist
                for ox, oy, r in OBST:
                    ax, ay = px - ox, py - oy
                    d = math.hypot(ax, ay)
                    m = r + 1.0
                    if d < m:
                        s = (m - d) / m * 2.5 / max(d, 1e-6)
                        ux += ax * s
                        uy += ay * s
                want = math.atan2(uy, ux)
                turn = (want - head[i] + math.pi) % (2 * math.pi) - math.pi
                head[i] += max(-2.0 * DT, min(2.0 * DT, turn))
                v = vmax[i] * min(1.0, dist / 1.5)
                px = min(max(px + v * math.cos(head[i]) * DT, 0.3), ARENA - 0.3)
                py = min(max(py + v * math.sin(head[i]) * DT, 0.3), ARENA - 0.3)
                pos[i] = [px, py]
            out[t, i] = pos[i]
    return out


def _free_point(rng):
    while True:
        x, y = rng.uniform(1, ARENA - 1, 2)
        if all(math.hypot(x - ox, y - oy) > r + 1.0 for ox, oy, r in OBST):
            return float(x), float(y)


def make_world(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 11))
    gt = sim_peds(rng, n)
    while True:
        sx, sy = _free_point(rng)
        gx, gy = _free_point(rng)
        near = np.hypot(gt[:30, :, 0] - sx, gt[:30, :, 1] - sy).min()
        if math.hypot(gx - sx, gy - sy) > 10 and near > 2.0:  # do not spawn on top of someone
            break
    th = math.atan2(gy - sy, gx - sx)
    return World(seed, gt, (sx, sy, th), (gx, gy))


def histories(gt):
    """(T, P, 2) -> (T, P, H, 2): positions at t, t-2, ... t-14 ticks, oldest first."""
    t = gt.shape[0]
    idx = np.clip(np.arange(t)[:, None] - 2 * np.arange(H - 1, -1, -1)[None, :], 0, None)
    return gt[idx].transpose(0, 2, 1, 3)


def futures(gt):
    """(T, P, 2) -> (T, P, H, 2): where each pedestrian actually is 0.2 s ... 1.6 s later."""
    t = gt.shape[0]
    idx = np.clip(np.arange(t)[:, None] + 2 * np.arange(1, H + 1)[None, :], None, t - 1)
    return gt[idx].transpose(0, 2, 1, 3)
