"""Find the runs worth keeping: collisions, stalls, timeouts, near misses."""
import numpy as np

NEAR_MISS_M = 0.3
STALL_TICKS = 30      # 3 s
STALL_SPEED = 0.05
ORDER = ["collision", "stall", "timeout", "near_miss"]


def classify(run, goal):
    """Return (kind, tick, value) for the worst thing that happened in a run, or None."""
    tr = run["trace"]
    found = {}
    if run["outcome"] == "collision":
        found["collision"] = (len(tr) - 1, float(tr[-1, 5]))
    slow = (tr[:, 3] < STALL_SPEED) & (np.hypot(tr[:, 0] - goal[0], tr[:, 1] - goal[1]) > 1.0)
    streak = 0
    for t, s in enumerate(slow):
        streak = streak + 1 if s else 0
        if streak == STALL_TICKS:
            found["stall"] = (t, STALL_TICKS / 10.0)
            break
    if run["outcome"] == "timeout":
        found["timeout"] = (len(tr) - 1, float(np.hypot(tr[-1, 0] - goal[0], tr[-1, 1] - goal[1])))
    if run["outcome"] != "collision":
        t = int(np.argmin(tr[:, 5]))
        if tr[t, 5] < NEAR_MISS_M:
            found["near_miss"] = (t, float(tr[t, 5]))
    for kind in ORDER:
        if kind in found:
            return kind, found[kind][0], found[kind][1]
    return None
