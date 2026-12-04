"""Write a scenario file for the C++ planner, run it, read the trace back."""
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .world import DT, OBST, PED_R, PRED_DT, ROBOT_R, TICKS, ARENA, H, futures, histories

PLANNER = os.environ.get("FLEET_PLANNER", str(Path(__file__).resolve().parent.parent / "build" / "fleet_planner"))


def predictions(world, name, predictors):
    """(T, P, H, 2) predicted positions for every tick. name is cv, model, int8 or oracle."""
    gt = world.gt
    if name == "oracle":  # reads the future from the log: an upper bound, not something a robot has
        return futures(gt)
    hist = histories(gt)
    t, p = hist.shape[:2]
    return predictors[name](hist.reshape(t * p, H, 2)).reshape(t, p, H, 2)


def write(world, pred, path):
    t, p = world.gt.shape[:2]
    lines = [f"dt {DT}", f"pred_dt {PRED_DT}", f"robot_r {ROBOT_R}", f"ped_r {PED_R}", f"arena {ARENA}",
             f"max_ticks {TICKS}", "start %.4f %.4f %.4f" % world.start, "goal %.4f %.4f" % world.goal]
    lines += [f"obs {x} {y} {r}" for x, y, r in OBST]
    lines += [f"peds {p}", f"ticks {t}"]
    for i in range(t):
        lines.append(f"g {i} " + " ".join("%.3f %.3f" % tuple(q) for q in world.gt[i]))
    for i in range(t):
        for j in range(p):
            lines.append(f"p {i} {j} " + " ".join("%.3f %.3f" % tuple(q) for q in pred[i, j]))
    Path(path).write_text("\n".join(lines) + "\n")


def parse(path):
    head, rows = {}, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] in ("result", "ticks", "min_ped_clear", "path_len"):
            head[parts[0]] = parts[1] if parts[0] == "result" else float(parts[1])
        else:
            rows.append([float(v) for v in parts])
    return {"outcome": head["result"], "ticks": int(head["ticks"]), "min_ped_clear": head["min_ped_clear"],
            "path_len": head["path_len"], "trace": np.array(rows)}


def run(world, pred):
    with tempfile.TemporaryDirectory() as d:
        scn, out = os.path.join(d, "s.txt"), os.path.join(d, "o.txt")
        write(world, pred, scn)
        proc = subprocess.run([PLANNER, scn, out], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"planner failed: {proc.stderr.strip()}")
        return parse(out)
