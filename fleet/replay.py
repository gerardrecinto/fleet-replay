"""Generate fleet runs, mine them, and replay the hard ones with different predictors."""
import json
from pathlib import Path

import numpy as np

from .mine import classify
from .predict import OnnxPredictor, cv_predict
from .world import ARENA, DT, H, OBST, PED_R, POIS, ROBOT_R, histories
from .scenario import predictions, run
from .world import make_world

FRESH_BASE = 10_000
GEN_BASE = 20_000


def predictors(models_dir):
    d = Path(models_dir)
    return {"cv": cv_predict, "model": OnnxPredictor(d / "predictor.onnx"), "int8": OnnxPredictor(d / "predictor.int8.onnx")}


def gen_and_mine(n, models_dir):
    """The 'fleet': n runs with the shipping predictor (cv). Returns the hard cases."""
    p = predictors(models_dir)
    cases, counts = [], {"runs": n, "clean": 0}
    for i in range(n):
        w = make_world(GEN_BASE + i)
        r = run(w, predictions(w, "cv", p))
        ev = classify(r, w.goal)
        if ev is None:
            counts["clean"] += 1
            continue
        kind, tick, value = ev
        counts[kind] = counts.get(kind, 0) + 1
        cases.append({"seed": GEN_BASE + i, "event": kind, "tick": tick, "value": round(value, 3)})
    return cases, counts


def summarize(results):
    n = len(results)
    clear = np.array([r["min_ped_clear"] for r in results])
    return {
        "n": n,
        "reached": sum(r["outcome"] == "reached" for r in results),
        "collisions": sum(r["outcome"] == "collision" for r in results),
        "timeouts": sum(r["outcome"] == "timeout" for r in results),
        "mean_min_clear_m": round(float(clear.mean()), 3),
        "p10_min_clear_m": round(float(np.percentile(clear, 10)), 3),
        "mean_ticks": round(float(np.mean([r["ticks"] for r in results])), 1),
    }


def replay(seeds, models_dir, names=("cv", "model", "int8", "oracle")):
    p = predictors(models_dir)
    out = {n: [] for n in names}
    for s in seeds:
        w = make_world(s)
        for n in names:
            out[n].append(run(w, predictions(w, n, p)))
    return out


def compare(seeds, models_dir):
    runs = replay(seeds, models_dir)
    return {n: summarize(r) for n, r in runs.items()}, runs


def build_site(models_dir, hard_path, results_dir, out_path):
    """Data for the Pages replay: one hard case where cv collided and the model did not, plus the totals."""
    hard = json.loads(Path(hard_path).read_text())
    p = predictors(models_dir)
    pick = None
    flips = {"fixed": 0, "broke": 0, "same": 0}
    for c in hard["cases"]:
        w = make_world(c["seed"])
        a, b = run(w, predictions(w, "cv", p)), run(w, predictions(w, "model", p))
        bad_a, bad_b = a["outcome"] == "collision", b["outcome"] == "collision"
        flips["fixed" if bad_a and not bad_b else "broke" if bad_b and not bad_a else "same"] += 1
        if bad_a and not bad_b and b["outcome"] == "reached" and pick is None:
            pick = (c, w, a, b)
    c, w, a, b = pick
    n = max(a["ticks"], b["ticks"])
    r2 = lambda x: np.round(x, 2).tolist()
    hist = histories(w.gt[:n])
    flat = hist.reshape(-1, hist.shape[2], 2)
    shape = (n, w.gt.shape[1], H, 2)
    data = {
        "seed": c["seed"], "event": c["event"], "goal": list(w.goal), "start": list(w.start[:2]),
        "obstacles": OBST, "pois": POIS, "arena": ARENA, "dt": DT, "robot_r": ROBOT_R, "ped_r": PED_R,
        "peds": r2(w.gt[:n]),
        "cv_pred": r2(cv_predict(flat).reshape(shape)),
        "model_pred": r2(p["model"](flat).reshape(shape)),
        "cv_run": {"outcome": a["outcome"], "xy": r2(a["trace"][:, :2])},
        "model_run": {"outcome": b["outcome"], "xy": r2(b["trace"][:, :2])},
        "flips": flips,
        "predictor": json.loads((Path(results_dir) / "predictor.json").read_text()),
        "replay": json.loads((Path(results_dir) / "replay.json").read_text()),
        "mined": hard["counts"],
    }
    Path(out_path).write_text(json.dumps(data, separators=(",", ":")))
    return flips
