import os
import numpy as np
import pytest

from fleet import mine, predict, scenario
from fleet.world import H, futures, histories, make_world, sim_peds

needs_planner = pytest.mark.skipif(not os.path.exists(scenario.PLANNER), reason="build fleet_planner first")


def test_world_is_deterministic():
    a, b = make_world(7), make_world(7)
    assert np.array_equal(a.gt, b.gt) and a.start == b.start and a.goal == b.goal
    assert not np.array_equal(a.gt, make_world(8).gt)


def test_pedestrians_stay_in_arena_and_walk_at_human_speed():
    gt = sim_peds(np.random.default_rng(1), 8, 300)
    assert gt.min() >= 0.3 and gt.max() <= 19.7
    speed = np.linalg.norm(np.diff(gt, axis=0), axis=-1) / 0.1
    assert speed.max() <= 1.45


def test_robot_never_spawns_next_to_a_pedestrian():
    for s in range(40):
        w = make_world(s)
        d = np.hypot(w.gt[:30, :, 0] - w.start[0], w.gt[:30, :, 1] - w.start[1]).min()
        assert d > 2.0


def test_history_and_future_line_up_with_the_track():
    gt = make_world(3).gt
    h, f = histories(gt), futures(gt)
    assert np.array_equal(h[50, :, -1], gt[50])
    assert np.array_equal(h[50, :, -2], gt[48])
    assert np.array_equal(f[50, :, 0], gt[52])
    assert np.array_equal(f[-1, :, 3], gt[-1])      # clamped at the end of the log
    assert np.array_equal(h[0, :, 0], gt[0])        # clamped at the start


def test_constant_velocity_is_exact_on_a_straight_walk():
    t = np.arange(40)[:, None] * 0.1
    track = np.concatenate([1.0 * t + 2, 0.5 * t + 3], axis=1)[:, None, :]  # one pedestrian
    h, f = histories(track), futures(track)
    ts = slice(14, 20)
    assert np.allclose(predict.cv_predict(h[ts]), f[ts], atol=1e-9)


def _trace(rows):
    return {"outcome": "reached", "trace": np.array(rows, dtype=float)}


def test_mining_finds_each_kind_and_ignores_clean_runs():
    goal = (10, 0)
    clean = _trace([[i * 0.1, 0, 0, 1.0, 0, 3.0, 9] for i in range(50)])
    assert mine.classify(clean, goal) is None
    near = _trace([[i * 0.1, 0, 0, 1.0, 0, 3.0 if i != 20 else 0.1, 9] for i in range(50)])
    assert mine.classify(near, goal)[:2] == ("near_miss", 20)
    crash = dict(near, outcome="collision")
    assert mine.classify(crash, goal)[0] == "collision"
    stuck = _trace([[1, 0, 0, 0.0, 0, 3.0, 9] for _ in range(50)])
    assert mine.classify(stuck, goal)[:2] == ("stall", mine.STALL_TICKS - 1)


def test_stopping_at_the_goal_is_not_a_stall():
    at_goal = _trace([[10, 0, 0, 0.0, 0, 3.0, 9] for _ in range(60)])
    assert mine.classify(at_goal, (10, 0)) is None


@needs_planner
def test_planner_runs_a_scenario_end_to_end():
    w = make_world(5)
    r = scenario.run(w, scenario.predictions(w, "oracle", {}))
    assert r["outcome"] in ("reached", "timeout", "collision")
    assert len(r["trace"]) == r["ticks"]
    assert np.allclose(r["trace"][0, :2], w.start[:2], atol=1e-3)


@needs_planner
def test_planner_rejects_a_bad_scenario(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("peds 1\nticks 2\ng 0 1 1\n")
    import subprocess
    p = subprocess.run([scenario.PLANNER, str(bad), str(tmp_path / "o.txt")], capture_output=True, text=True)
    assert p.returncode == 1 and "expected one g line per tick" in p.stderr


def test_shipped_onnx_model_beats_constant_velocity_on_unseen_worlds():
    from pathlib import Path
    onnx = Path(__file__).resolve().parent.parent / "models" / "predictor.onnx"
    x, cv, y = predict.dataset(range(2000, 2003))
    model = predict.OnnxPredictor(onnx)
    ade_cv, _ = predict.ade_fde(cv, y)
    ade_m, _ = predict.ade_fde(cv + model.residual(x), y)
    assert ade_m < ade_cv
