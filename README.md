# fleet-replay

**[Replay page](https://gerardrecinto.github.io/fleet-replay/)**: watch one logged run driven two ways, with each predictor's guess drawn on top.

Mine robot run logs for near misses and collisions, replay them through a C++ planner, and check a learned pedestrian predictor against constant velocity before it ships.

## What it does

1. **Fleet.** 200 simulated runs of a dynamic window planner (C++17) that predicts pedestrians with constant velocity.
2. **Mine.** `fleet/mine.py` keeps the runs with a collision, a stall, a timeout or a near miss (under 0.3 m). Of 200 runs, 86 were kept: 19 collisions, 65 near misses, 2 stalls.
3. **Train.** A small PyTorch MLP learns the correction to constant velocity from 8 steps of history plus position in the arena. Exported to ONNX, checked against PyTorch, and quantized to int8.
4. **Replay.** The same worlds are driven again with each predictor, through the exported ONNX file, not the PyTorch model.
5. **Gate.** `python -m fleet gate` fails if the model is worse than the baseline on held-out error or collides more on fresh worlds.

## Results

Same worlds, same start and goal, only the predictor changes. Collisions out of 300 fresh worlds nobody mined:

| predictor | collisions | reached |
|---|---|---|
| constant velocity | 28 | 270 |
| learned, fp32 ONNX | 10 | 289 |
| learned, int8 ONNX | 13 | 285 |
| oracle (reads the true future, an upper bound) | 4 | 294 |

Prediction error over 1.6 s on held-out worlds: ADE 0.113 m against 0.205 m for constant velocity, FDE 0.232 m against 0.425 m.

On the 86 mined cases the learned model fixed 14 collisions and caused 5 new ones. That set was picked because the baseline struggled, so it flatters the model. The fresh worlds are the fair comparison.

The onnx file is 83 KB (int8: 25 KB). A batch of 10 pedestrians takes about 0.02 ms on a laptop CPU, one machine, one run.

## Run it

Needs Python 3.12 (torch has no 3.14 wheel yet), CMake 3.16+ and a C++17 compiler.

```
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./scripts/demo.sh
```

The script builds the planner, runs the C++ and Python tests, runs the fleet, replays and gates. Trained models are checked in, so it does not retrain. To retrain: `python -m fleet train`.

If the build fails on macOS with a `tapi error` from the linker, your command line tools SDK and linker disagree. Point `SDKROOT` at an older SDK in `/Library/Developer/CommandLineTools/SDKs`.

## Layout

```
cpp/        planner (dwa.hpp), scenario loader, CLI, tests
fleet/      world, predictors, ONNX export, mining, replay, CLI
tests/      pytest
models/     predictor.onnx, predictor.int8.onnx
results/    numbers behind the tables above
docs/       the Pages site
```

The planner and Python talk through a plain text scenario file: start, goal, obstacles, where pedestrians were, and what the predictor expects at each tick. That keeps the C++ side free of any model runtime.

## Choices

- **Learn the correction, not the path.** The MLP predicts what constant velocity gets wrong. Cost: it cannot be better than a clean baseline by much on easy motion. Flip to predicting paths directly if the baseline stops being a useful anchor.
- **Dynamic window planner, not a learned policy.** It is easy to read and its failures are easy to replay. Cost: it only looks 1.6 s ahead and picks one constant command per rollout.
- **Gate on fresh worlds as well as mined ones.** Mined cases are selected against the baseline, so any new predictor looks good on them.
- **Int8 stays optional.** It is 3 times smaller but collided more (13 against 10) in this run. The difference is small for 300 worlds, so I would not draw a conclusion from it.

## What is and is not verified

- Verified here: C++ tests, pytest, the full demo, ONNX against PyTorch (max difference under 1e-6), the Pages site in a browser.
- Synthetic only. Pedestrians walk between six fixed points and avoid three fixed obstacles. They replay from the log, so they never react to the robot.
- Not here: ROS 2, SLAM, a real robot, a GPU, TensorRT. Latency is CPU only.
- Collision counts are small numbers. 28 against 10 out of 300 is a clear gap, 10 against 13 is not.

MIT license.
