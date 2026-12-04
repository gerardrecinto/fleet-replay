import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def cmd_train(a):
    from . import export, predict
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    model, stats = predict.train(range(a.train_worlds), range(1000, 1000 + a.test_worlds), epochs=a.epochs)
    export.export(model, models / "predictor.onnx")
    export.quantize(models / "predictor.onnx", models / "predictor.int8.onnx")
    x, _, _ = predict.dataset(range(1000, 1004))
    stats["export"] = export.report(model, models / "predictor.onnx", models / "predictor.int8.onnx", x[:256])
    predict.save_json(ROOT / "results" / "predictor.json", stats)
    print(json.dumps(stats, indent=2))


def cmd_fleet(a):
    from . import replay
    cases, counts = replay.gen_and_mine(a.runs, ROOT / "models")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "hard_cases.json").write_text(json.dumps({"counts": counts, "cases": cases}, indent=2) + "\n")
    print(json.dumps(counts))


def cmd_replay(a):
    from . import predict, replay
    hard = json.loads((ROOT / "results" / "hard_cases.json").read_text())["cases"]
    hard_seeds = [c["seed"] for c in hard]
    fresh_seeds = [replay.FRESH_BASE + i for i in range(a.fresh)]
    out = {}
    for name, seeds in (("hard_cases", hard_seeds), ("fresh_worlds", fresh_seeds)):
        summary, _ = replay.compare(seeds, ROOT / "models")
        out[name] = summary
    predict.save_json(ROOT / "results" / "replay.json", out)
    print(json.dumps(out, indent=2))


def cmd_site(a):
    from . import replay
    flips = replay.build_site(ROOT / "models", ROOT / "results" / "hard_cases.json", ROOT / "results", ROOT / "docs" / "data.json")
    print("hard cases, cv collided vs model:", flips)


def cmd_gate(a):
    p = json.loads((ROOT / "results" / "predictor.json").read_text())
    r = json.loads((ROOT / "results" / "replay.json").read_text())
    problems = []
    if p["model_ade"] > p["cv_ade"]:
        problems.append(f"model ADE {p['model_ade']:.3f} m is worse than constant velocity {p['cv_ade']:.3f} m")
    if p["export"]["fp32_max_abs_diff_vs_torch"] > 1e-4:
        problems.append("onnx output differs from torch by more than 1e-4")
    fresh = r["fresh_worlds"]
    if fresh["model"]["collisions"] > fresh["cv"]["collisions"]:
        problems.append("model collides more than constant velocity on fresh worlds")
    if problems:
        print("GATE FAILED")
        for line in problems:
            print(" -", line)
        sys.exit(1)
    print("gate ok")


def main():
    ap = argparse.ArgumentParser(prog="fleet")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the predictor, export ONNX, write results/predictor.json")
    t.add_argument("--train-worlds", type=int, default=60)
    t.add_argument("--test-worlds", type=int, default=15)
    t.add_argument("--epochs", type=int, default=30)
    t.set_defaults(fn=cmd_train)
    f = sub.add_parser("fleet", help="run the fleet with the cv predictor and mine hard cases")
    f.add_argument("--runs", type=int, default=200)
    f.set_defaults(fn=cmd_fleet)
    r = sub.add_parser("replay", help="replay hard cases and fresh worlds with each predictor")
    r.add_argument("--fresh", type=int, default=300)
    r.set_defaults(fn=cmd_replay)
    sub.add_parser("site", help="write docs/data.json for the replay page").set_defaults(fn=cmd_site)
    sub.add_parser("gate", help="fail if the model is not better than the baseline").set_defaults(fn=cmd_gate)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
