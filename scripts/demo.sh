#!/usr/bin/env bash
# Build the planner, run the fleet, mine it, replay it, and gate the predictor. About two minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build
./build/planner_test
python -m pytest -q
python -m fleet fleet --runs 200
python -m fleet replay --fresh 300
python -m fleet gate
