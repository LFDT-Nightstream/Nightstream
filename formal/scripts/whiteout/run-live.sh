#!/bin/bash
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
night=$(cd "$scripts/../../.." && pwd)
evidence=$(cd "${1:?pass the extracted evidence directory}" && pwd)
star=$(cd "${2:?pass a Starstream checkout}" && pwd)
output=${3:?pass an unused experiment directory}
(cd "$night/formal" && lake build --wfail +tests.Whiteout)
PATCHES_ONLY=1 bash "$evidence/experiment/reproduce.sh" "$night" "$star" "$output"
live=$(cd "$output/live" && pwd)
bash "$scripts/install.sh" "$live"
RUSTUP_TOOLCHAIN=1.99.1 bash "$live/parallel-build.sh"
python3 "$scripts/live.py" "$live/parallel" "$live/results"
