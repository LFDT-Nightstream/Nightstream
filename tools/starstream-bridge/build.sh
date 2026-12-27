#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$(cd "${1:?Pass a scratch directory}" && pwd)
cd "$src/../../formal"
cp lakefile.toml "$out/bridge.toml"
cat >> "$out/bridge.toml" <<EOF

[[lean_exe]]
name = "bridge-replay"
srcDir = "$src"
root = "ReplayFiles"
EOF
lake -f "$out/bridge.toml" build --wfail bridge-replay
