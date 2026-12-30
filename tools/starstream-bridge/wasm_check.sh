#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$(cd "${1:?Pass the bridge output directory}" && pwd)
cd "$src/../../formal"
python3 "$src/event_params.py" > "$out/EventParams.lean"
cp lakefile.toml "$out/wasm.toml"
cat >> "$out/wasm.toml" <<CONF

[[lean_lib]]
name = "EventParams"
srcDir = "$out"

[[lean_lib]]
name = "EventCompression"
srcDir = "$src"

[[lean_lib]]
name = "WasmOpening"
srcDir = "$src"

[[lean_lib]]
name = "WasmTemplate"
srcDir = "$src"

[[lean_lib]]
name = "WasmProjection"
srcDir = "$src"

[[lean_exe]]
name = "bridge-wasm"
srcDir = "$src"
root = "WasmFiles"
CONF
lake -f "$out/wasm.toml" build --wfail bridge-wasm
.lake/build/bin/bridge-wasm "$out/case16" "$out/probe" "$out/guest"
