#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

lake build --wfail
lake env lean tests/Meta/PremiseCensus.lean
python3 scripts/status.py --self-test
python3 scripts/status.py --check
python3 scripts/module_index.py --check
lake exe pgl-memory-run step small 47 "$scratch/replay-step" 1
lake exe pgl-memory-run close small 47 "$scratch/replay-close"
(cd "$scratch" && sha256sum --check -) < artifacts/dr037.sha256
test -s akita296/PrefixComparison.lean
bash scripts/check_fresh_akita.sh
