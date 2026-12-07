#!/usr/bin/env bash
set -euo pipefail
formal=$(cd "$(dirname "$0")/.." && pwd)
cd "${1:?pass the path to the pinned formal-math checkout}"/lattices
pin=487d55985d80f85f6b749248c513ec43eae38336
[[ $(git rev-parse HEAD) == "$pin" ]] || { echo "Expected formal-math at $pin" >&2; exit 1; }
git diff --quiet HEAD -- . || { echo "Expected unmodified lattice sources" >&2; exit 1; }
lake build +CryptoConsistency.Theorems.Functions
lake env lean -DwarningAsError=true -DautoImplicit=false -DrelaxedAutoImplicit=false "$formal/scripts/formal_math_tm2.lean"
