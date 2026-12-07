#!/usr/bin/env bash
set -euo pipefail
formal=$(cd "$(dirname "$0")/.." && pwd)
cd "${1:?pass the path to the pinned formal-math checkout}"/lattices
pin=487d55985d80f85f6b749248c513ec43eae38336
[[ $(git rev-parse HEAD) == "$pin" ]] || { echo "Expected formal-math at $pin" >&2; exit 1; }
git diff --quiet HEAD -- . || { echo "Expected unmodified lattice sources" >&2; exit 1; }
lake build +QL.P02.PartOne.ModuleEnd +QL.Consistency.Turing.Oracle +QL.Consistency.Turing.Program +QL.Quantum.Expand.Passed +QL.Given.Programs.Basic
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
mkdir -p "$out/ProtogaLattice/Spec/"{Parameters,Security/ModuleSIS}
lake env bash -eu -c '
  export LEAN_PATH="$2:$LEAN_PATH"
  for module in Parameters/{Modulus,ModuleSISGame} Security/ModuleSIS/{Wire,Read,Reply,Width,Tapes,ReductionRun}; do
    lean -DwarningAsError=true -DautoImplicit=false -DrelaxedAutoImplicit=false -R "$1" -o "$2/ProtogaLattice/Spec/$module.olean" "$1/ProtogaLattice/Spec/$module.lean"
  done
  lean -DwarningAsError=true -DautoImplicit=false -DrelaxedAutoImplicit=false -R "$1" "$1/scripts/paper2_v1.lean"
' _ "$formal" "$out"
