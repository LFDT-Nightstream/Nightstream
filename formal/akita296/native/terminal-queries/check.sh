#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 "$here/project.py" "${1:-$here/recover.json.xz}" "$work/Paths.lean"
cmp "$work/Paths.lean" "$here/Paths.lean"
cp "$here/TerminalQueries.lean" "$work/"
cd "$here/../../.."
lake build --wfail +tests.Meta.AxiomAudit:olean +NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun:olean
lake env bash -eu -c '
  cd "$1"
  export LEAN_PATH="$1:$LEAN_PATH"
  lean -DElab.async=false -DwarningAsError=true -o Paths.olean Paths.lean
  lean -DElab.async=false -DwarningAsError=true -o TerminalQueries.olean TerminalQueries.lean
' bash "$work" > "$work/axioms.txt"
diff -u "$here/axioms.txt" "$work/axioms.txt"
cat "$work/axioms.txt"
