#!/usr/bin/env bash
set -euo pipefail
formal=$(cd "$(dirname "$0")/.." && pwd)
cd "$formal"
if (( $# )); then
    echo "usage: $0" >&2
    exit 2
fi

lake build --wfail AkitaModel +tests.Meta.AxiomAudit:olean \
    +ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition:olean \
    +ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint:olean
rm -rf "$formal/.lake/akita-fresh-olean"
mkdir "$formal/.lake/akita-fresh-olean"
native="$formal/akita296/native"
python3 "$native/project_control.py" "$native/verify_on_state.json.xz" "$formal/.lake/akita-fresh-olean/Fresh24NativeOrder.lean"
cmp "$formal/.lake/akita-fresh-olean/Fresh24NativeOrder.lean" "$formal/akita296/Fresh24NativeOrder.lean"
python3 "$native/suffix/project_suffix.py" "$native/suffix/suffix.json.xz" "$formal/.lake/akita-fresh-olean/Fresh24SuffixMoves.lean"
cmp "$formal/.lake/akita-fresh-olean/Fresh24SuffixMoves.lean" "$formal/akita296/Fresh24SuffixMoves.lean"
python3 "$native/suffix/project_loop.py" "$native/suffix/suffix.json.xz" "$formal/.lake/akita-fresh-olean/Fresh24SuffixIteration.lean"
cmp "$formal/.lake/akita-fresh-olean/Fresh24SuffixIteration.lean" "$formal/akita296/Fresh24SuffixIteration.lean"
bash "$native/terminal-queries/check.sh"
lake env python3 -B "$formal/akita296/certificate/check.py"
LEAN_PATH="$formal/.lake/akita-fresh-olean" bash scripts/check_current_imports.sh DirectProofBytes CreateExtraction
