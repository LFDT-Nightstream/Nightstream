#!/usr/bin/env bash
set -euo pipefail
formal=$(cd "$(dirname "$0")/.." && pwd)
rev=68b0b0d553297d83f1b6fbdd4216a032ce5f9e89
bounded_memory=false
if [[ ${1:-} == --bounded-memory ]]; then
    bounded_memory=true
    shift
fi
checkout=${1:-"$formal/.lake/akita-fresh-superneo"}

if [[ $# -eq 0 && ! -d "$checkout/.git" ]]; then
    git init --quiet "$checkout"
    git -C "$checkout" fetch --depth=1 https://github.com/LFDT-Nightstream/SuperNeo-deprecated.git "$rev"
    git -C "$checkout" checkout --quiet --detach FETCH_HEAD
fi

if [[ $(git -C "$checkout" rev-parse HEAD) != "$rev" ]] ||
    [[ -n $(git -C "$checkout" status --porcelain) ]]; then
    echo "The Akita check requires a clean SuperNeo checkout at $rev." >&2
    exit 1
fi

build_imports() {
    local namespace=$1 module
    local targets=()
    while IFS= read -r module; do
        targets+=("+${module}:olean")
    done < <(sed -nE "s/^import (($namespace)\.[A-Za-z0-9_.]+)$/\1/p" "$formal"/akita296/*.lean | LC_ALL=C sort -u)
    lake build --wfail "${targets[@]}"
}

(cd "$formal" && build_imports ProtogaLattice)
if [[ $bounded_memory == true ]]; then
    build_dir=$(mktemp -d)
    trap 'rm -rf "$build_dir"' EXIT
    git -C "$checkout" archive "$rev" | tar -x -C "$build_dir"
    (cd "$build_dir" && git apply "$formal/scripts/akita-schedule-checks.patch")
    checkout=$build_dir
    cp "$formal/akita296/PglScheduleChecks.lean" "$checkout/formal/nightstream-fprime/"
fi
cd "$checkout/formal/nightstream-fprime"
if [[ ! -d .lake/packages/mathlib/.lake/build ]]; then
    lake exe cache get
fi
build_imports 'NightstreamFPrime|tests'
units=$(awk '
    FNR == 1 { unit = FILENAME; sub(/^.*\//, "", unit); sub(/\.lean$/, "", unit); print unit, unit }
    /^import [A-Za-z0-9_]+$/ { print $2, unit }
' "$formal"/akita296/*.lean | tsort)
mkdir -p "$formal/.lake/akita-fresh-olean"
native="$formal/akita296/native"
python3 "$native/project_control.py" "$native/verify_on_state.json.xz" "$formal/.lake/akita-fresh-olean/Fresh24NativeOrder.lean"
cmp "$formal/.lake/akita-fresh-olean/Fresh24NativeOrder.lean" "$formal/akita296/Fresh24NativeOrder.lean"
python3 "$native/suffix/project_suffix.py" "$native/suffix/suffix.json.xz" "$formal/.lake/akita-fresh-olean/Fresh24SuffixMoves.lean"
cmp "$formal/.lake/akita-fresh-olean/Fresh24SuffixMoves.lean" "$formal/akita296/Fresh24SuffixMoves.lean"
python3 "$native/suffix/project_loop.py" "$native/suffix/suffix.json.xz" "$formal/.lake/akita-fresh-olean/Fresh24SuffixIteration.lean"
cmp "$formal/.lake/akita-fresh-olean/Fresh24SuffixIteration.lean" "$formal/akita296/Fresh24SuffixIteration.lean"
lake env bash -eu -c '
    export LEAN_PATH="$1/.lake/akita-fresh-olean:$LEAN_PATH:$1/.lake/build/lib/lean"
    while IFS= read -r unit; do
        lean -DElab.async=false -DwarningAsError=true -R "$1/akita296" -o "$1/.lake/akita-fresh-olean/$unit.olean" "$1/akita296/$unit.lean"
    done <<< "$2"
    wire="$1/akita296/native/wire-atoms"
    for unit in NativeWire Decoder WordBytes Groups GroupWidths PinnedGroups RegisteredGroups ReadStream AcceptedReplay; do
        lean -DElab.async=false -DwarningAsError=true -R "$wire" -o "$1/.lake/akita-fresh-olean/$unit.olean" "$wire/$unit.lean"
    done
' bash "$formal" "$units"

SUPERNEO_FORMAL="$PWD" bash "$native/terminal-queries/check.sh"
lake env python3 -B "$formal/akita296/certificate/check.py"
