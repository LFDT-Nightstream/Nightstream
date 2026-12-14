#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
native=akita296/native
project() {
    python3 "$native/$1.py" "$native/$2.json.xz" "$work/$3.lean"
    cmp "$work/$3.lean" "akita296/$3.lean"
}
project project_control verify_on_state Fresh24NativeOrder
project suffix/project_suffix suffix/suffix Fresh24SuffixMoves
project suffix/project_loop suffix/suffix Fresh24SuffixIteration

python3 -B scripts/check_w24_profile.py
python3 -B scripts/emit_w24_submission.py --check
python3 -B scripts/emit_w24_matrices.py --check
lake build --wfail w24-matrices
lake build --wfail AkitaProofs W24 W24Wire K30 W22
lake env lean -DwarningAsError=true --run scripts/check_w24_registered_schedule.lean
lake env lean -DwarningAsError=true --run scripts/check_w24_ledgers.lean
lake env lean -DwarningAsError=true --run scripts/check_w24_create.lean
lake env lean -DwarningAsError=true --run scripts/check_w24_submission.lean
lake env lean -DwarningAsError=true --run scripts/check_w24_submission.lean --medium
# Lake does not track the Rust schedules and registry read by include_str.
# Lean v4.36.0, src/lean/lake/Lake/Build/Module.lean, Module.recFetchPreSetup.
for unit in Fresh24 Fresh24Registry W22Shapes K30ScheduleV27 K30ScheduleV28 \
    K30ScheduleV29W28 K30ScheduleV29W29 K30ScheduleV30W29 K30ScheduleV30W30; do
    lake env lean -DElab.async=false -DwarningAsError=true -R akita296 "akita296/$unit.lean"
done
bash "$native/terminal-queries/check.sh"
lake env python3 -B akita296/certificate/check.py
