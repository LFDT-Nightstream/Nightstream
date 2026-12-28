#!/bin/bash
set -euo pipefail
evidence=$(cd "${1:?pass the extracted Whiteout evidence directory}" && pwd)
cd "$(dirname "$0")/../.."
lake build --wfail +tests.Whiteout
lean=$(lake env which lean)
export LEAN_PATH=$(lake env printenv LEAN_PATH)
check_whiteout() {
    "$lean" -j2 -DwarningAsError=true -DautoImplicit=false -DrelaxedAutoImplicit=false "$@"
}
check_whiteout scripts/whiteout/Inspect.lean
check_whiteout --run scripts/whiteout/Replay.lean
check_whiteout scripts/whiteout/ResidualTest.lean
check_whiteout --run scripts/whiteout/ForkTest.lean
samples=("$evidence"/samples/*.bin)
test "${#samples[@]}" -eq 16
check_whiteout --run scripts/whiteout/NativeTest.lean "$evidence/reference/layout.json" "$evidence/reference/messages.jsonl" "${samples[@]}"
check_whiteout --run scripts/whiteout/Check.lean "${samples[@]}"
check_whiteout --run scripts/whiteout/CheckCompletion.lean "$evidence/reductions" "${samples[@]}"
