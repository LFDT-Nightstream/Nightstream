#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

config=comparator/comparator_v2key28.json
toolchain=$(<lean-toolchain)
lean_bin="$(lean --print-prefix)/bin"
export PATH="$lean_bin:$PATH"
export LEAN_ABORT_ON_PANIC=1

[[ $(uname -s) == Linux ]]
[[ -x "$lean_bin/leanexport" && -x "$lean_bin/nanoda_bin" ]]
[[ $("$lean_bin/lean" --version) == "Lean (version ${toolchain##*:v},"* ]]
if ! command -v bwrap >/dev/null; then
  echo "Lean comparator requires bubblewrap on the Linux runner" >&2
  exit 1
fi

jq -e '
  .challenge_module == "Challenge.V2Key28" and .solution_module == "Solution.V2Key28" and
  .definition_names == [] and
  .enable_nanoda == true and .external_kernels == null and
  (.permitted_axioms | sort) == (["propext", "Quot.sound", "Classical.choice"] | sort) and
  (.theorem_names | sort) == ([
    "ProtogaLattice.FrozenV2Key28.pinned_step_acceptance",
    "ProtogaLattice.FrozenV2Key28.seeded_witness",
    "ProtogaLattice.FrozenV2Key28.pinned_multi_run_file_acceptance"
  ] | sort)
' "$config" >/dev/null

mkdir -p .lake/comparator
log=.lake/comparator/verification_v2key28.log
"$lean_bin/lake" comparator --config "$config" 2>&1 | tee "$log"
grep -Fxq 'nanoda kernel accepts the solution' "$log"
grep -Fxq 'Lean default kernel accepts the solution' "$log"
grep -Fxq 'Your solution is okay!' "$log"
