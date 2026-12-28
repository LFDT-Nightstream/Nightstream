#!/bin/bash
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
harness=$(cd "${1:?pass the extracted evidence directory}/experiment/harness" && pwd)
live=$(cd "${2:?pass a completed experiment directory}/live" && pwd)
tmpdir=$(mktemp -d)
trap 'rm -rf "$tmpdir"' EXIT
printf '#!/bin/bash\nexport HOME=%q PATH=%q WHITEOUT_LEAN=%q\nexec %q "$@"\n' \
    "$HOME" "$PATH" "$scripts/bridge.sh" "$live/parallel" >"$tmpdir/ledger"
chmod +x "$tmpdir/ledger"
export PYTHONDONTWRITEBYTECODE=1 POOL_SIZE=8
unset PYTHONOPTIMIZE
python3 "$harness/check_binding.py" "$tmpdir/ledger" "$live/results"
python3 "$harness/matched_evaluation.py" "$tmpdir/ledger" "$live/results"
