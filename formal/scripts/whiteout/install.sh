#!/bin/bash
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
live=$(cd "${1:?pass a fresh, disposable Whiteout experiment live directory}" && pwd)
revision=5658dae258a29b1d407a54559b15ae7ae068dc04
cd "$live"
test -e adapter/src/lib.rs
test ! -e adapter/src/bridge.rs
test ! -e observed-akita
test "$(git -C ../upstream rev-parse HEAD)" = "$revision"
git clone --quiet --no-checkout --no-hardlinks ../upstream observed-akita
git -C observed-akita checkout -q --detach "$revision"
git apply --check "$scripts/bridge.patch"
git apply "$scripts/bridge.patch"
cp "$scripts/bridge.rs" adapter/src/
