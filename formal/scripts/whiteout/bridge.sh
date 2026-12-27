#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
exec lake env lean -j2 --run scripts/whiteout/Bridge.lean
