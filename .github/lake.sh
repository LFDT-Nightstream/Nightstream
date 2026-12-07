#!/usr/bin/env bash
# Points `formal/.lake` at a folder this runner keeps between jobs: `lake.sh`, after the checkout.
# `actions/checkout` removes ignored files, so the folder is outside the checkout, as in
# SuperNeo's Lean job (its .github/workflows/ci.yml). Its name carries
# a hash of the toolchain and the manifest, and a folder of any other hash is deleted, so a runner
# holds one. Lake rebuilds only the modules whose inputs changed, and keeps the C it compiled for
# the vector programs, Mathlib's included.
set -euo pipefail
formal="$GITHUB_WORKSPACE/formal"
dir="$RUNNER_WORKSPACE/lake-$(cat "$formal/lean-toolchain" "$formal/lake-manifest.json" | sha256sum | cut -c 1-16)"
find "$RUNNER_WORKSPACE" -mindepth 1 -maxdepth 1 -name 'lake-*' ! -path "$dir" -exec rm -rf {} +
mkdir -p "$dir"
rm -rf "$formal/.lake"
ln -s "$dir" "$formal/.lake"
