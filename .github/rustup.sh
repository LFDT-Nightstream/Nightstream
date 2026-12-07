#!/usr/bin/env bash
# Installs a Rust toolchain on a self-hosted runner: `rustup.sh <toolchain> [rustup install flags]`.
# Some runners in the pool have no rustup, so it installs rustup into ~/.cargo first, without
# touching the shell profile, as lean.yml installs elan. Some run in a container with a memory cap.
# One rustc on the `protogalattice` crate peaks at 5 GiB (measured), so cargo then runs only as many
# at once as the cap holds.
set -euo pipefail
cargo_bin="${CARGO_HOME:-$HOME/.cargo}/bin"
export PATH="$cargo_bin:$PATH"
if ! command -v rustup > /dev/null; then
  curl -sSfL https://sh.rustup.rs \
    | env -u RUSTUP_TOOLCHAIN sh -s -- -y --no-modify-path --profile minimal --default-toolchain none
fi
echo "$cargo_bin" >> "$GITHUB_PATH"
rustup toolchain install "$@"
cap=/sys/fs/cgroup/memory.max
if [ -r "$cap" ] && [ "$(cat "$cap")" != max ]; then
  jobs=$(($(cat "$cap") / (5 << 30)))
  echo "CARGO_BUILD_JOBS=$((jobs > 1 ? jobs : 1))" >> "$GITHUB_ENV"
fi
