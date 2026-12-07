#!/usr/bin/env bash
# Puts Python 3.12 first on a self-hosted runner's PATH: `python.sh`, no arguments.
# It unpacks a pinned python-build-standalone build into the runner's tool cache, after checking
# its SHA-256, and needs no root. `actions/setup-python` fails on the macOS runners: its macOS
# builds only run from /Users/runner/hostedtoolcache.
set -euo pipefail
version=3.12.16
release=20261110
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)
    target=aarch64-apple-darwin
    sha256=2f11b8aa3726bdbd87dd9eb76568412faddf4f47e26913fa45d6a2e424972acd ;;
  Linux-x86_64)
    target=x86_64-unknown-linux-gnu
    sha256=6a9e62dad033790aef722dbd370e0ce76ce17b73627ba3ae679f537049350b39 ;;
  Linux-aarch64)
    target=aarch64-unknown-linux-gnu
    sha256=b6a41defec4975d94b4ff1950236e7383e5c02ba40ea48c9ec33c66087a35aab ;;
  *)
    echo "python.sh pins no build for $(uname -sm)" >&2
    exit 1 ;;
esac
cache="${RUNNER_TOOL_CACHE:-$HOME/.cache}"
dir="$cache/cpython-$version-$release-$target"
if [ ! -x "$dir/bin/python3" ]; then
  mkdir -p "$cache"
  tmp="$(mktemp -d "$dir.XXXXXX")"
  trap 'rm -rf "$tmp"' EXIT
  curl -sSfL -o "$tmp/python.tar.gz" \
    "https://github.com/astral-sh/python-build-standalone/releases/download/$release/cpython-$version+$release-$target-install_only_stripped.tar.gz"
  if command -v sha256sum > /dev/null; then
    echo "$sha256  $tmp/python.tar.gz" | sha256sum -c -
  else
    echo "$sha256  $tmp/python.tar.gz" | shasum -a 256 -c -
  fi
  tar -xzf "$tmp/python.tar.gz" -C "$tmp"
  # Runners on one machine can share the cache. The first to finish wins.
  [ -e "$dir" ] || mv "$tmp/python" "$dir"
fi
echo "$dir/bin" >> "$GITHUB_PATH"
"$dir/bin/python3" --version
