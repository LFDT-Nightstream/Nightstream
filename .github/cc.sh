#!/usr/bin/env bash
# Gives a self-hosted Linux runner with no C compiler one: `cc.sh`, in a job that builds Rust.
# Rust links every build script and test binary with `cc`, and the `cc` crate compiles C and C++
# with `cc`, `c++` and `ar`. A runner that has `cc` keeps it. Otherwise this installs conda-forge's
# gcc, binutils and glibc sysroot under the job user's home and puts those three on the PATH. It
# installs OpenSSL's headers too, which cargo-geiger's build needs, and names them in OPENSSL_DIR.
# Every download is pinned: micromamba by the hash below, and each package by its line in
# `cc-<arch>.sha256`, which `sha256sum -c` checks before micromamba unpacks the files offline.
set -euo pipefail
if command -v cc > /dev/null; then
  exit 0
fi
case "$(uname -sm)" in
  'Linux x86_64') arch=x86_64 platform=linux-64 micromamba_sha256=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd ;;
  'Linux aarch64') arch=aarch64 platform=linux-aarch64 micromamba_sha256=3bb56786e21b9b24024f599fe9185b4a59dc3f9f59937a42311ee583adbbb23c ;;
  *) echo "no cc on this runner, and no pinned compiler for $(uname -sm)" >&2; exit 1 ;;
esac
lock="$(cd "$(dirname "$0")" && pwd)/cc-$arch.sha256"
# A changed lock file installs beside the old one. `installed` marks a finished install.
env="$HOME/.conda-cc/$(sha256sum < "$lock" | cut -c 1-16)"
if [ ! -e "$env/installed" ]; then
  rm -rf "$env"
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  curl -sSfL -o "$tmp/micromamba" \
    "https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/micromamba-$platform"
  echo "$micromamba_sha256  $tmp/micromamba" | sha256sum -c --quiet -
  chmod +x "$tmp/micromamba"
  while read -r _ package; do
    curl -sSfL --create-dirs -o "$tmp/$package" "https://conda.anaconda.org/conda-forge/$package"
  done < "$lock"
  (cd "$tmp" && sha256sum -c --quiet "$lock")
  { echo '@EXPLICIT'; sed "s|^[0-9a-f]*  |file://$tmp/|" "$lock"; } > "$tmp/explicit"
  MAMBA_ROOT_PREFIX="$tmp/root" "$tmp/micromamba" create -y -q --offline -p "$env" -f "$tmp/explicit"
  mkdir "$env/cc"
  for tool in cc c++ ar; do
    ln -s "../bin/$arch-conda-linux-gnu-$tool" "$env/cc/$tool"
  done
  touch "$env/installed"
fi
echo "$env/cc" >> "$GITHUB_PATH"
echo "OPENSSL_DIR=$env" >> "$GITHUB_ENV"
