#!/bin/sh
set -eu
target=$1
dir=${2:-artifacts/$target}
bin=target/$(rustc +nightly-2026-09-17 -vV | sed -n 's/^host: //p')/release/$target
[ -x "$bin" ] || { echo "build first: cargo +nightly-2026-09-17 fuzz build $target" >&2; exit 1; }
# The Rust v0 symbol's path segments, joined by `::` (no symbolizer needed).
demangle() {
	perl -ne 'my @p; while (/\G(?:[sB][0-9A-Za-z]*_|(\d+)_?|.)/gc) { if (defined $1) { push @p, substr($_, pos($_), $1); pos($_) += $1 } } print join("::", @p)'
}
for f in "$dir"/*; do
	[ -e "$f" ] || continue
	out=$("$bin" "$f" -malloc_limit_mb=1024 -rss_limit_mb=2048 -timeout=10 2>&1 || true)
	err=$(printf '%s\n' "$out" | grep -m1 -oE 'ERROR: (libFuzzer|AddressSanitizer): .*|panicked at .*' || echo ok)
	frame=$(printf '%s\n' "$out" | grep -oE '_RN[A-Za-z0-9_]*(protogalattice|pgl_arith|pgl_hash|__libfuzzer_sys_run)[A-Za-z0-9_]*' | grep -v 5alloc | head -n1 | demangle || true)
	printf '%s\t%s\t%s\n' "$(basename "$f")" "$err" "$frame"
done
