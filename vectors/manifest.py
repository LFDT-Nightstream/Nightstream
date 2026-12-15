#!/usr/bin/env python3
"""Check or rewrite vectors/MANIFEST.sha256, the SHA-256 of the vector artifacts under vectors/.

Usage:  python3 vectors/manifest.py            check the files against the manifest
        python3 vectors/manifest.py --write    rewrite the manifest from the files

The manifest uses the `sha256sum` format, so `shasum -a 256 -c MANIFEST.sha256` run from vectors/
checks it too. The check exits 1 on a changed, missing or unlisted file.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "MANIFEST.sha256"


def digests():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(p for p in ROOT.rglob("*") if p.suffix in {".json", ".xz", ".bin", ".wasm", ".cbor"} and p.is_file())}


def render(entries):
    return "".join(f"{h}  {path}\n" for path, h in sorted(entries.items()))


def parse(text):
    entries = {}
    for line in text.splitlines():
        h, path = line.split("  ", 1)
        entries[path] = h
    return entries


def main(argv):
    if argv == ["--write"]:
        MANIFEST.write_text(render(digests()))
        print(f"wrote {MANIFEST.relative_to(ROOT.parent)}")
        return 0
    if argv:
        print(__doc__, file=sys.stderr)
        return 2
    if not MANIFEST.exists():
        print(f"{MANIFEST} is missing; run with --write", file=sys.stderr)
        return 1
    want, have = parse(MANIFEST.read_text()), digests()
    bad = [f"changed: {p}" for p in sorted(want.keys() & have.keys()) if want[p] != have[p]]
    bad += [f"missing: {p}" for p in sorted(want.keys() - have.keys())]
    bad += [f"unlisted: {p}" for p in sorted(have.keys() - want.keys())]
    for line in bad:
        print(line, file=sys.stderr)
    if bad:
        return 1
    print(f"manifest: {len(have)} files match")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
