#!/usr/bin/env python3
"""Check Lean's big memory blocks against the SHA-256 that vectors/memory_package/blocks.json
records, by emitting them again.

Usage:  python3 vectors/memory_blocks_check.py [NAME ...]    emit every recorded block, or the
                                                             named ones, and compare
        python3 vectors/memory_blocks_check.py --write NAME WIDTH [STEPS]
                                                             emit one block and record it

`pgl-memory-package NAME WIDTH DIR [STEPS]` (Implementation/Export/Circuits/MemoryPackageVectors.lean) writes into DIR the
memory block of the geometry NAME, with the free application of WIDTH state words: `ccs.bin`,
`witness.bin`, `next.bin` and `memory_NAME.json`. The block is of a segment's N Nebula steps, or
of STEPS when given: Medium and Large are recorded at 1, a Nebula step an IVC step (DR-033, item
7). Starstream's blocks are too large to commit, so the record
holds, for each block, its steps when given, its emit command and each file's size and SHA-256.
The script runs formal/.lake/build/bin/pgl-memory-package, which `lake build pgl-memory-package`
builds from formal/, into a temporary directory, hashes what it wrote, then deletes it. The check exits 1 on a changed, missing or unlisted file.

A block takes Lean 3 to 4.5 minutes at a peak of 6 to 8 GB (vectors/README.md), so CI runs this
check in a scheduled job, not on every push. Run `--write` only when you intend to change a block,
then `python3 vectors/manifest.py --write`, since the manifest pins the record.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "memory_package" / "blocks.json"
FORMAL = HERE.parent / "formal"
EMITTER = FORMAL / ".lake" / "build" / "bin" / "pgl-memory-package"
SCHEMA = "pgl-vectors/memory_package/blocks/v1"


def fail(msg):
    print(f"memory_blocks: {msg}", file=sys.stderr)
    sys.exit(1)


def command(name, width, steps=None):
    tail = "" if steps is None else f" {steps}"
    return f"lake exe pgl-memory-package {name} {width} DIR{tail}"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def emit(name, width, steps=None):
    """Each file the emitter writes for the block, by name: its size and SHA-256."""
    if not EMITTER.exists():
        fail(f"{EMITTER} is missing; run lake build pgl-memory-package from formal/ first")
    with tempfile.TemporaryDirectory(prefix=f"pgl-memory-{name}-") as tmp:
        start = time.monotonic()
        tail = [] if steps is None else [str(steps)]
        done = subprocess.run([str(EMITTER), name, str(width), tmp] + tail, cwd=FORMAL)
        if done.returncode != 0:
            fail(f"{command(name, width, steps)} exited with status {done.returncode}")
        files = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                 for p in sorted(Path(tmp).iterdir())}
    print(f"{name}: emitted and hashed in {time.monotonic() - start:.0f} s", flush=True)
    return files


def load():
    record = json.loads(RECORD.read_text())
    if record.get("schema") != SCHEMA:
        fail(f"{RECORD.name}'s schema is not {SCHEMA}")
    for block in record["blocks"]:
        want = command(block["name"], block["width"], block.get("steps"))
        if block["command"] != want:
            fail(f"{block['name']}'s command is not {want!r}")
    return record


def compare(block, have):
    want = block["files"]
    bad = [f"changed: {f}, {have[f]['bytes']} bytes, {have[f]['sha256']}"
           for f in sorted(want.keys() & have.keys()) if want[f] != have[f]]
    bad += [f"missing: {f}" for f in sorted(want.keys() - have.keys())]
    bad += [f"unlisted: {f}" for f in sorted(have.keys() - want.keys())]
    for line in bad:
        print(f"{block['name']}: {line}", file=sys.stderr)
    if not bad:
        print(f"{block['name']}: {len(have)} files match", flush=True)
    return not bad


def write(name, width, steps=None):
    record = load() if RECORD.exists() else {"schema": SCHEMA, "blocks": []}
    block = {"name": name, "width": width}
    if steps is not None:
        block["steps"] = steps
    block |= {"command": command(name, width, steps), "files": emit(name, width, steps)}
    record["blocks"] = sorted([b for b in record["blocks"] if b["name"] != name] + [block],
                              key=lambda b: b["name"])
    RECORD.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {name} into {RECORD.relative_to(HERE.parent)}")


def main(argv):
    if argv[:1] == ["--write"]:
        if len(argv) not in (3, 4) or not all(a.isdigit() for a in argv[2:]):
            print(__doc__, file=sys.stderr)
            return 2
        write(argv[1], *map(int, argv[2:]))
        return 0
    if any(a.startswith("-") for a in argv):
        print(__doc__, file=sys.stderr)
        return 2
    blocks = {b["name"]: b for b in load()["blocks"]}
    unknown = [n for n in argv if n not in blocks]
    if unknown:
        fail(f"{', '.join(unknown)} not in {RECORD.name}, which has {', '.join(blocks)}")
    ok = [compare(blocks[n], emit(n, blocks[n]["width"], blocks[n].get("steps")))
          for n in argv or blocks]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
