#!/usr/bin/env python3
"""Check Lean's big memory blocks against the SHA-256 that vectors/memory_package/blocks.json
records, by emitting them again.

Usage:  python3 vectors/memory_blocks_check.py [NAME ...]    emit every recorded block, or the
                                                             named ones, and compare
        python3 vectors/memory_blocks_check.py --write step NAME WIDTH STEPS
        python3 vectors/memory_blocks_check.py --write close NAME WIDTH
        python3 vectors/memory_blocks_check.py --write segment-close NAME WIDTH
                                                             emit one whole-run block and record
                                                             it as NAME-step, NAME-close or
                                                             NAME-segment-close

`pgl-memory-run step NAME WIDTH DIR STEPS`, `pgl-memory-run close NAME WIDTH DIR` and
`pgl-memory-run segment-close NAME WIDTH DIR` (Implementation/Export/Circuits/MemoryRunVectors.lean)
write DR-037's whole-run step block of STEPS Nebula steps into DIR/step/, its close block into
DIR/close/ or DR-038's segment close block into DIR/segment_close/ of the geometry NAME, with the
free application of WIDTH state words: `ccs.bin`, `witness.bin`, `next.bin` and `step_NAME.json`,
`close_NAME.json` or `segment_close_NAME.json`. No block depends on a plan's images. Starstream's
blocks are too large to commit, so the record holds, for each block, its run (`step`, `close` or
`segment-close`), its geometry, its steps when given, its emit command and each file's size and
SHA-256, by its path under DIR.
The script runs formal/.lake/build/bin/pgl-memory-run, which `lake build pgl-memory-run` builds
from formal/, into a temporary directory, hashes what it wrote, then deletes it, and prints the
emitter's time and peak resident set. The check exits 1 on a changed, missing or unlisted file.

Run `--write` only when you intend to change a block, then `python3 vectors/manifest.py --write`,
since the manifest pins the record.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "memory_package" / "blocks.json"
FORMAL = HERE.parent / "formal"
EMITTER = FORMAL / ".lake" / "build" / "bin" / "pgl-memory-run"
SCHEMA = "pgl-vectors/memory_package/blocks/v1"


def fail(msg):
    print(f"memory_blocks: {msg}", file=sys.stderr)
    sys.exit(1)


def arguments(block):
    """The emitter and its arguments, DIR standing for the output directory."""
    tail = [] if block.get("steps") is None else [str(block["steps"])]
    return EMITTER, [block["run"], block["geometry"], str(block["width"]), "DIR"] + tail


def command(block):
    emitter, args = arguments(block)
    return " ".join(["lake exe", emitter.name] + args)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def run(argv):
    """Runs the emitter; returns its exit status, seconds and peak resident set in bytes."""
    start = time.monotonic()
    child = subprocess.Popen(argv, cwd=FORMAL)
    _, status, usage = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    return child.returncode, time.monotonic() - start, peak


def emit(block):
    """Each file the emitter writes for the block, by its path under the output directory: its
    size and SHA-256."""
    name = block["name"]
    emitter, args = arguments(block)
    if not emitter.exists():
        fail(f"{emitter} is missing; run lake build {emitter.name} from formal/ first")
    with tempfile.TemporaryDirectory(prefix=f"pgl-memory-{name}-") as tmp:
        status, seconds, peak = run([str(emitter)] + [tmp if a == "DIR" else a for a in args])
        if status != 0:
            fail(f"{command(block)} exited with status {status}")
        files = {p.relative_to(tmp).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                 for p in sorted(Path(tmp).rglob("*")) if p.is_file()}
    print(f"{name}: emitted in {seconds:.0f} s at a peak resident set of {peak / 1e9:.2f} GB, "
          f"then hashed", flush=True)
    return files


def load():
    record = json.loads(RECORD.read_text())
    if record.get("schema") != SCHEMA:
        fail(f"{RECORD.name}'s schema is not {SCHEMA}")
    for block in record["blocks"]:
        if block.get("run") not in ("step", "close", "segment-close"):
            fail(f"{block['name']} is not a whole-run step, close or segment close block")
        want = command(block)
        if block["name"] != f"{block['geometry']}-{block['run']}":
            fail(f"{block['name']} is not named after its geometry and block")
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


def write(block):
    record = load() if RECORD.exists() else {"schema": SCHEMA, "blocks": []}
    name = block["name"]
    block |= {"command": command(block), "files": emit(block)}
    record["blocks"] = sorted([b for b in record["blocks"] if b["name"] != name] + [block],
                              key=lambda b: b["name"])
    RECORD.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {name} into {RECORD.relative_to(HERE.parent)}")


def main(argv):
    if argv[:1] == ["--write"]:
        kind, rest = argv[1] if len(argv) > 1 else None, argv[2:]
        sizes = {"step": (3,), "close": (2,), "segment-close": (2,)}.get(kind, ())
        if len(rest) not in sizes or not all(a.isdigit() for a in rest[1:]):
            print(__doc__, file=sys.stderr)
            return 2
        block = {"name": f"{rest[0]}-{kind}", "run": kind, "geometry": rest[0],
                 "width": int(rest[1])}
        if len(rest) > 2:
            block["steps"] = int(rest[2])
        write(block)
        return 0
    if any(a.startswith("-") for a in argv):
        print(__doc__, file=sys.stderr)
        return 2
    blocks = {b["name"]: b for b in load()["blocks"]}
    unknown = [n for n in argv if n not in blocks]
    if unknown:
        fail(f"{', '.join(unknown)} not in {RECORD.name}, which has {', '.join(blocks)}")
    ok = [compare(blocks[n], emit(blocks[n])) for n in argv or blocks]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
