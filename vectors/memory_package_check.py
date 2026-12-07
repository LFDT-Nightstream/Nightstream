#!/usr/bin/env python3
"""Check vectors/memory_package/, DR-029's memory block of the first test plan and its golden
segment, with DR-033's memory check of three independent copies over F (a 42-word carry) and the
block of a segment's N Nebula steps (DR-033's item 7, N = 2 here), with an implementation
independent of Lean's.

Usage:  python3 vectors/memory_package_check.py           check the package
        python3 vectors/memory_package_check.py --pack    compress the binary files
                                                          `lake exe pgl-memory-package` wrote, then
                                                          check the package

`--pack` keeps a compressed file whose content equals the new binary file, so the manifest's
SHA-256 of the compressed files changes only when the content does.

`memory_v1.json` names five files of 8-byte little-endian words, each compressed with xz, in
DR-018's package encodings (see lane_package_check.py):

* `ccs.bin.xz`: `ccsWords` of the memory block's CCS on its local columns: column 0 is 1,
  columns 1 to 4 hold z_i, 5 to 8 z_{i+1}, 9 onwards the block's witness words and then the
  checks' columns. The block's words are its N + 1 carries, then each step's memory words past its
  carries, then its N + 1 application states, then each step's private words (Lean's
  `Words.chained`): step k's input carry and state are step k - 1's output carry and state.
* `witness.bin.xz`: the prover's batches of the checks, on the block's local columns, the first
  starting after the witness words.
* `next.bin.xz`: the four forms of z_{i+1} on the block's local columns, each its constant, its
  term count, then each term's column and coefficient.
* `step0.bin.xz`: the golden segment's local assignment, its one IVC step.

`joined_pad.json` names a sixth, `joined_pad.bin.xz`: Rust's joined cells (Lean's
`MemoryApp.joinCells`) of a copy a step of one row `pad * pad = pad` on that step's operation slot
0's pad, in each matrix its cell count, then each cell's row, column and value. Rust's joined
attachment must give them cell for cell.

`memory_v1.json`'s `spans` are the runs of the block's own columns by span, from local column 9, as
Lean's `MemoryApp.spans` gives them: `lane` for each step's bit words (every operation and scan
slot's words, the timestamp and segment bits), `field` for every other column, a field value on 41
lanes.

The check reads the CCS, runs the prover's batches from the segment's first 9 + block_count
columns and compares the result with its assignment word for word, checks that the forms read
neither state and give z_{i+1}, checks every row of the block, that the segment opens on its first
step and closes on its last, that z_i is Poseidon2's state digest of the first step's input words
and z_{i+1} of the last step's output words, and that each step's input carry and state are the
step before it's output carry and state. It checks that the span runs tile the own columns, that the
`lane` runs are each step's words from the first operation slot to the last segment bit in `layout`,
and that each of their columns holds 0 or 1, as `MemoryApp.spans_fit` proves of every valid
witness. It rebuilds the joined cells from `ccs.bin`'s cells and the pad's row, the memory block's
in each matrix and then a copy a step, copy k on step k's pad and on row k after the block's used
rows, and checks that `joined_pad.bin` holds exactly them, that they are in row order, by column
within a row, nonzero, on the joined block's local columns and used rows, and that every joined row
holds, as `MemoryApp.padCells_valid` proves of every valid witness.
"""
import json
import lzma
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import package_common_check as pc  # noqa: E402

DIR = HERE / "memory_package"
META = "memory_v1.json"
JOINED = "joined_pad.json"
NAMES = ["ccs", "witness", "next", "step0", "joined_pad"]
Q = pc.Q


def fail(msg):
    print(f"memory_package: {msg}")
    sys.exit(1)


def pack():
    for name in NAMES:
        raw = DIR / f"{name}.bin"
        if not raw.exists():
            fail(f"{raw.name} is missing; run lake exe pgl-memory-package first")
        out = DIR / f"{name}.bin.xz"
        data = raw.read_bytes()
        if out.exists() and lzma.decompress(out.read_bytes()) == data:
            print(f"kept {out.relative_to(HERE.parent)}, its content unchanged")
        else:
            out.write_bytes(lzma.compress(data, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
            print(f"wrote {out.relative_to(HERE.parent)}")
        raw.unlink()


def load(name):
    return pc.words(lzma.decompress((DIR / f"{name}.bin.xz").read_bytes()))


def absorb_blocks(blocks):
    """The memory transcript's state after each block, its length first, in rate chunks of 12."""
    st = [0] * 16
    for b in blocks:
        xs = [len(b) % Q] + list(b)
        for c in range(0, len(xs), 12):
            chunk = xs[c:c + 12]
            st = [(st[i] + (chunk[i] if i < len(chunk) else 0)) % Q for i in range(16)]
            st = pc.run_perm(st)[1]
    return st


def text_words(text):
    return [ord(ch) for ch in text]


def state_digest(app, carry):
    return absorb_blocks([text_words("ProtogaLattice/Nebula/v1/state"), app, carry])[:4]


def next_forms(ws, width):
    """The four forms of z_{i+1}: (constant, [(column, coefficient)]), each column past the states."""
    forms, at = [], 0
    for _ in range(4):
        const, n = ws[at], ws[at + 1]
        terms = [(ws[at + 2 + 2 * t], ws[at + 3 + 2 * t]) for t in range(n)]
        at += 2 + 2 * n
        if any(c < 9 or c >= width for c, _ in terms):
            fail("a form of z_(i+1) reads a state or a column past the block's")
        forms.append((const, terms))
    if at != len(ws):
        fail("next.bin has words after its four forms")
    return forms


def chained(lay, n, k, w):
    """Step k's word w in the block of n steps, Lean's `Words.chained`."""
    m, width, aux = lay["memory_count"], lay["app_width"], lay["app_aux"]
    if w < 84:
        return w + 42 * k
    if w < m:
        return w + 42 * (n - 1) + (m - 84) * k
    if w < m + 2 * width:
        return w + 42 * (n - 1) + (m - 84) * (n - 1) + width * k
    return w + 42 * (n - 1) + (m - 84) * (n - 1) + width * (n - 1) + aux * k


def check_spans(meta, z):
    """The span runs tile the own columns, the lane runs are each step's bit words, and they hold
    bits."""
    lay, width, n = meta["layout"], meta["block"]["width"], meta["layout"]["steps"]
    runs = [(r["span"], r["start"], r["len"]) for r in meta["spans"]]
    at = 9
    for span, start, k in runs:
        if span not in ("lane", "field") or start != at or k <= 0:
            fail(f"the span run {(span, start, k)} does not follow column {at}")
        at += k
    if at != width:
        fail(f"the span runs end at column {at}, the block at {width}")
    lanes = [(start, k) for span, start, k in runs if span == "lane"]
    count = lay["ops_products"] - lay["ops"]
    bits = [(9 + chained(lay, n, k, lay["ops"]), count) for k in range(n)]
    if lanes != bits:
        fail(f"the lane runs {lanes} are not each step's bit words {bits}")
    bad = [c for start, k in bits for c in range(start, start + k) if z[c] not in (0, 1)]
    if bad:
        fail(f"the lane columns {bad[:5]} do not hold bits")
    return n * count, width - 9 - n * count


def check_joined(meta, mats, z):
    """joined_pad.bin is the memory block's cells, then a copy a step of the pad's row, copy k on
    step k's pad and on row k after the block's used rows, and the joined cells meet the
    assembler's invariants and hold."""
    lay, blk, n = meta["layout"], meta["block"], meta["layout"]["steps"]
    j = json.loads((DIR / JOINED).read_text())
    if j["files"] != {"cells": "joined_pad.bin.xz"}:
        fail(f"{JOINED} names {j['files']}")
    used, k, pad = blk["used_rows"], blk["own_columns"], 9 + lay["ops"]
    copies = [(used + c, 9 + chained(lay, n, c, lay["ops"]), 1) for c in range(n)]
    want = [list(zip(*m)) + (copies if l != 3 else []) for l, m in enumerate(mats)]
    got = pc.parse_region(load("joined_pad"))
    if got != want:
        fail("joined_pad.bin is not ccs.bin's cells and then a copy of the pad's row a step")
    app = j["app"]
    if j["memory"] != {"own_columns": k, "used_rows": used} or app["own_columns"] != 0 or \
            app["used_rows"] != 1 or app["cells"] != [[[0, pad, 1]]] * 3 + [[]] or app["copies"] != n:
        fail(f"{JOINED}'s memory block or pad's row is not the package's")
    if (j["own_columns"], j["used_rows"]) != (k, used + n) or j["cell_counts"] != [len(m) for m in got]:
        fail(f"{JOINED}'s sizes are not its cells'")
    width = 9 + j["own_columns"]
    for m in got:
        if any(not (0 < v < Q and c < width and r < j["used_rows"]) for r, c, v in m) or \
                any((a[0], a[1]) >= (b[0], b[1]) for a, b in zip(m, m[1:])):
            fail("the joined cells are not in order, nonzero, on the joined block's columns and rows")
    parts = [[tuple(zip(*m))] if m else [] for m in got]
    bad = pc.failing_rows(parts, z, j["used_rows"])
    if bad:
        fail(f"{len(bad)} joined rows fail, from {bad[:5]}")
    return sum(len(r) for r, _, _ in mats), sum(len(m) for m in got) - sum(len(r) for r, _, _ in mats), \
        j["used_rows"]


def check(meta):
    lay, blk = meta["layout"], meta["block"]
    if lay["carry_words"] != 42:
        fail(f"the carry has {lay['carry_words']} words, not DR-033's 42")
    n = lay["steps"]
    if n != meta["geometry"]["n"]:
        fail(f"the block holds {n} steps, not the segment's {meta['geometry']['n']}")
    count, block_count, start = lay["count"], lay["block_count"], lay["checks_start"]
    if block_count != count + (n - 1) * (count - 42 - lay["app_width"]) or start != 9 + block_count:
        fail("the block's words are not a step's and each later step's but its input words, or the "
             "checks do not start after them")
    size = blk["size"]
    mats = pc.check_ccs("the memory block", load("ccs"), size)
    parts = [[m] for m in mats]
    witness = load("witness")
    forms = next_forms(load("next"), blk["width"])
    golden = meta["golden"]
    if len(golden) != 1:
        fail(f"the golden segment has {len(golden)} IVC steps, not one")
    g = golden[0]
    z = list(load("step0"))
    if len(z) != blk["width"] or z[0] != 1:
        fail(f"the assignment has {len(z)} words, or column 0 is not 1")
    if z[1:5] != pc.ints(g["z_in"]) or z[5:9] != pc.ints(g["z_out"]):
        fail("the segment's states are not the metadata's")
    env = z[:5] + [0] * 4 + z[9:start] + [0] * (blk["width"] - start)
    batches = pc.run_witness(witness, env)
    env[5:9] = [(c + sum(a * env[col] for col, a in terms)) % Q for c, terms in forms]
    if env != z:
        first = next(k for k in range(len(z)) if env[k] != z[k])
        fail(f"the batches give column {first} another value than the assignment")
    bad = pc.failing_rows(parts, z + [0] * (size - len(z)), size)
    if bad:
        fail(f"{len(bad)} rows of the block fail, from {bad[:5]}")
    words = z[9:start]
    step = [[words[chained(lay, n, k, w)] for w in range(count)] for k in range(n)]
    def region(k, key, length):
        return step[k][lay[key]:lay[key] + length]
    width, cw = lay["app_width"], lay["carry_words"]
    for k in range(1, n):
        if region(k, "carry_in", cw) != region(k - 1, "carry_out", cw) or \
                region(k, "app_in", width) != region(k - 1, "app_out", width):
            fail(f"step {k}'s input words are not step {k - 1}'s output words")
    carries = [region(0, "carry_in", cw), region(0, "carry_out", cw), region(n - 1, "carry_out", cw)]
    if carries != [pc.ints(g[key]["words"]) for key in ("carry_in", "carry_mid", "carry_out")]:
        fail("the segment's carry words are not the metadata's")
    if state_digest(region(0, "app_in", width), carries[0]) != z[1:5] or \
            state_digest(region(n - 1, "app_out", width), carries[2]) != z[5:9]:
        fail("z_i or z_(i+1) is not the state digest of the first step's input or the last step's "
             "output words")
    lanes, fields = check_spans(meta, z)
    joined = check_joined(meta, mats, z)
    c0, c2 = g["carry_in"], g["carry_out"]
    if (c0["seg_idx"], c0["idx"]) != (0, meta["geometry"]["n"]) or (c2["seg_idx"], c2["idx"]) != (1, meta["geometry"]["n"]):
        fail("the golden segment does not open on its first step and close on its last")
    print(f"memory_package: {batches} batches fill the block's {blk['width'] - start} columns of checks "
          f"and the forms give z_(i+1), on the golden segment of {n} steps word for word; every one of the "
          f"block's {blk['used_rows']} rows holds; each step's input words are the step before it's output "
          f"words; the states are the state digests of the first step's input and the last step's output "
          f"words; the segment opens and closes; the spans put {lanes} columns on one lane, each a bit, and "
          f"{fields} on a field value's 41; the joined cells of the pad's row are ccs.bin's {joined[0]} cells and "
          f"the copies' {joined[1]}, in order on the joined block's {joined[2]} rows, each of which holds")


def main(argv):
    if argv == ["--pack"]:
        pack()
    elif argv:
        print(__doc__)
        return 2
    check(json.loads((DIR / META).read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
