#!/usr/bin/env python3
"""Check vectors/memory_run/, DR-037's whole-run step and close blocks of the first test plan and an
honest run of its program, with an implementation independent of Lean's.

Usage:  python3 vectors/memory_run_check.py           check the vectors
        python3 vectors/memory_run_check.py --pack    compress the binary files
                                                      `lake exe pgl-memory-run` wrote, then check
                                                      the vectors

`--pack` keeps a compressed file whose content equals the new binary file, so the manifest's
SHA-256 of the compressed files changes only when the content does.

`memory_run_v1.json` names nine files of 8-byte little-endian words, each compressed with xz, in
DR-018's package encodings (see lane_package_check.py):

* `step_ccs.bin.xz`, `close_ccs.bin.xz`: `ccsWords` of the step block's and the close block's CCS
  on its local columns: column 0 is 1, columns 1 to 4 hold z_i, 5 to 8 z_{i+1}, 9 onwards the
  block's witness words and then the checks' columns. The step block's words are its N + 1
  carries of 28 words, then each step's memory words past its carries, then its N + 1 application
  states, then each step's private words (Lean's `RunWords.chained`). The close block's words are
  the last carry, the IS and then the FS slots, each copy's running IS and FS products, the IS and
  FS chain digests after each chunk, and the final application words (Lean's `CloseWords`).
* `step_witness.bin.xz`, `close_witness.bin.xz`: the prover's batches of the checks, on the
  block's local columns, the first starting after the witness words.
* `step_next.bin.xz`, `close_next.bin.xz`: the four forms of z_{i+1} on the block's local columns.
* `step0.bin.xz`, `step1.bin.xz`, `close.bin.xz`: the run's local assignments, two step blocks of
  two Nebula steps each and the close.

`joined_pad.json` names a tenth, `joined_pad.bin.xz`: Rust's joined cells (Lean's
`RunBlock.joinCells`) of the step block and a copy a step of one row `pad * pad = pad` on that
step's operation slot 0's pad, in each matrix its cell count, then each cell's row, column and
value. The row reads column 9 + 112 of a full step's view, operation slot 0's pad, and copy k
reads the step block's word for step k's pad. Rust's joined attachment must give them cell for
cell.

The check reads each CCS, runs the prover's batches from each assignment's first 9 + words columns
and compares the result with the assignment word for word, checks that the forms read neither state
and give z_{i+1}, and checks every row of each block on its assignment. It reads each Nebula step's
words out of its block and checks that its input and output states are Poseidon2's run state digests
of its input and output words, that each step's input words are the step before it's output words,
that each block starts where the one before it ends, that the carries count the steps and open
the run on the first, and that every carry keeps segment 0 and the opening root `D_init`. It recomputes the plan digest, the ops chain's header and `D_init` from the
geometry and the images, and checks that the run starts at the state digest of the initial state
and the start carry, the public start words. It checks that the close reads the last step's output
carry and application words, that its IS slots are the images and its IS chain root is `D_init`,
that the chain root of its FS slots is the statement's final root and the carry's FS proposal, and
that its output is the claim digest recomputed from the statement's final state, timestamp and root
and `D_init`. The close block holds no `D_init`, so the claim is what binds the run to the images:
the check fails if the claim digest under another initial root, the zero images' or `D_init` with
its first word plus one, is also the close's output.

Each block's `spans` are the runs of its own columns by span, from column 9. The check reads them
with its own layout: they must tile the block's columns, the step block's lane runs must be each
step's operation slots and timestamp bits, the close block's lane run its IS and FS slots, and
every lane column must hold a bit in each of the run's assignments.

The check rebuilds the joined cells from `step_ccs.bin`'s cells and the pad's row, the step block's
in each matrix and then a copy a step, copy k on step k's pad and on row k after the block's used
rows, and checks that `joined_pad.bin` holds exactly them, that they are in row order, by column
within a row, nonzero, on the joined block's local columns and used rows, and that every joined row
holds on each of the run's step blocks, as `RunBlock.padCells_holds` proves of every valid witness.
"""
import json
import lzma
import sys
from pathlib import Path

import package_common_check as pc

HERE = Path(__file__).resolve().parent

DIR = HERE / "memory_run"
META = "memory_run_v1.json"
JOINED = "joined_pad.json"
NAMES = ["step_ccs", "step_witness", "step_next", "close_ccs", "close_witness", "close_next",
         "step0", "step1", "close"]
PACKED = NAMES + ["joined_pad"]
Q = pc.Q
TAG = "ProtogaLattice/Nebula/v1/"
VIEW_PAD = 112


def fail(msg):
    print(f"memory_run: {msg}")
    sys.exit(1)


def pack():
    for name in PACKED:
        raw = DIR / f"{name}.bin"
        if not raw.exists():
            fail(f"{raw.name} is missing; run lake exe pgl-memory-run first")
        out = DIR / f"{name}.bin.xz"
        data = raw.read_bytes()
        if out.exists() and lzma.decompress(out.read_bytes()) == data:
            print(f"kept {out.relative_to(HERE.parent)}, its content unchanged")
        else:
            out.write_bytes(lzma.compress(data, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
            print(f"wrote {out.relative_to(HERE.parent)}")
        raw.unlink()


def load(file):
    return pc.words(lzma.decompress((DIR / file).read_bytes()))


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


def next_forms(ws, width):
    """The four forms of z_{i+1}, each (constant, [(column, coefficient)]) on columns past the
    states."""
    forms, at = [], 0
    for _ in range(4):
        const, n = ws[at], ws[at + 1]
        terms = [(ws[at + 2 + 2 * t], ws[at + 3 + 2 * t]) for t in range(n)]
        at += 2 + 2 * n
        if any(c < 9 or c >= width for c, _ in terms):
            fail("a form of z_(i+1) reads a state or a column past the block's")
        forms.append((const, terms))
    if at != len(ws):
        fail("the forms of z_(i+1) have words after their fourth")
    return forms


def digest(blocks):
    return absorb_blocks(blocks)[:4]


def run_state(app, carry):
    return digest([text_words(TAG + "run"), app, carry])


def claim(app, ts, root, init):
    return digest([text_words(TAG + "claim"), app, [ts], root, init])


def plan_digest(g):
    return digest([text_words(TAG + "plan"),
                   [g[k] for k in ("r", "mu", "w_ts", "b_ops", "b_scan", "n", "s_max")]])


def header(lane, pd):
    return digest([text_words(f"{TAG}header-{lane}"), pd])


def chain(lane, j, d, packed):
    return digest([text_words(f"{TAG}chain-{lane}"), [j] + d, packed])


def bits(x, width):
    return [(x >> k) & 1 for k in range(width)]


def pack_bits(bs):
    """Consecutive chunks of 63 bits, each little-endian; only the last can be shorter."""
    return [sum(b << k for k, b in enumerate(bs[c:c + 63])) for c in range(0, len(bs), 63)]


def memory_root(g, pd, cells):
    """The chain root of a memory's N chunks of B_scan cells, each a value and a stamp."""
    d = header("mem", pd)
    for j in range(g["n"]):
        lane = []
        for value, stamp in cells[j * g["b_scan"]:(j + 1) * g["b_scan"]]:
            lane += bits(value, 32) + bits(stamp, g["w_ts"])
        d = chain("mem", j, d, pack_bits(lane))
    return d


def regions(block):
    """The block's word regions by name, after checking that they tile its words from 0."""
    at, out = 0, {}
    for r in block["regions"]:
        if r["start"] != at or r["len"] < 0:
            fail(f"the region {r['name']} does not follow word {at}")
        out[r["name"]] = (r["start"], r["len"])
        at += r["len"]
    if at != block["layout"]["count"]:
        fail(f"the regions end at word {at}, the words at {block['layout']['count']}")
    return out


def chained(lay, n, k, w):
    """Step k's word w in the block of n steps, Lean's `RunWords.chained`."""
    m, width, aux = lay["memory_count"], lay["app_width"], lay["app_aux"]
    if w < 56:
        return w + 28 * k
    if w < m:
        return w + 28 * (n - 1) + (m - 56) * k
    if w < m + 2 * width:
        return w + 28 * (n - 1) + (m - 56) * (n - 1) + width * k
    return w + 28 * (n - 1) + (m - 56) * (n - 1) + width * (n - 1) + aux * k


def check_spans(what, block, want, zs):
    """The span runs tile the block's own columns from column 9, its lane runs are `want`, each a
    first column and a length, and every lane column holds a bit in each assignment of `zs`.
    Returns the lane columns."""
    runs = [(r["span"], r["start"], r["len"]) for r in block["spans"]]
    at = 9
    for span, start, k in runs:
        if span not in ("lane", "field") or start != at or k <= 0:
            fail(f"{what}'s span run {(span, start, k)} does not follow column {at}")
        at += k
    if at != block["block"]["width"]:
        fail(f"{what}'s span runs end at column {at}, the block at {block['block']['width']}")
    lanes = [(start, k) for span, start, k in runs if span == "lane"]
    if lanes != want:
        fail(f"{what}'s lane runs {lanes} are not {want}")
    for z in zs:
        bad = [c for start, k in lanes for c in range(start, start + k) if z[c] not in (0, 1)]
        if bad:
            fail(f"{what}'s lane columns {bad[:5]} do not hold bits")
    return sum(k for _, k in lanes)


def satisfy(what, block, z, mats, witness, forms):
    """The batches give the assignment from its first columns, the forms give z_{i+1}, and every row
    holds. Returns the batch count."""
    sizes, start = block["block"], block["layout"]["checks_start"]
    if len(z) != sizes["width"] or z[0] != 1:
        fail(f"{what}'s assignment has {len(z)} words, or column 0 is not 1")
    env = z[:5] + [0] * 4 + z[9:start] + [0] * (sizes["width"] - start)
    batches = pc.run_witness(witness, env)
    env[5:9] = [(c + sum(a * env[col] for col, a in terms)) % Q for c, terms in forms]
    if env != z:
        first = next(k for k in range(len(z)) if env[k] != z[k])
        fail(f"the batches or forms give {what}'s column {first} another value than its assignment")
    size = sizes["size"]
    bad = pc.failing_rows([[m] for m in mats], z + [0] * (size - len(z)), size)
    if bad:
        fail(f"{len(bad)} rows of {what} fail, from {bad[:5]}")
    return batches


def check_joined(step, ops, mats, zs):
    lay, blk, n = step["layout"], step["block"], step["layout"]["steps"]
    j = json.loads((DIR / JOINED).read_text())
    if j["files"] != {"cells": "joined_pad.bin.xz"}:
        fail(f"{JOINED} names {j['files']}")
    used, k = blk["used_rows"], blk["own_columns"]
    copies = [(used + c, 9 + chained(lay, n, c, ops), 1) for c in range(n)]
    want = [list(zip(*m)) + (copies if l != 3 else []) for l, m in enumerate(mats)]
    got = pc.parse_region(load("joined_pad.bin.xz"))
    if got != want:
        fail("joined_pad.bin is not step_ccs.bin's cells and then a copy of the pad's row a step")
    app = j["app"]
    if j["memory"] != {"own_columns": k, "used_rows": used} or app["own_columns"] != 0 or \
            app["used_rows"] != 1 or app["cells"] != [[[0, 9 + VIEW_PAD, 1]]] * 3 + [[]] or \
            app["copies"] != n:
        fail(f"{JOINED}'s step block or pad's row is not the run's")
    if (j["own_columns"], j["used_rows"]) != (k, used + n) or \
            j["cell_counts"] != [len(m) for m in got]:
        fail(f"{JOINED}'s sizes are not its cells'")
    width = 9 + j["own_columns"]
    for m in got:
        if any(not (0 < v < Q and c < width and r < j["used_rows"]) for r, c, v in m) or \
                any((a[0], a[1]) >= (b[0], b[1]) for a, b in zip(m, m[1:])):
            fail("the joined cells are not in order, nonzero, on the joined block's columns and "
                 "rows")
    parts = [[tuple(zip(*m))] if m else [] for m in got]
    for b, z in enumerate(zs):
        bad = pc.failing_rows(parts, z, j["used_rows"])
        if bad:
            fail(f"{len(bad)} joined rows fail on step block {b}, from {bad[:5]}")
    memory = sum(len(r) for r, _, _ in mats)
    return memory, sum(len(m) for m in got) - memory, j["used_rows"]


def check(meta):
    if meta["files"] != {name: f"{name}.bin.xz" for name in NAMES}:
        fail(f"{META} names {meta['files']}")
    g, step, close, run = meta["geometry"], meta["step"], meta["close"], meta["run"]
    lay, n = step["layout"], step["layout"]["steps"]
    if lay["carry_words"] != 28 or n != g["n"]:
        fail("the step block does not carry 28 words, or does not hold the geometry's N steps")
    count, width = lay["count"], lay["app_width"]
    if lay["block_count"] != count + (n - 1) * (count - 28 - width) or \
            lay["checks_start"] != 9 + lay["block_count"]:
        fail("the step block's words are not a step's and each later step's but its input words, or "
             "the checks do not start after them")
    sreg, creg = regions(step), regions(close)
    smats = pc.check_ccs("the step block", load("step_ccs.bin.xz"), step["block"]["size"])
    cmats = pc.check_ccs("the close block", load("close_ccs.bin.xz"), close["block"]["size"])
    sforms = next_forms(load("step_next.bin.xz"), step["block"]["width"])
    cforms = next_forms(load("close_next.bin.xz"), close["block"]["width"])
    switness, cwitness = load("step_witness.bin.xz"), load("close_witness.bin.xz")

    pd = plan_digest(g)
    rom, ram = meta["rom"], meta["ram"]
    cells = 2 ** g["r"] + 2 ** g["mu"]
    if len(rom) > 2 ** g["r"] or len(ram) > 2 ** g["mu"] or cells != g["n"] * g["b_scan"]:
        fail("the images do not fit the geometry, or its chunks do not cover its cells")
    initial = [(rom[c] if c < len(rom) else 0, 0) for c in range(2 ** g["r"])] + \
        [(ram[c] if c < len(ram) else 0, 0) for c in range(2 ** g["mu"])]
    d_init = memory_root(g, pd, initial)
    if meta["d_init"] != d_init:
        fail("the metadata's D_init is not the chain root of the images")
    start_carry = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] + d_init + d_init + header("ops", pd) + [0] + d_init
    start = run_state(pc.ints(run["initial"]), start_carry)
    if pc.ints(run["start"]) != start:
        fail("the start words are not the state digest of the initial state and the start carry")

    def region(ws, name, length=None):
        s, k = sreg[name]
        return ws[s:s + (k if length is None else length)]

    batches, records, previous, step_zs = 0, run["steps"], None, []
    blocks = run["blocks"]
    if len(blocks) * n != len(records) or [r["index"] for r in records] != list(range(len(records))):
        fail("the blocks do not hold the run's steps in order")
    for b, blk in enumerate(blocks):
        z = list(load(blk["file"]))
        step_zs.append(z)
        batches += satisfy(f"step block {b}", step, z, smats, switness, sforms)
        words = z[9:lay["checks_start"]]
        for j, k in enumerate(blk["steps"]):
            if k != b * n + j:
                fail(f"block {b} does not hold steps {b * n} to {b * n + n - 1}")
            ws = [words[chained(lay, n, j, w)] for w in range(count)]
            c_in, c_out = region(ws, "carry_in"), region(ws, "carry_out")
            a_in, a_out = region(ws, "app_in"), region(ws, "app_out")
            z_in, z_out = run_state(a_in, c_in), run_state(a_out, c_out)
            r = records[k]
            if [pc.ints(r[key]) for key in ("z_in", "z_out", "carry_in", "carry_out")] != \
                    [z_in, z_out, c_in, c_out]:
                fail(f"step {k}'s states or carries are not the metadata's")
            if previous is None:
                if c_in != start_carry or z_in != start:
                    fail("the run does not start from the start carry and the start words")
            elif (c_in, a_in, z_in) != previous:
                fail(f"step {k}'s input words are not step {k - 1}'s output words")
            if (c_in[0], c_out[0]) != (k, k + 1) or c_out[1] < c_in[1] or \
                    region(ws, "is_open") != [1 if k == 0 else 0]:
                fail(f"step {k}'s carry does not count it, or the run does not open on step 0 alone")
            if c_out[23:28] != [0] + d_init:
                fail(f"step {k}'s carry does not keep segment 0 and the opening root D_init")
            if j == 0 and z[1:5] != z_in or j == n - 1 and z[5:9] != z_out:
                fail(f"block {b}'s states are not its first step's input and last step's output")
            previous = (c_out, a_out, z_out)
        if [pc.ints(blk["z_in"]), pc.ints(blk["z_out"])] != [z[1:5], z[5:9]]:
            fail(f"block {b}'s states are not the metadata's")

    (ops, ops_len), (ts, ts_len) = sreg["ops"], sreg["ts_bits"]
    if ts != ops + ops_len:
        fail("the step's timestamp bits do not follow its operation slots")
    step_lanes = check_spans("the step block", step,
                             [(9 + chained(lay, n, k, ops), ops_len + ts_len) for k in range(n)],
                             step_zs)
    joined = check_joined(step, ops, smats, step_zs)

    clay, slots, sw = close["layout"], close["layout"]["slots"], close["layout"]["scan_width"]
    z = list(load(run["close"]["file"]))
    batches += satisfy("the close block", close, z, cmats, cwitness, cforms)
    (scans, is_len), (fs, fs_len) = creg["initial"], creg["final"]
    if fs != scans + is_len or is_len != fs_len or is_len != slots * sw:
        fail("the close's FS slots do not follow its IS slots, or either is not its slots' words")
    close_lanes = check_spans("the close block", close, [(9 + scans, 2 * is_len)], [z])
    words = z[9:clay["checks_start"]]
    carry, app = words[0:28], words[creg["app"][0]:creg["app"][0] + clay["app_width"]]
    c_out, a_out, z_out = previous
    if (carry, app, z[1:5]) != (c_out, a_out, z_out):
        fail("the close does not read the last step's output carry and application words")

    def scan(s):
        out = []
        for i in range(slots):
            lane = words[creg["initial"][0] + (s * slots + i) * sw:][:sw]
            if any(x not in (0, 1) for x in lane):
                fail(f"slot {i} of scan {s} holds a word that is not a bit")
            out.append((sum(x << k for k, x in enumerate(lane[:32])),
                        sum(x << k for k, x in enumerate(lane[32:]))))
        return out
    if scan(0) != initial:
        fail("the close's IS slots are not the images with zero stamps")
    seen = creg["seen"][0] + 8 * (g["n"] - 1)
    if words[seen:seen + 4] != d_init:
        fail("the close's IS chain root is not D_init")
    final_root = memory_root(g, pd, scan(1))
    st = run["statement"]
    if pc.ints(st["final_root"]) != final_root or carry[15:19] != final_root or \
            pc.ints(run["proposal"]["final_root"]) != final_root:
        fail("the chain root of the close's FS slots is not the statement's final root and the "
             "carry's FS proposal")
    if carry[19:23] != carry[11:15] or pc.ints(run["proposal"]["ops_root"]) != carry[11:15]:
        fail("the run's ops chain does not end at its proposed ops root")
    if st["steps"] != len(records) or pc.ints(st["initial"]) != pc.ints(run["initial"]) or \
            pc.ints(st["final"]) != app or st["final_ts"] != carry[1]:
        fail("the statement is not the run's steps, states and final timestamp")
    final, root = pc.ints(st["final"]), pc.ints(st["final_root"])
    want = claim(final, st["final_ts"], root, d_init)
    if z[5:9] != want or pc.ints(run["close"]["z_out"]) != want or pc.ints(run["close"]["z_in"]) != z[1:5]:
        fail("the close's output is not the claim digest of the statement and D_init")
    wrong = [("the zero images' root", memory_root(g, pd, [(0, 0)] * cells)),
             ("D_init with its first word plus one", [(d_init[0] + 1) % Q] + d_init[1:])]
    for name, init in wrong:
        if init == d_init:
            fail(f"{name} is D_init, so it does not alter the claim")
        if claim(final, st["final_ts"], root, init) == z[5:9]:
            fail(f"the claim digest under {name} is also the close's output")
    print(f"memory_run: {batches} batches fill the checks' columns of {len(blocks)} step blocks and the "
          f"close, word for word, and the forms give each z_(i+1); every row holds, {step['block']['used_rows']} "
          f"a step block and {close['block']['used_rows']} the close; each of the {len(records)} steps' input "
          f"words are the step before it's output words, from the start carry and the start words that the "
          f"images give; the close reads the last step's output, its IS slots are the images and its IS root "
          f"D_init, its FS root is the statement's, and its output is the claim digest of the statement and "
          f"D_init and of no other initial root tried; the spans tile each block's columns and their "
          f"{step_lanes} lane columns of a step block and {close_lanes} of the close hold bits; "
          f"the joined cells of the pad's row are step_ccs.bin's {joined[0]} cells and the "
          f"copies' {joined[1]}, in order on the joined block's {joined[2]} rows, each of which "
          f"holds on every step block")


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
