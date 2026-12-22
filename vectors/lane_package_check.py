#!/usr/bin/env python3
"""Check vectors/lane_package/, DR-030's F' on the lane cube at v1 and its golden base step, with
an implementation independent of Lean's.

Usage:  python3 vectors/lane_package_check.py           check the package
        python3 vectors/lane_package_check.py --pack    compress the binary files
                                                        `lake exe pgl-lane-package` wrote, then
                                                        check the package

`--pack` keeps a compressed file whose content equals the new binary file, so the manifest's
SHA-256 of the compressed files changes only when the content does.

`fprime_v1.json` names five files of 8-byte little-endian words, each compressed with xz, in
DR-018's package encodings:

* `ccs.bin.xz`: `ccsWords` of F''s CCS with no application, the link rows and F''s rows: n, M, the
  matrix count and the term count, each term (its coefficient, |S| and S), then each matrix (its
  cell count, then each cell's row, column and value), then the state width.
* `witness.bin.xz`: the prover's batches in order: each one's first circuit column, its column count
  and its recipe, 0 with an expression per column or 1 with Poseidon2's trace on its input forms
  (their count, then each form), one column an S-box, its input's seventh power (DR-019, DR-026). A
  form is its constant, its term count, then each term's column and coefficient. An expression is a
  tag: 0 a constant, 1 a form, 2 `+`, 3 `-`, 4 `*`, 5 a power (the exponent, then the base), 6 a
  finite sum (the count, then each summand), 7 `ofNat` (the step count, each step as 0 and a
  divisor or 1 and a modulus, then the argument), 8 `ofLimbs` (the limb count, the step count, the
  steps as for 7, then each limb): the steps apply to the natural number whose base-q digits are
  the limbs, least significant first, and the result is taken mod q (DR-023's challenge decoder).
  Every value reads only the columns before its batch.
* `app.bin.xz`: `ccsWords` of the reference application's block in `StepBuilder`'s layout: column 0
  is 1, columns 1 to 4 hold z_i, 5 to 8 z_{i+1}, then the block's own columns.
* `assignment.bin.xz`: the golden base step's assembled assignment: 1, the public states, the
  circuit's columns (circuit column c at CCS column 9 + c), then the block's own columns.
* `region.bin.xz`: the block's region of Lean's golden assembly: for each matrix, its cell count
  from `first_row` on, then each such cell's row, column and value.

F''s CCS has 2^25 = 2^(6+19) rows, the lane cube of 2^19 ring elements of 64 coefficients, and
2^17 columns. The layout is DR-033's span layout (item 4), the lanes in column order: column c in
1..head on lanes 41 (c - 1) to 41 c - 1, its balanced ternary digit i on lane 41 (c - 1) + i, with
head the block's first column, then the block's own column j by span j on the next lanes, 41 for a
field span and one for a lane span; lane l is coefficient l mod 64 of ring element l / 64. The
reference block's spans are all field spans. The package holds no witness's lanes, so the check
reads only that rule, its spans, the elements and its words.
The assembly puts the block's rows after the circuit's, from the interface's `first_row`, and its
local column c on CCS column 0 for c = 0, `zi_column + c - 1` for 1 <= c <= 8, and
`first_column + c - 9` after. The golden step is the honest prover's step 0: the key, i = 0,
z_i = z_0, the running instance u_⊥ (every entry 0), the zero fresh instance and the zero proof.

From DR-030, DR-027 and DR-018 alone, with a second implementation of the assembly, the recipes and
the row check (package_common_check.py's readers), and lane_fs_check.py's sizes, accumulator and
digest, it checks:

* the CCSs' shapes: F''s at 2^25 rows and 2^17 columns, the block's square, four matrices,
  A∘B − C + S^7, state width 4, every cell inside its matrix, nonzero, in row order; and the
  lane layout's rule, with 41 digits enough for q and the layout's lanes within the 2^19 elements;
* the layout: F''s inputs in order (h_in, x, the key, i, z_0, z_i, z_(i+1), U_i, u_i's commitment
  and public states, the proof), each width from DR-030's sizes at κ = 17, 2^19 ring elements,
  s = 4, b = 2 and the CCS's degree: U_i's parts (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u) as the accumulator
  digest absorbs them, 1,978 elements, and the proof's parts (the coefficient rounds, the position
  rounds, v_1, v_0, Ŷ_1, Ŷ_0, F) as its bytes hold them, 8 per column, 744 columns; the widths add
  up to the circuit's inputs, and the interface's z_i and z_(i+1) are the layout's, CCS columns 26
  and 30;
* the circuit's cells lie in its own rows and columns, the block's in its used rows and local
  columns; the assembly fits the CCS, its word count and sizes are the metadata's, and its cells
  from `first_row` on are the region's, cell for cell;
* the witness program, run from the assignment's input columns, gives every circuit column;
* the assignment: column 0 is 1, the public columns are the circuit's first 8 and the metadata's
  h_in and x, the iteration is 0, z_0 and z_i are the metadata's z0 and z_(i+1) its z1, which
  follows the reference rule; every row of the assembly and of the block holds. No cell lies at
  or past the assembly's used rows, so the remaining padded rows are 0 = 0 and are not evaluated;
* the key is pp's 4 little-endian words mod q, and the assignment holds it; U_i's columns are the
  zero accumulator, and the fresh instance and the proof are 0;
* u_⊥'s digest: DR-030's accumulator digest of the assignment's U_i columns, under DR-015's
  parameter words at κ = 17 and m = 2^19, is the metadata's `u0.digest`;
* the state hashes: h_in = H(key, 0, z_0, z_0, digest(u_⊥)) and x = H(key, 1, z_0, z_1,
  digest(u_⊥)), DR-008's sponge under "ProtogaLattice/v1/ivc/poseidon2" and the same parameter
  words, absorbing `ivc/state` (17 elements) and squeezing `ivc/digest` (4), LaneIVC.stateHash;
* the mixed layout: the reference block's own column j on a field span when 10 divides j and on
  a lane span otherwise; each own column's first lane and width is the closed form's
  (common_check.span_places), and its elements and word count are the metadata's;
* pp: DR-011's digest of the seed, κ = 17, the key's 2^19 ring elements, the assembled CCS, F''s
  cells with each matrix's block cells after them, and the layout's words (the head, then 0 a lane
  span and 1 a field span), is the metadata's `pp`, and the mixed layout's the mixed `pp`. It
  hashes the assembled CCS words with package_common_check.py's Poseidon2 once, both layouts having
  151 words, the slowest check, so it runs last.

It exits 1 on any mismatch.
"""
import json
import lzma
import sys
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_check as cc  # noqa: E402
import lane_fs_check as lf  # noqa: E402
import package_common_check as pc  # noqa: E402

DIR = HERE / "lane_package"
META = "fprime_v1.json"
SCHEMA = "pgl-vectors/lane_package/fprime_v1/v1"
NAMES = ["ccs", "witness", "app", "assignment", "region"]
Q, N, NU, L0 = pc.Q, cc.N, cc.NU, cc.L0
KAPPA, ELL1, ELLZ, S, B = 17, 19, 17, 4, 2
RULE = ("the lanes in column order: column c in 1..head on lanes 41 (c - 1) to 41 c - 1, its "
        "balanced ternary digit i on lane 41 (c - 1) + i; column head + j by span j after them and "
        "the spans before it, a field span on 41 lanes and a lane span on one; lane l is "
        "coefficient l mod 64 of ring element l / 64; every other column on no lane")
IVC_DOMAIN = b"ProtogaLattice/v1/ivc/poseidon2"


def fail(msg):
    print(f"lane_package: {msg}")
    sys.exit(1)


def pack(directory=DIR):
    for name in NAMES:
        raw = directory / f"{name}.bin"
        if not raw.exists():
            fail(f"{raw.name} is missing; run lake exe pgl-lane-package first")
        out = directory / f"{name}.bin.xz"
        data = raw.read_bytes()
        if out.exists() and lzma.decompress(out.read_bytes()) == data:
            print(f"kept {out.relative_to(HERE.parent)}, its content unchanged")
        else:
            out.write_bytes(lzma.compress(data, format=lzma.FORMAT_XZ, preset=9 | lzma.PRESET_EXTREME))
            print(f"wrote {out.relative_to(HERE.parent)}")
        raw.unlink()


def load(meta, key, directory=DIR):
    return pc.words(lzma.decompress((directory / meta["files"][key]).read_bytes()))


def layout_of(z, compact=False):
    """DR-030's inputs of F' in order, each name with its width and parts: the public states, the
    key, i, z_0, z_i, z_(i+1), U_i as its digest absorbs it, u_i, and the proof as its bytes hold
    it."""
    acc = [("cm", z.kappa * N), ("r", 2 * z.ell), ("lam", 2 * z.ell2), ("mu0", 2),
           ("K", 2 * z.s * N), ("Y", NU * N), ("beta", z.t * N), ("e", N), ("u", N)]
    if compact:
        acc = [("c0" if name == "e" else name, width) for name, width in acc if name != "Y"]
    sizes = [b // 8 for b in lf.parts(z)]
    proof = [("lo", sum(sizes[:L0])), ("hi", sum(sizes[L0:z.ell])), ("v1", sizes[z.ell]),
             ("v0", sizes[z.ell + 1]), ("Y1", sizes[z.ell + 2]), ("Y0", sizes[z.ell + 3]),
             ("F", sizes[z.ell + 4])]
    w = z.w
    return [("h_in", w, []), ("x", w, []), ("key", 4, []), ("iteration", 1, []), ("z0", w, []),
            ("zi", w, []), ("z_next", w, []), ("acc", sum(width for _, width in acc), acc),
            ("fresh_cm", z.kappa * N, []), ("fresh_x", 2 * w, []),
            ("proof", lf.proof_len(z) // 8, proof)]


def check_layout(lay, z, compact=False, extra=()):
    """The layout's names, widths, parts and consecutive columns are DR-030's, and each input's
    parts add up to its width."""
    want = layout_of(z, compact) + list(extra)
    if any(ps and sum(n for _, n in ps) != w for _, w, ps in want):
        fail("DR-030's parts do not add up to their inputs' widths")
    got = [(f["name"], f["width"], [(p["name"], p["width"]) for p in f.get("parts", [])]) for f in lay]
    if got != want:
        at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
        fail(f"the layout's input {at} is {got[at] if at < len(got) else 'missing'}, "
             f"not DR-030's {want[at] if at < len(want) else 'none'}")
    for fields in [lay] + [f["parts"] for f in lay if "parts" in f]:
        if fields[0]["column"] != 0:
            fail(f"{fields[0]['name']} is not on column 0")
        for prev, f in zip(fields, fields[1:]):
            if f["column"] != prev["column"] + prev["width"]:
                fail(f"{f['name']} does not follow {prev['name']}")


def state_hash(z, key, i, z0, zi, digest, domain=IVC_DOMAIN):
    """LaneIVC.stateHash, DR-027's on the lane accumulator's digest: DR-008's sponge under the
    IVC's domain and the parameter words, absorbing the key, i, z_0, z_i and the accumulator's
    digest, squeezing w elements."""
    elems = key + [i % Q] + z0 + zi + digest
    pattern = [("absorb", b"ivc/state", len(elems)), ("squeeze", b"ivc/digest", cc.KIND_F, z.w)]
    dx = cc.duplex(cc.tag(domain, z.words, pattern))
    dx.absorb(elems)
    return dx.squeeze(z.w)


def assembled_words(ccs, placed):
    """`ccsWords` of the assembly: F''s words with each matrix's placed block cells after its own,
    and its cell count raised by theirs."""
    i = 4
    for _ in range(ccs[3]):
        i += 2 + ccs[i + 1]
    out = array("Q", ccs[:i])
    for blk in placed:
        count = ccs[i]
        out.append(count + len(blk))
        out.extend(ccs[i + 1:i + 1 + 3 * count])
        out.extend(v for cell in blk for v in cell)
        i += 1 + 3 * count
    out.extend(ccs[i:])
    return out


def check(meta, directory=DIR, compact=False, *, profile=None):
    schema = "pgl-vectors/lane_package_v2/fprime_v2/v2" if compact else SCHEMA
    kappa, ell1, digits, radix, rule = KAPPA, ELL1, lf.WIDTH, 3, RULE
    extra = ()
    if profile:
        schema, kappa, ell1, digits, radix, rule, extra = profile.settings
    if meta["schema"] != schema:
        fail(f"{META}'s schema is {meta['schema']}")
    if int(meta["q"]) != Q:
        fail(f"{META}: q is not 2^64 - 59")
    face, ref, gold = meta["interface"], meta["reference"], meta["golden"]
    ccs, wit, app, zv, region = (load(meta, key, directory)
                                 for key in ["ccs", "witness", "reference", "assignment", "region"])
    if (len(ccs), len(wit), len(app), len(zv)) != (meta["ccs_words"], meta["witness_words"],
                                                  ref["ccs_words"], gold["assignment_words"]):
        fail("a file has another word count than the metadata")
    shape = (meta["rows"], meta["columns"], meta["ring_elements"], meta["ring_degree"],
             meta["kappa"], meta["matrices"], meta["state_width"])
    if shape != (2 ** (L0 + ell1), 2 ** ELLZ, 2 ** ell1, N, kappa, 4, 4):
        fail(f"{META}'s shape is {shape}, expected 2^{ell1} elements and rank {kappa}")
    lanes, own = meta["lanes"], meta["reference"]["own_columns"]
    head = meta["interface"]["first_column"]
    ref_spans = cc.span_runs(lanes["spans"])
    if (lanes["rule"], lanes["digits"], lanes["head"]) != (rule, digits, head) or \
            ref_spans != ["field"] * own or not Q <= radix ** digits:
        fail(f"the lane layout is {lanes}, not the span layout from the block's first column with "
             f"a field span an own column, in {digits} balanced base-{radix} digits")
    places = cc.span_places(head, digits, ref_spans)
    elements = cc.span_elements(head, digits, ref_spans)
    if (lanes["elements"], lanes["words"]) != (elements, len(cc.span_words(head, ref_spans))) or \
            elements != -(-digits * (head - 1 + own) // N) or elements > meta["ring_elements"]:
        fail("the reference layout's elements or words are not its spans'")
    mixed = meta["mixed"]
    mixed_spans = ["field" if j % 10 == 0 else "lane" for j in range(own)]
    places = [tuple(p) for p in mixed["own_columns"]]
    if (mixed["rule"], mixed["digits"], mixed["head"]) != (rule, digits, head) or \
            cc.span_runs(mixed["spans"]) != mixed_spans or \
            places != cc.span_places(head, digits, mixed_spans):
        fail("the mixed layout is not a field span at every tenth own column and a lane span "
             "elsewhere, each own column where the closed form puts it")
    lanes_n = mixed_spans.count("lane")
    last = places[-1][0] + places[-1][1]
    if (mixed["elements"], mixed["words"]) != (-(-last // N), 1 + own) or \
            mixed["elements"] != -(-(digits * (head - 1 + own - lanes_n) + lanes_n) // N):
        fail("the mixed layout's elements or words are not its spans'")
    n, cols_ccs = meta["rows"], meta["columns"]
    fmats = pc.check_ccs("F'", ccs, n, cols_ccs)
    amats = pc.check_ccs("the reference block", app, ref["size"])
    deg = max(len(mats) for _, mats in pc.parse_ccs(ccs)[3])
    z = lf.Sizes(ell1, ELLZ, S, deg, B, kappa, meta["state_width"])

    if profile:
        z = profile.shape()
    lay = meta["layout"]
    check_layout(lay, z, compact, extra)
    col = {f["name"]: f["column"] for f in lay}
    wid = {f["name"]: f["width"] for f in lay}
    off, cols, frows = meta["circuit_offset"], meta["circuit_columns"], meta["circuit_rows"]
    width = sum(wid.values())
    if width != meta["circuit_inputs"]:
        fail(f"the layout's widths add up to {width}, not {meta['circuit_inputs']}")
    zw = face["state_width"]
    named = (face["zi_column"], face["z_next_column"], face["first_column"], face["first_row"])
    if named != (off + col["zi"], off + col["z_next"], off + cols, off - 1 + frows):
        fail(f"the interface {named} does not name the layout's z_i and z_(i+1), or F''s own end")
    if (zw, face["zi_column"], face["z_next_column"]) != (4, 26, 30):
        fail("z_i and z_(i+1) are not on CCS columns 26 and 30 on a state of 4")
    first_col, first_row = face["first_column"], face["first_row"]
    for rows, cs, _ in fmats:
        if len(rows) and (max(rows) >= first_row or max(cs) >= first_col):
            fail("a cell of F' lies past its own rows or columns")
    local = 1 + 2 * zw + ref["own_columns"]
    for rows, cs, _ in amats:
        if len(rows) and (max(rows) >= ref["used_rows"] or max(cs) >= local):
            fail("a cell of the block lies past its used rows or local columns")

    def place(c):
        if c == 0:
            return 0
        if c <= 2 * zw:
            return face["zi_column"] + c - 1
        return first_col + c - (1 + 2 * zw)

    placed = [[(first_row + r, place(c), v) for r, c, v in zip(*a)] for a in amats]
    if any(blk != sorted(blk) for blk in placed):
        fail("the assembly does not keep the block's cells in order")
    words = assembled_words(ccs, placed)
    if len(words) != gold["ccs_words"]:
        fail("the assembly's word count is not the metadata's")
    used = gold["rows"]
    if (used, gold["columns"]) != (first_row + ref["used_rows"], first_col + ref["own_columns"]):
        fail("the assembly's sizes are not F''s and the block's")
    if used > n or gold["columns"] > cols_ccs:
        fail("the assembly does not fit the CCS's rows and columns")
    for l, (mine, lean) in enumerate(zip(placed, pc.parse_region(region))):
        if mine != lean:
            at = next((i for i, (a, b) in enumerate(zip(mine, lean)) if a != b), min(len(mine), len(lean)))
            fail(f"matrix {l}'s block region differs from Lean's assembly at cell {at} "
                 f"({len(mine)} cells here, {len(lean)} in Lean's)")

    if any(v >= Q for v in zv):
        fail("noncanonical field element in assignment")
    if len(zv) != gold["columns"]:
        fail("the assignment is not 1, the public states, F''s columns and the block's")
    env = [0] * cols
    env[:width] = zv[off:off + width]
    batches = pc.run_witness(wit, env)
    diff = [c for c in range(cols) if env[c] != zv[off + c]]
    if diff:
        fail(f"the witness program differs from the assignment on {len(diff)} columns, from {diff[:5]}")
    del env

    def at(name):
        return list(zv[off + col[name]:off + col[name] + wid[name]])

    h_in, x = pc.ints(gold["h_in"]), pc.ints(gold["x"])
    if zv[0] != 1 or list(zv[1:off]) != list(zv[off:off + off - 1]):
        fail("column 0 is not 1 or the public columns are not the circuit's first 8")
    if list(zv[1:5]) != h_in or list(zv[5:9]) != x:
        fail("the public columns are not the metadata's h_in and x")
    z0, z1 = pc.ints(gold["z0"]), pc.ints(gold["z1"])
    if (at("iteration"), at("z0"), at("zi"), at("z_next")) != ([0], z0, z0, z1):
        fail("the iteration, z_0, z_i or z_(i+1) in the assignment is not the base step's")
    if pc.run_perm(z0 + [0] * 12)[1][:zw] != z1:
        fail("z_1 is not the first 4 elements of Poseidon2 on z_0 followed by 12 zeros")

    blocks = [([r for r, _, _ in b], [c for _, c, _ in b], [v for _, _, v in b]) for b in placed]
    bad = pc.failing_rows([[f, b] for f, b in zip(fmats, blocks)],
                          list(zv) + [0] * (cols_ccs - len(zv)), used)
    if bad:
        fail(f"{len(bad)} rows of the assembly fail on the assignment, from {bad[:5]}")
    bad = pc.failing_rows([[a] for a in amats], [1] + z0 + z1 + list(zv[first_col:]), ref["size"])
    if bad:
        fail(f"{len(bad)} rows of the block fail on its local assignment, from {bad[:5]}")

    key = pc.ints(gold["key"])
    pp = bytes.fromhex(gold["pp"])
    if len(pp) != 32 or key != pc.pp_words(pp) or at("key") != key:
        fail("the key is not pp's 4 words, or the assignment does not hold it")
    u0 = lf.zero_acc(z)
    if at("acc") != [0] * (lf.acc_len(z) - (2 * N if compact else 0)):
        fail("U_i in the assignment is not u_⊥, the zero accumulator")
    if any(at("fresh_cm")) or any(at("fresh_x")) or any(at("proof")):
        fail("the base step's fresh instance or proof is not 0")
    domain = b"ProtogaLattice/v2/state-c0/poseidon2" if compact else IVC_DOMAIN
    if compact:
        pattern = [("absorb", b"acc/instance", lf.acc_len(z) - 2 * N), ("squeeze", b"acc/digest", cc.KIND_F, 4)]
        sponge = cc.duplex(cc.tag(b"ProtogaLattice/v2/acc-c0/poseidon2", z.words, pattern))
        sponge.absorb(at("acc"))
        digest = sponge.squeeze(4)
    else:
        digest = lf.acc_digest(cc.tag(cc.ACC_DOMAIN, z.words, lf.acc_pattern(z)), u0)
    if digest != pc.ints(gold["u0"]["digest"]):
        fail("u_⊥'s digest is not DR-030's accumulator digest of the zero accumulator")
    if state_hash(z, key, 0, z0, z0, digest, domain) != h_in or state_hash(z, key, 1, z0, z1, digest, domain) != x:
        fail("h_in or x is not the state hash of the base step's input or output")

    if profile:
        profile.check_inputs(z, at, digest, gold)
    layouts = [cc.span_words(head, ref_spans), cc.span_words(head, mixed_spans)]
    _, (mine, mixed_pp) = cc.pp_digest_words(bytes.fromhex(gold["seed"]), kappa, 2 ** ell1, words,
                                             z.words, layouts, pc.fast_perm)
    if b"".join(cc.le(e, 8) for e in mine) != pp:
        fail(f"pp is not DR-011's digest of the seed, κ = {kappa}, 2^{ell1} ring elements, the assembly and "
             "the reference layout's words")
    if b"".join(cc.le(e, 8) for e in mixed_pp) != bytes.fromhex(meta["mixed"]["pp"]):
        fail("the mixed pp is not DR-011's digest with the mixed layout's words")

    cells = [len(rows) + len(b) for (rows, _, _), b in zip(fmats, placed)]
    print(f"lane_package: {batches} batches fill the {cols} columns of F'; the block's "
          f"{sum(len(b) for b in placed)} cells assembled from row {first_row} and column {first_col}, "
          f"as Lean's region places them, {sum(cells)} cells {cells}; every row holds on the golden "
          f"base step; u_⊥'s digest, h_in, x and pp over the assembly's {len(words)} words and "
          f"the reference and mixed layouts' {len(layouts[0])} words recomputed, the mixed layout "
          f"on {meta['mixed']['elements']} elements")


def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args(argv)
    directory = HERE / "lane_package_v2" if args.compact else DIR
    filename = "fprime_v2.json" if args.compact else META
    if args.pack:
        pack(directory)
    check(json.loads((directory / filename).read_text()), directory, args.compact)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
