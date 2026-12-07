#!/usr/bin/env python3
"""Check vectors/ivc/, v1's IVC run on the lane cube in one slot with the reference application
attached (DR-018, DR-027, DR-030), with an implementation independent of Lean's and Rust's.

Usage:  python3 vectors/ivc_check.py               check vectors/ivc/
        python3 vectors/ivc_check.py --mutate NAME check it under one of lane_fs_check.py's planted
                                                   mutations, which must make it fail
        python3 vectors/ivc_check.py --self-test   each mutation in turn, each must fail

The repository holds no final proof. `cargo run --release -p protogalattice --example ivc_vectors`
writes it raw to vectors/ivc/final_v1.bin, which git ignores, and this script exits 1 without it.
Before it verifies anything it requires the file's length and SHA-256 to be the ones ivc_v1.json
records, so the manifest's pin on ivc_v1.json pins the proof too.

ivc_v1.json records a run of the package's reference application, whose next state is the first 4
elements of Poseidon2 v1 on the state followed by 12 zeros, from the golden assembly's z0
(`states`, one more than the steps), the package, pp and the seed, the final proof's file, length,
SHA-256, offsets and the elements the assignment reaches, and cases. The run takes L = 64 steps,
the most a run takes: one slot, whose accumulator takes at most 64 folds, the last in the final
proof (DR-027, "Dropping the refresh"). The CCS is F' on the lane cube (`ccs.bin.xz` of
lane_package/fprime_v1.json, 2^25 rows and 2^17 columns) with the reference block (`app.bin.xz`)
attached at the package's interface, as lane_package_check.py assembles it: the block's rows after
the circuit's, from `first_row`, and its local column c on column 0 for c = 0, `zi_column + c - 1`
for 1 <= c <= 8, and `first_column + c - 9` after. v1's reference layout, DR-033's span layout with
every own column of the block on a field span, puts column c > 0 before the block's end on lanes
41 (c - 1) to 41 c - 1, lane l coefficient l mod 64 of element l / 64, and every later column on no
lane, so an assignment of `first_column` plus the block's own columns reaches the elements of its
lanes, ⌈41 (first_column - 1 + own) / 64⌉, the witness's. A case gives the step count n, z0
and zn as indices into `states`, and the final proof: `honest`, `absent`, or a list of edits
applied in order (`add_one` for the 8-byte little-endian word at a byte offset plus one modulo q,
`set_q` for that word set to q, `set` for the words from a byte offset set to the given ones,
`set_byte` for one byte set, `cut` for the last byte removed, `append` for that many zero bytes
added), and the reason LaneIVC.verify gives. From the records alone (DR-018, DR-027 and DR-030,
with DR-008, DR-011, DR-014 and DR-015 as they cite them), this script re-implements the IVC
verifier in Lean's order with Rust's encoding and requires each case's reason, the first that
applies of

1. `steps` for a proof with n = 0, none with n >= 1, or zn != z0 with n = 0 and no proof, which
   is otherwise accepted;
2. `encoding` unless the final proof decodes exactly, as `PGL`, kind 14, version 1, then U_n's
   words in its digest's order (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u), the last fresh instance's input
   state, the bundle (the output state, κ commitment ring elements and the proof on the lane cube
   of lane_fs_check's length), and the witness, the elements the assignment reaches, every word
   outside the proof below q and nothing left over;
3. `output_hash` unless the bundle's output state is stateHash(pp's 4 words, n, z0, zn,
   digest(U_n)), lane_package_check's LaneIVC.stateHash, U_n's digest lane_fs_check's;
4. `step/<reason>` when lane_fs_check's verifier rejects the fold on the statement (pp, the fold
   index n - 1, the commitment, the input state then the output state) from U_n, the reason
   `index_at_cap`, `length`, `non_canonical` or `final_check`, as in `lane_fs/step_reject.json`;
5. `final_check` unless the fold's output passes laneDecide with the proof's witness at the bound
   n · T · (b - 1), T = 128: the opening A w = cm under DR-011's key from the seed, the equation
   Σ_a pow_a(β) row_a = e over the stacked rows row_a = coord_a(Σ_l G_l X_l(u, w)) - Ŷ_a at the
   whole carried point r, G rebuilt from the generators (r_lo, λ⃗, μ_0, K), and the norm, as
   lane_run_check's clauses;

and `accept` when none does. Whatever the cases say, it verifies the run itself (n = `steps`
from the first state to the last, the proof unedited) and requires every reason above to be some
case's. It also checks that the metadata's pp and seed are the golden assembly's, that the states
chain from the golden z0 under the reference rule with poseidon2_params' permutation, that the
length, the offsets and the elements are the ones the sizes give, that u_⊥'s digest is the
package's, and that the state hash gives the package's golden h_in and x.

The assembly has 2^25 rows and m = 2^19 ring elements under κ = 17, too many cells for
lane_run_check's clauses, so the final check takes another path, which this script first checks
against those clauses on small random instances. The key is streamed one element at a time from
SHAKE128, and an element with a word of q or more goes to common_check's key_element. Once the norm
holds, every product of a key element with a witness entry is one exact integer product by
Kronecker substitution, in slots wide enough for the whole sum with its sign, and zero entries are
skipped. eq(r, y) on a row y of the lane cube is eq(r_lo, y mod 64) eq(r_hi, y / 64), from tables
of 64 and 2^19 entries. Column c's ring value is Σ_i 3^i X^(-t_i) w_(k_i) (lane_fs_check's
col_values), so element k holds the part P_(k,c) w_k of each column c with lanes on it, the piece
P_(k,c) = Σ 3^i X^(-t) over those lanes (t, i). On v1's layout the pieces take a few patterns, so
matrix claim l + 1 is Σ_P P Σ_(k,c) μ_l(c) w_k + μ_l(0) u over each pattern's pieces, with
μ_l(c) = Σ_y eq(r, y) M_l(y, c) over the private cells: each claim is a sum over the witness's
entries of scalars times the entry, and one ring product a pattern. Under one of lane_fs_check's mutations
the model's layout, twist, readings or rounds change, and the check must fail. It exits 1 on any
mismatch.
"""
import hashlib
import itertools
import json
import random
import sys
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_check as cc  # noqa: E402
import lane_fs_check as lf  # noqa: E402
import lane_package_check as lp  # noqa: E402
import lane_run_check as lr  # noqa: E402
import package_common_check as pc  # noqa: E402

Q, N, L0 = cc.Q, cc.N, cc.L0
ROOT = HERE / "ivc"
PACKAGE = lp.DIR
META = lp.META
HEADER = b"PGL\x0e\x01"
REASONS = {"accept", "steps", "encoding", "output_hash", "step/index_at_cap", "step/non_canonical",
           "step/final_check", "final_check"}
ENTRY = 8 * N
TOP_BIT = bytes(x >> 7 for x in range(256))
DERIVE_LIMIT = 64
KAPPA, B = lp.KAPPA, lp.B


class Mismatch(Exception):
    """A check that the rest cannot run without."""


def shown(path):
    try:
        return path.resolve().relative_to(HERE.parent)
    except ValueError:
        return path


def final_proof(d, meta):
    """The final proof's bytes, once their length and SHA-256 are the ones ivc_v1.json records."""
    final = d / meta["files"]["final"]
    if not final.exists():
        raise Mismatch(f"{shown(final)} is missing; write it with "
                       f"`cargo run --release -p protogalattice --example ivc_vectors`")
    proof = final.read_bytes()
    digest = hashlib.sha256(proof).hexdigest()
    if (len(proof), digest) != (meta.get("final_bytes"), meta.get("final_sha256")):
        raise Mismatch(f"{shown(final)} has {len(proof)} bytes and SHA-256 {digest}, ivc_v1.json "
                       f"records {meta.get('final_bytes')} and {meta.get('final_sha256')}")
    return proof


# The assembled CCS ------------------------------------------------------------------------------

class Cat:
    """Sequences read one after another, as often as needed."""

    def __init__(self, *parts):
        self.parts = parts

    def __iter__(self):
        return itertools.chain.from_iterable(self.parts)


class Assembly:
    """F' on the lane cube with the reference block attached at the package's interface, each
    matrix the circuit's cells, then the block's placed, and its public cells as common_check's
    cells."""

    def __init__(self, pkg):
        def load(key):
            ws = lp.load(pkg, key)
            return len(ws), pc.parse_ccs(ws)
        (self.circuit_words, circuit), (self.block_words, block) = load("ccs"), load("reference")
        self.rows, self.cols, _, terms, mats, self.w = circuit
        self.block = block
        self.terms = [{"coeff": c, "mats": list(m)} for c, m in terms]
        face = pkg["interface"]
        zw = face["state_width"]

        def place(c):
            if c == 0:
                return 0
            if c <= 2 * zw:
                return face["zi_column"] + c - 1
            return face["first_column"] + c - (1 + 2 * zw)

        self.mats = []
        for (fr, fc, fv), (br, bc, bv) in zip(mats, block[4]):
            self.mats.append((Cat(fr, [face["first_row"] + r for r in br]), Cat(fc, [place(c) for c in bc]),
                              Cat(fv, list(bv))))
        self.words = self.circuit_words + 3 * sum(len(m[0]) for m in block[4])
        self.public = [[{"row": r, "col": c, "val": v} for r, c, v in zip(*mat) if 0 < c <= 2 * self.w]
                       for mat in self.mats]
        self.columns = face["first_column"] + pkg["reference"]["own_columns"]
        self.live = -(-pkg["lanes"]["digits"] * (self.columns - 1) // N)

    def check(self, pkg, errors):
        ref = pkg["reference"]
        shape = (self.rows, self.cols, len(self.mats), self.w, self.circuit_words)
        want = (pkg["rows"], pkg["columns"], pkg["matrices"], pkg["state_width"], pkg["ccs_words"])
        if shape != want or self.rows != N * pkg["ring_elements"] or self.cols > pkg["ring_elements"]:
            errors.append(f"{META}: the circuit's CCS has the shape {shape}, expected {want} on the "
                          f"lane cube of {pkg['ring_elements']} ring elements")
        b = self.block
        shape = (b[0], b[1], b[2], b[5], self.block_words, [(c, list(m)) for c, m in b[3]])
        want = (ref["size"], ref["size"], len(self.mats), self.w, ref["ccs_words"],
                [(t["coeff"], t["mats"]) for t in self.terms])
        if shape != want:
            errors.append(f"{META}: the reference block has the shape {shape[:5]}, expected {want[:5]}")
        if self.words != pkg["golden"]["ccs_words"]:
            errors.append(f"{META}: the assembly has {self.words} words, the metadata says "
                          f"{pkg['golden']['ccs_words']}")
        if self.columns != pkg["golden"]["columns"]:
            errors.append(f"{META}: the assembly fills {self.columns} columns, the metadata says "
                          f"{pkg['golden']['columns']}")
        lanes = pkg["lanes"]
        own = pkg["reference"]["own_columns"]
        if (lanes["rule"], lanes["head"], cc.span_runs(lanes["spans"])) != \
                (lp.RULE, pkg["interface"]["first_column"], ["field"] * own):
            errors.append(f"{META}: the lane layout is {lanes}, not v1's reference layout")


# laneDecide on v1's layout (DR-030 section 2) ---------------------------------------------------

def eq_table(point):
    """eq(bits(j), point) for every j < 2^len(point), bits(j) little-endian, as its two
    coordinate lists in E's basis 1, u."""
    e0, e1 = [1], [0]
    for a, b in point:
        na, nb = (1 - a) % Q, -b % Q
        e0, e1 = ([(x * na + cc.NR * y * nb) % Q for x, y in zip(e0, e1)]
                  + [(x * a + cc.NR * y * b) % Q for x, y in zip(e0, e1)],
                  [(x * nb + y * na) % Q for x, y in zip(e0, e1)]
                  + [(x * b + y * a) % Q for x, y in zip(e0, e1)])
    return e0, e1


def norm(words):
    """‖w‖∞ of the centred coefficients, from the distinct words of each million."""
    worst, step = 0, 1 << 20
    for lo in range(0, len(words), step):
        worst = max([worst] + [min(x, Q - x) for x in set(words[lo:lo + step])])
    return worst


def slot_bytes(m, bound):
    """Bytes per slot for a sum over m entries of products of a word below q with a witness entry
    within ±bound: a product's coefficient sums at most N terms, and the slot keeps the sum's
    sign."""
    return ((m * N * (Q - 1) * bound).bit_length() + 8) // 8


def reduce_product(c):
    """A product's 2N - 1 coefficients modulo X^N + 1, as common_check's mul reduces them."""
    c = list(c) + [0]
    return [(c[k] - c[k + N]) % Q for k in range(N)]


def changed_words(a, b, limit):
    """The indices of the words where two witnesses' bytes differ, or None for more than limit."""
    if len(a) != len(b):
        return None
    out, step = [], 1 << 20
    for lo in range(0, len(a), step):
        if a[lo:lo + step] != b[lo:lo + step]:
            out += [k for k in range(lo // 8, min(lo + step, len(a)) // 8)
                    if a[8 * k:8 * k + 8] != b[8 * k:8 * k + 8]]
            if len(out) > limit:
                return None
    return out


class Packer:
    """Kronecker substitution, a ring element as the integer Σ_b c_b 2^(S b), S = 8 · sb bits."""

    def __init__(self, sb):
        self.sb, self.bits = sb, 8 * sb
        self.buf, self.neg = bytearray(N * sb), bytearray(N * sb)

    def unsigned(self, entry):
        """The N words of entry's bytes."""
        for b in range(8):
            self.buf[b::self.sb] = entry[b::8]
        return int.from_bytes(self.buf, "little")

    def signed(self, entry):
        """The N words of entry's bytes, centred. Within a bound below q/2 a coefficient is
        negative exactly when its word's top bit is set, and the word is then the coefficient
        plus q."""
        self.neg[::self.sb] = entry[7::8].translate(TOP_BIT)
        return self.unsigned(entry) - Q * int.from_bytes(self.neg, "little")

    def unpack(self, x, count):
        """The count signed slots of x."""
        out, mask, half = [], (1 << self.bits) - 1, 1 << (self.bits - 1)
        for _ in range(count):
            c = x & mask
            if c >= half:
                c -= 1 << self.bits
            out.append(c)
            x = (x - c) >> self.bits
        assert x == 0, "a slot overflowed"
        return out


def field_layout(cols, m, width, end):
    """v1's reference layout as the model reads it (lane_fs_check's lane): column c in 1..end's
    digit i on lane width (c - 1) + i, coefficient l mod 64 of element l / 64, and no lane from
    `end` on. None when the model reads another."""
    lanes = [[]] + [[lf.lane(*divmod(width * (c - 1) + i, N), m) for i in range(width)] if c < end else []
                    for c in range(1, cols)]
    if any(lane != divmod(width * (c - 1) + i, N) for c, col in enumerate(lanes) for i, lane in enumerate(col)):
        return None
    return lanes


def pieces_of(lanes, m):
    """Each element's pieces, (c, p) for each column c with lanes on it and the index p of its
    pattern P_(k,c) = Σ 3^i X^(-t) over its lanes (t, i) there, and the patterns, each once. X^(-t)
    is 1 at t = 0 and -X^(64 - t) after it."""
    by = [dict() for _ in range(m)]
    for c, col in enumerate(lanes):
        for i, (k, t) in enumerate(col):
            p = by[k].setdefault(c, [0] * N)
            at, sign = (0, 1) if t == 0 else (N - t, -1)
            p[at] = (p[at] + sign * pow(3, i, Q)) % Q
    index, patterns, pieces = {}, [], []
    for k in range(m):
        own = []
        for c, p in by[k].items():
            key = tuple(p)
            if key not in index:
                index[key] = len(patterns)
                patterns.append(p)
            own.append((c, index[key]))
        pieces.append(own)
    return pieces, patterns


class Decider:
    """laneDecide (lane_run_check's clauses) on v1's layout for a CCS on the lane cube of m ring
    elements and `cols` columns, state width w and s matrices given as their rows, columns and
    values, under DR-011's key of κ rows from the seed, the layout's lanes `lanes`. The opening and
    the claims' sums at a point depend on the witness and the point alone, so they are kept per
    point; the slack u and the patterns enter the claims at the end."""

    def __init__(self, seed, kappa, m, cols, w, mats, lanes):
        self.seed, self.kappa, self.m, self.cols, self.w, self.mats = seed, kappa, m, cols, w, mats
        self.pieces, self.patterns = pieces_of(lanes, m)
        self.prefix = [hashlib.shake_128(cc.SETUP_ID + seed + i.to_bytes(4, "little"))
                       for i in range(kappa)]
        self.cache = []

    def key_bytes(self, i, jb):
        """Key element (i, j) as its words' bytes, jb being j's 8 bytes."""
        h = self.prefix[i].copy()
        h.update(jb)
        out = h.digest(ENTRY)
        # Only a word whose high half is all ones can be q or more; without one the element is
        # the first N words.
        if b"\xff\xff\xff\xff" in out:
            j = int.from_bytes(jb, "little")
            out = b"".join(c.to_bytes(8, "little") for c in cc.key_element(self.seed, i, j))
        return out

    def tables(self, point):
        """The claims' coefficients at the point: claim a reads entry j with
        coord_a(eq(point_hi, j)), and claim 2 + 2l + a reads column c with
        μ_{l,a}(c) = Σ coord_a(eq(point, row)) v over matrix l's cells (row, c, v). For those
        column 0 reads u instead, and the public columns are left out, as in lane_fs_check's
        lane_claims, so their coefficients are 0 and column 0's becomes u's."""
        lo = [cc.eq_e(cc.bits(t, L0), point[:L0]) for t in range(N)]
        h0, h1 = eq_table(point[L0:])
        tables, mu, u_coef = [array("Q", h0), array("Q", h1)], [], [0, 0]
        for rows, cols, vals in self.mats:
            g0, g1 = [0] * self.cols, [0] * self.cols
            for r, c, v in zip(rows, cols, vals):
                (a0, a1), b0, b1 = lo[r & (N - 1)], h0[r >> L0], h1[r >> L0]
                g0[c] += (a0 * b0 + cc.NR * a1 * b1) % Q * v
                g1[c] += (a0 * b1 + a1 * b0) % Q * v
            for g in (g0, g1):
                u_coef.append(g[0] % Q)
                g[:1 + 2 * self.w] = [0] * (1 + 2 * self.w)
                mu.append([x % Q for x in g])
        return tables, mu, u_coef

    def full(self, point, witness, bound):
        """The opening A w and the claims' sums of (0, w) at the point, for a witness within the
        bound: the witness claim's two, and for each matrix claim and pattern P the sum
        Σ μ(c) w_k over P's pieces (k, c)."""
        tables, mu, u_coef = self.tables(point)
        pk = Packer(slot_bytes(self.m, bound))
        n = len(self.patterns)
        opening, sums, zero = [0] * self.kappa, [0] * len(tables), bytes(ENTRY)
        psums = [[0] * n for _ in mu]
        for j in range(len(witness) // ENTRY):
            entry = bytes(witness[ENTRY * j:ENTRY * (j + 1)])
            if entry == zero:
                continue
            kw = pk.signed(entry)
            for i, t in enumerate(tables):
                if j < len(t):
                    sums[i] += t[j] * kw
            for ps, g in zip(psums, mu):
                for c, p in self.pieces[j]:
                    if g[c]:
                        ps[p] += g[c] * kw
            jb = j.to_bytes(8, "little")
            for i in range(self.kappa):
                opening[i] += pk.unsigned(self.key_bytes(i, jb)) * kw
        return {"point": point, "witness": witness, "tables": tables, "mu": mu, "u_coef": u_coef,
                "opening": [reduce_product(pk.unpack(x, 2 * N - 1)) for x in opening],
                "sums": [cc.ring(pk.unpack(x, N)) for x in sums],
                "psums": [[cc.ring(pk.unpack(x, N)) for x in ps] for ps in psums]}

    def derive(self, base, witness, diff):
        """The parts of a witness that differs from base's in the words diff, by linearity: a
        change δ at coefficient b of entry j adds δ X^b A_ij to opening i, δ X^b times entry j's
        coefficient to each witness claim's sum, and δ X^b μ(c) to each matrix claim's sum of the
        pattern of each piece (j, c)."""
        old, new = pc.words(base["witness"]), pc.words(witness)
        opening = [list(x) for x in base["opening"]]
        sums = [list(x) for x in base["sums"]]
        psums = [[list(x) for x in ps] for ps in base["psums"]]
        for k in diff:
            j, b = divmod(k, N)
            delta, jb = (new[k] - old[k]) % Q, j.to_bytes(8, "little")
            mono = cc.zero()
            mono[b] = delta
            for i in range(self.kappa):
                opening[i] = cc.add(opening[i], cc.mul(mono, cc.words(self.key_bytes(i, jb))))
            for s, t in zip(sums, base["tables"]):
                if j < len(t):
                    s[b] = (s[b] + t[j] * delta) % Q
            for ps, g in zip(psums, base["mu"]):
                for c, p in self.pieces[j]:
                    ps[p][b] = (ps[p][b] + g[c] * delta) % Q
        return {"opening": opening, "sums": sums, "psums": psums, "u_coef": base["u_coef"]}

    def parts(self, point, witness, bound):
        """The opening and the claims' sums at the point. The cases that reach the final check
        share the honest output's point, with witnesses at most a word apart, so the full pass runs
        once, for the first, and the others' parts are derived from it."""
        for base in self.cache:
            if base["point"] == point:
                diff = changed_words(base["witness"], witness, DERIVE_LIMIT)
                if diff is not None:
                    return self.derive(base, witness, diff)
        p = self.full(point, witness, bound)
        self.cache.append(p)
        return p

    def claims(self, p, u):
        """The claims X_l(u, w) of the parts with the slack u: the witness claim's two sums, and
        each matrix claim's Σ_P P times its pattern's sum, plus u's term."""
        out = p["sums"][:2]
        for ps, k in zip(p["psums"], p["u_coef"][2:]):
            total = cc.scale(k, u)
            for pat, x in zip(self.patterns, ps):
                total = cc.add(total, lf.rmul(pat, x))
            out.append(total)
        return out

    def decide(self, acc, witness, bound, s):
        """laneDecide of acc with the witness's bytes at the bound. The verdict is the three
        clauses' conjunction, so a norm above the bound settles it before the others."""
        if norm(pc.words(witness)) > bound:
            return False
        p = self.parts(acc["r"], witness, bound)
        X = self.claims(p, acc["u"])
        Y = lf.stack_claim(lf.acc_multipliers(acc, s), X)
        e = cc.add(cc.sub(Y[0], acc["Y"][0]), lf.rmul(acc["beta"][0], cc.sub(Y[1], acc["Y"][1])))
        return p["opening"] == acc["cm"] and e == acc["e"]


def self_test(errors):
    """The decider against lane_fs_check's mat_vec and lane_claims and lane_run_check's clauses on
    small random instances on the lane cube with v1's layout rule, the parts derived after a
    one-word change included."""
    rnd = random.Random(5)
    seed = bytes(rnd.randrange(256) for _ in range(32))

    def rand_ring():
        return [rnd.randrange(Q) for _ in range(N)]

    def rand_e(n):
        return [(rnd.randrange(Q), rnd.randrange(Q)) for _ in range(n)]
    for ell1, ellz, kappa, w, width, bound in ((2, 2, 2, 1, 41, 1), (3, 3, 3, 1, 41, 2 * cc.T_EXP)):
        m, cols, s, rows = 2 ** ell1, 2 ** ellz, 4, N * 2 ** ell1
        lanes = field_layout(cols, m, width, cols)
        if lanes is None:
            errors.append(f"self-test m = {m}: the model does not read v1's layout rule")
            return
        cells = [[(0, 0, rnd.randrange(1, Q)), (rows - 1, 1, rnd.randrange(1, Q)), (rows // 2, cols - 1, Q - 1)]
                 + [(rnd.randrange(rows), rnd.randrange(cols), rnd.randrange(1, Q)) for _ in range(3 * cols)]
                 for _ in range(s)]
        app = {"rows": rows, "cols": cols, "w": w,
               "matrices": [[{"row": r, "col": c, "val": str(v)} for r, c, v in mat] for mat in cells]}
        z = lf.Sizes(ell1, ellz, s, 3, B, kappa, w)
        key = [[cc.key_element(seed, i, j) for j in range(m)] for i in range(kappa)]
        wit = [[rnd.randrange(-bound, bound + 1) % Q for _ in range(N)] if j % 3 else cc.zero()
               for j in range(m)]
        acc = {"cm": lf.mat_vec(key, wit), "r": rand_e(z.ell), "lam": rand_e(z.ell2), "mu0": rand_e(1)[0],
               "K": [rand_e(N) for _ in range(s)], "Y": [rand_ring() for _ in range(cc.NU)],
               "beta": [rand_ring() for _ in range(z.t)], "u": rand_ring(), "e": cc.zero()}
        r0, r1 = lf.stacked_rows(app, lanes, acc, wit, s)
        acc["e"] = cc.add(r0, lf.rmul(acc["beta"][0], r1))
        dec = Decider(seed, kappa, m, cols, w, [tuple(zip(*mat)) for mat in cells], lanes)
        data = b"".join(c.to_bytes(8, "little") for x in wit for c in x)
        edited = bytearray(data)
        k = rnd.randrange(m * N)
        edited[8 * k:8 * k + 8] = ((int.from_bytes(data[8 * k:8 * k + 8], "little") + 1) % Q).to_bytes(8, "little")
        over = bytearray(data)
        over[0:8] = (bound + 1).to_bytes(8, "little")
        for name, bs in (("honest", data), ("one word changed", bytes(edited)), ("above the bound", bytes(over))):
            ws = cc.rings_of(cc.words(bs))
            view = memoryview(bs)
            if name != "above the bound":
                p = dec.parts(acc["r"], view, bound)
                if p["opening"] != lf.mat_vec(key, ws) or \
                        dec.claims(p, acc["u"]) != lf.lane_claims(app, lanes, acc["r"], acc["u"], ws):
                    errors.append(f"self-test m = {m}, {name}: the opening or the claims differ")
            if dec.decide(acc, view, bound, s) != all(lr.clauses(app, lanes, z, key, acc, ws, bound).values()):
                errors.append(f"self-test m = {m}, {name}: the verdict differs from lane_run_check's")


# The IVC verifier (LaneIVC.verify) -------------------------------------------------------------

class Verifier:
    """LaneIVC over F' on the lane cube at v1: the step's sizes on the assembly with v1's κ and b,
    the step and accumulator tags, pp as 4 elements, the final proof's parts and the decider."""

    def __init__(self, ccs, pp, seed, lanes):
        deg = max(len(t["mats"]) for t in ccs.terms)
        ell1, ellz = (ccs.rows // N).bit_length() - 1, ccs.cols.bit_length() - 1
        self.z = z = lf.Sizes(ell1, ellz, len(ccs.mats), deg, B, KAPPA, ccs.w)
        self.step_tag, self.acc_tag = lf.tags(z)
        self.pp = pp
        self.app = {"w": ccs.w, "terms": ccs.terms, "matrices": ccs.public}
        self.live = ccs.live
        self.acc_words = lf.acc_len(z)
        self.decider = Decider(seed, z.kappa, z.m, ccs.cols, z.w, ccs.mats, lanes)

    def offsets(self):
        """Where each part starts, and where the proof ends."""
        z, o = self.z, {"acc": len(HEADER)}
        o["input_state"] = o["acc"] + 8 * self.acc_words
        o["output_state"] = o["input_state"] + 8 * z.w
        o["fresh"] = o["output_state"] + 8 * z.w
        o["proof"] = o["fresh"] + 8 * z.kappa * N
        o["witness"] = o["proof"] + lf.proof_len(z)
        o["f"] = o["witness"] - 8 * N
        return o, o["witness"] + ENTRY * self.live

    def state_hash(self, i, z0, zi, digest):
        return lp.state_hash(self.z, self.pp, i, z0, zi, digest)

    def accumulator(self, ws):
        """(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u) from its words in the digest's order."""
        z, parts, pos = self.z, [], 0
        for size in (z.kappa * N, 2 * z.ell, 2 * z.ell2, 2, 2 * z.s * N, cc.NU * N, z.t * N, N, N):
            parts.append(ws[pos:pos + size])
            pos += size
        cm, r, lam, mu0, K, Y, beta, e, u = parts

        def es(xs):
            return [(xs[2 * i], xs[2 * i + 1]) for i in range(len(xs) // 2)]
        return {"cm": cc.rings_of(cm), "r": es(r), "lam": es(lam), "mu0": es(mu0)[0],
                "K": [es(K[2 * N * l:2 * N * (l + 1)]) for l in range(z.s)],
                "Y": cc.rings_of(Y), "beta": cc.rings_of(beta), "e": e, "u": u}

    def decode(self, data):
        """LaneFinalProof's bytes, or None: the header, the exact length, and every word outside
        the proof below q; the proof's words are the step verifier's to check."""
        z = self.z
        o, end = self.offsets()
        if len(data) != end or bytes(data[:len(HEADER)]) != HEADER:
            return None
        head = cc.words(bytes(data[o["acc"]:o["proof"]]))
        witness = memoryview(data)[o["witness"]:]
        if max(head) >= Q or max(pc.words(witness)) >= Q:
            return None
        acc, rest = head[:self.acc_words], head[self.acc_words:]
        return {"acc": self.accumulator(acc), "input_state": rest[:z.w], "output_state": rest[z.w:2 * z.w],
                "fresh": cc.rings_of(rest[2 * z.w:]), "proof": bytes(data[o["proof"]:o["witness"]]),
                "witness": witness}

    def fold(self, n, z0, zn, p):
        """LaneIVC.verify's checks before the final check, on a decoded proof: the output hash,
        then the step verifier on the last fold. The reason, or None and the fold's output."""
        digest = lf.acc_digest(self.acc_tag, p["acc"])
        if p["output_state"] != self.state_hash(n, z0, zn, digest):
            return "output_hash", None
        stmt = {"pp": self.pp, "index": n - 1, "fresh": p["fresh"],
                "state": p["input_state"] + p["output_state"]}
        v = lf.verify({"app": self.app, "statement": stmt}, self.z, p["acc"], p["proof"],
                      self.step_tag, self.acc_tag)
        if v["reason"] is not None:
            return f"step/{v['reason']}", None
        return None, v["output"]

    def verify(self, n, z0, zn, proof):
        """LaneIVC.verify with Rust's encoding: "accept", or the first reason to reject."""
        if len(z0) != len(zn):
            return "state_width"
        if proof is None:
            return "accept" if n == 0 and zn == z0 else "steps"
        if n == 0:
            return "steps"
        p = self.decode(proof)
        if p is None:
            return "encoding"
        reason, output = self.fold(n, z0, zn, p)
        if reason is not None:
            return reason
        bound = n * cc.T_EXP * (self.z.b - 1)
        if not self.decider.decide(output, p["witness"], bound, self.z.s):
            return "final_check"
        return "accept"


# The files --------------------------------------------------------------------------------------

def edited(proof, edits):
    """The case's final proof, as ivc_vectors.rs's edits make it."""
    if edits == "honest":
        return proof
    if edits == "absent":
        return None
    out = bytearray(proof)
    for edit in edits:
        if edit == "cut":
            del out[-1]
            continue
        (kind, at), = edit.items()
        if kind == "append":
            out += bytes(at)
        elif kind == "set":
            for k, w in enumerate(cc.ints(at["words"])):
                out[at["at"] + 8 * k:at["at"] + 8 * k + 8] = w.to_bytes(8, "little")
        elif kind == "set_byte":
            out[at["at"]] = at["value"]
        else:
            word = int.from_bytes(out[at:at + 8], "little")
            out[at:at + 8] = ((word + 1) % Q if kind == "add_one" else Q).to_bytes(8, "little")
    return out


def chain(z):
    """The reference rule: the first 4 elements of Poseidon2 v1 on z followed by 12 zeros."""
    return pc.run_perm(z + [0] * (cc.p2.WIDTH - len(z)))[1][:len(z)]


def setup(errors):
    """The package's assembly, v1's layout as the model reads it, and the verifier, from
    lane_package/fprime_v1.json."""
    pkg = json.loads((PACKAGE / META).read_text())
    ccs = Assembly(pkg)
    ccs.check(pkg, errors)
    lanes = field_layout(ccs.cols, pkg["ring_elements"], pkg["lanes"]["digits"],
                         pkg["lanes"]["head"] + pkg["reference"]["own_columns"])
    if lanes is None:
        raise Mismatch(f"{META}: the model does not read v1's layout, 41 lanes a column in column order")
    gold = pkg["golden"]
    v = Verifier(ccs, pc.pp_words(bytes.fromhex(gold["pp"])), bytes.fromhex(gold["seed"]), lanes)
    return pkg, v


def check_meta(meta, pkg, v, errors):
    """The header, pp and the seed against the golden assembly, the chain of states, and the
    layout."""
    states = [cc.ints(s) for s in meta["states"]]
    gold = pkg["golden"]
    offsets, end = v.offsets()
    want = {"schema": "pgl-vectors/ivc/v6", "q": str(Q), "package": f"lane_package/{META}",
            "seed": gold["seed"], "pp": gold["pp"], "files": {"final": "final_v1.bin"},
            "steps": len(states) - 1, "final_bytes": end, "elements": v.live, "offsets": offsets}
    for key, value in want.items():
        if meta.get(key) != value:
            errors.append(f"ivc_v1.json: {key} is {meta.get(key)!r}, expected {value!r}")
    if states[0] != cc.ints(gold["z0"]) or states[1] != cc.ints(gold["z1"]):
        errors.append("ivc_v1.json: the first two states are not the golden z0 and z1")
    for k, (a, b) in enumerate(zip(states, states[1:])):
        if chain(a) != b:
            errors.append(f"ivc_v1.json: state {k + 1} is not the reference rule on state {k}")
    if meta["steps"] != cc.L_CAP:
        errors.append(f"ivc_v1.json: {meta['steps']} steps, not L = {cc.L_CAP}, the most a run takes")
    return states, offsets


def check_golden(pkg, v, errors):
    """u_⊥'s digest is the package's, and its golden base step's public states are the state
    hash's, from u_⊥."""
    gold = pkg["golden"]
    digest = lf.acc_digest(v.acc_tag, lf.zero_acc(v.z))
    if digest != cc.ints(gold["u0"]["digest"]):
        errors.append(f"{META}: u_⊥'s digest is not the zero accumulator's")
    z0, z1 = cc.ints(gold["z0"]), cc.ints(gold["z1"])
    if v.state_hash(0, z0, z0, digest) != cc.ints(gold["h_in"]) or \
            v.state_hash(1, z0, z1, digest) != cc.ints(gold["x"]):
        errors.append(f"{META}: the state hash does not give the golden h_in and x")
    if cc.ints(gold["key"]) != v.pp:
        errors.append(f"{META}: the key is not pp's words")


def check():
    errors = []
    try:
        meta = json.loads((ROOT / "ivc_v1.json").read_text())
        proof = final_proof(ROOT, meta)
        self_test(errors)
        pkg, v = setup(errors)
    except Mismatch as e:
        return errors + [str(e)], ""
    check_golden(pkg, v, errors)
    states, offsets = check_meta(meta, pkg, v, errors)
    steps = meta["steps"]
    run = v.verify(steps, states[0], states[steps], proof)
    print(f"  the run of {steps} steps: {run}", flush=True)
    if run != "accept":
        errors.append(f"the run of {steps} steps is not accepted: {run}")
        return errors, ""
    missing = REASONS - {case["reason"] for case in meta["cases"]}
    if missing:
        errors.append(f"ivc_v1.json: no case gives {sorted(missing)}")
    for case in meta["cases"]:
        p = edited(proof, case["proof"])
        got = v.verify(case["n"], states[case["z0"]], states[case["zn"]], p)
        print(f"  {case['name']}: {got}", flush=True)
        if got != case["reason"]:
            errors.append(f"ivc_v1.json {case['name']}: the verifier gives {got}, the case says "
                          f"{case['reason']} ({json.dumps(case)})")
    return errors, (f"ivc: {len(meta['cases'])} cases give their reasons, the run of {meta['steps']} "
                    f"steps on the lane cube is accepted, its states chain under the reference rule, "
                    f"and the state hash gives the package's golden h_in and x")


if __name__ == "__main__":
    sys.exit(lf.run_cli(check, sys.argv[1:]))
