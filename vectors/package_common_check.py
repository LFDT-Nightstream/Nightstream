#!/usr/bin/env python3
"""The readers the package checkers share, independent of Lean's implementation.

DR-027's unit A5 moved them here from the two-slot package's checker, which unit F4 deleted, for
stack_package_check.py, which DR-030's unit H6e deleted, and ivc_check.py.
Poseidon2's constants come from paper/checks/poseidon2_params.py.

* `words`: a file's 8-byte little-endian words;
* `parse_ccs`, `check_ccs`: a CCS's words, its shape and its cells' order;
* `run_witness`: the prover's batches run from the input columns, each an expression per column
  (`eval_expr`, with `ofNat`'s and `ofLimbs`' steps) or Poseidon2's trace (`run_perm`);
* `fast_perm`: Poseidon2 v1 for hashing a CCS's words, checked at import against
  paper/checks/poseidon2_params.py's permutation;
* `parse_region`, `failing_rows`: a block's region of an assembly, and the rows that fail at an
  assignment;
* `pp_words`: a key from pp's 4 little-endian words mod q.

It checks nothing on its own.
"""
import sys
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper" / "checks"))
import poseidon2_params as p2  # noqa: E402

Q = p2.Q


def fail(msg):
    print(f"package: {msg}")
    sys.exit(1)


def words(data):
    """The 8-byte little-endian words of `data`, as a view on its bytes where the host is
    little-endian, so a file of 152 million words is not copied."""
    if sys.byteorder == "little":
        return memoryview(data).cast("Q")
    a = array("Q")
    a.frombytes(data)
    a.byteswap()
    return a


class Reader:
    def __init__(self, ws):
        self.ws, self.i = ws, 0

    def next(self):
        v = self.ws[self.i]
        self.i += 1
        return v

    def done(self):
        return self.i == len(self.ws)


def parse_ccs(ws):
    """A CCS's words: its sizes, terms, each matrix as its rows', columns' and values' views, and
    its state width."""
    n, m, s, nterms = ws[0], ws[1], ws[2], ws[3]
    i, terms = 4, []
    for _ in range(nterms):
        c, k = ws[i], ws[i + 1]
        terms.append((c, list(ws[i + 2:i + 2 + k])))
        i += 2 + k
    mats = []
    for _ in range(s):
        count = ws[i]
        cells = ws[i + 1:i + 1 + 3 * count]
        if len(cells) != 3 * count:
            fail("a CCS ends inside a matrix")
        mats.append((cells[0::3], cells[1::3], cells[2::3]))
        i += 1 + 3 * count
    w = ws[i] if i < len(ws) else 0
    if i + (1 if i < len(ws) else 0) != len(ws):
        fail("a CCS has words past its state width")
    return n, m, s, terms, mats, w


def read_lin(r):
    const, k = r.next(), r.next()
    return const, [(r.next(), r.next()) for _ in range(k)]


def eval_lin(lin, env):
    const, terms = lin
    return (const + sum(c * env[col] for col, c in terms)) % Q


def eval_expr(r, env):
    tag = r.next()
    if tag == 0:
        return r.next()
    if tag == 1:
        return eval_lin(read_lin(r), env)
    if tag in (2, 3, 4):
        a = eval_expr(r, env)
        b = eval_expr(r, env)
        return (a + b) % Q if tag == 2 else (a - b) % Q if tag == 3 else a * b % Q
    if tag == 5:
        k = r.next()
        return pow(eval_expr(r, env), k, Q)
    if tag == 6:
        return sum(eval_expr(r, env) for _ in range(r.next())) % Q
    if tag == 7:
        steps = read_steps(r)
        return apply_steps(steps, eval_expr(r, env))
    if tag == 8:
        n = r.next()
        steps = read_steps(r)
        return apply_steps(steps, sum(eval_expr(r, env) * Q**k for k in range(n)))
    fail(f"unknown expression tag {tag}")


def read_steps(r):
    steps = [(r.next(), r.next()) for _ in range(r.next())]
    if any(kind not in (0, 1) for kind, _ in steps):
        fail("a natural-number step is neither a division nor a remainder")
    return steps


def apply_steps(steps, v):
    """`ofNat`'s and `ofLimbs`' steps on the natural number v, in order, then v mod q."""
    for kind, d in steps:
        v = v // d if kind == 0 else v % d
    return v % Q


def run_perm(x):
    """Poseidon2 v1 on x: every S-box's input, as Lean's traceRun records them, and the output."""
    me = p2.external_matrix(p2.WIDTH)

    def ext(v):
        return [sum(m * a for m, a in zip(row, v)) % Q for row in me]

    st, inputs = ext(x), []
    for r, consts in enumerate(p2.RC):
        if r < p2.R_F // 2 or r >= p2.R_F // 2 + p2.R_P:
            a = [(v + c) % Q for v, c in zip(st, consts)]
            inputs += a
            st = ext([pow(y, p2.ALPHA, Q) for y in a])
        else:
            a0 = (st[0] + consts[0]) % Q
            inputs.append(a0)
            st[0] = pow(a0, p2.ALPHA, Q)
            total = sum(st) % Q
            st = [(total + d * v) % Q for d, v in zip(p2.DIAG, st)]
    return inputs, st


SIGNED_DIAG = [d if d <= Q // 2 else d - Q for d in p2.DIAG]
HALF = p2.R_F // 2
FULL_RC = p2.RC[:HALF] + p2.RC[HALF + p2.R_P:]
PARTIAL_RC = [rc[0] for rc in p2.RC[HALF:HALF + p2.R_P]]


def m4(a, b, c, d):
    """Plonky3's M4, the circulant of (2, 3, 1, 1), on (a, b, c, d)."""
    t = a + b + c + d
    return t + a + 2 * b, t + b + 2 * c, t + c + 2 * d, t + d + 2 * a


def ext16(x):
    """M_E = circ(2 M4, M4, M4, M4) on 16 elements, unreduced: each block's M4 x_b plus the four
    blocks' sum."""
    a0, a1, a2, a3 = m4(*x[0:4])
    b0, b1, b2, b3 = m4(*x[4:8])
    c0, c1, c2, c3 = m4(*x[8:12])
    d0, d1, d2, d3 = m4(*x[12:16])
    s0 = a0 + b0 + c0 + d0
    s1 = a1 + b1 + c1 + d1
    s2 = a2 + b2 + c2 + d2
    s3 = a3 + b3 + c3 + d3
    return [a0 + s0, a1 + s1, a2 + s2, a3 + s3, b0 + s0, b1 + s1, b2 + s2, b3 + s3,
            c0 + s0, c1 + s1, c2 + s2, c3 + s3, d0 + s0, d1 + s1, d2 + s2, d3 + s3]


def fast_perm(x):
    """Poseidon2 v1 on x, p2.perm with M_E's blocks written out and the reductions mod q left to
    the S-boxes and the output, for hashing a CCS of 19 million words."""
    x = ext16(x)
    for rc in FULL_RC[:HALF]:
        x = ext16([pow(v + c, p2.ALPHA, Q) for v, c in zip(x, rc)])
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15 = SIGNED_DIAG
    for c in PARTIAL_RC:
        x[0] = pow(x[0] + c, p2.ALPHA, Q)
        t = sum(x)
        x = [t + d0 * x[0], t + d1 * x[1], t + d2 * x[2], t + d3 * x[3],
             t + d4 * x[4], t + d5 * x[5], t + d6 * x[6], t + d7 * x[7],
             t + d8 * x[8], t + d9 * x[9], t + d10 * x[10], t + d11 * x[11],
             t + d12 * x[12], t + d13 * x[13], t + d14 * x[14], t + d15 * x[15]]
    for rc in FULL_RC[HALF:]:
        x = ext16([pow(v + c, p2.ALPHA, Q) for v, c in zip(x, rc)])
    return [v % Q for v in x]


for _x in (list(range(p2.WIDTH)), [Q - 1 - i for i in range(p2.WIDTH)],
           [i * i * i % Q for i in range(5, 21)]):
    assert fast_perm(_x) == p2.perm(_x), "fast_perm is not Poseidon2 v1"


def run_witness(ws, env):
    r = Reader(ws)
    batches = 0
    while not r.done():
        start, count, kind = r.next(), r.next(), r.next()
        if kind == 0:
            vals = [eval_expr(r, env) for _ in range(count)]
        elif kind == 1:
            xs = [eval_lin(read_lin(r), env) for _ in range(r.next())]
            ins = run_perm(xs)[0]
            if count != len(ins):
                fail(f"a Poseidon2 batch has {count} columns for {len(ins)} S-boxes")
            vals = [pow(x, p2.ALPHA, Q) for x in ins]
        else:
            fail(f"unknown recipe kind {kind}")
        env[start:start + count] = vals
        batches += 1
    return batches


def increasing(rows, cols):
    """The cells are in row order, by column within a row, with no cell twice."""
    it = zip(rows, cols)
    prev = next(it, None)
    for cur in it:
        if cur <= prev:
            return False
        prev = cur
    return True


def check_ccs(name, ccs, rows, cols=None):
    """A CCS of `rows` rows and `cols` columns, `rows` if not given: four matrices,
    A∘B − C + S^7, state width 4, every cell inside its matrix, nonzero, in row order."""
    cols = rows if cols is None else cols
    n, m, s, terms, mats, w = parse_ccs(ccs)
    if (n, m, s, w) != (rows, cols, 4, 4):
        fail(f"{name}'s shape is {(n, m, s, w)}")
    if terms != [(1, [0, 1]), (Q - 1, [2]), (1, [3] * 7)]:
        fail(f"{name}'s terms are {terms}, not A∘B − C + S^7")
    for rows, cols, vals in mats:
        if len(rows) and not (max(rows) < n and max(cols) < m and 0 < min(vals) and max(vals) < Q):
            fail(f"a cell of {name} lies outside the matrix or holds 0")
        if not increasing(rows, cols):
            fail(f"{name}'s cells are not in row order, by column within a row")
    return mats


def parse_region(ws):
    r = Reader(ws)
    mats = []
    for _ in range(4):
        count = r.next()
        mats.append([(r.next(), r.next(), r.next()) for _ in range(count)])
    if not r.done():
        fail("the region has words past its fourth matrix")
    return mats


def failing_rows(parts, z, n):
    """The rows i where (A z)_i (B z)_i + (S z)_i^7 ≠ (C z)_i, each matrix given as parts of rows',
    columns' and values' sequences."""
    val = []
    for mat in parts:
        acc = [0] * n
        for rows, cols, vals in mat:
            for row, col, v in zip(rows, cols, vals):
                acc[row] += v * z[col]
        val.append([a % Q for a in acc])
    a, b, c, s = val
    return [i for i in range(n) if (a[i] * b[i] + pow(s[i], 7, Q)) % Q != c[i]]


def ints(v):
    return [int(x) for x in v]


def pp_words(pp):
    return [int.from_bytes(pp[8 * j:8 * j + 8], "little") % Q for j in range(4)]
