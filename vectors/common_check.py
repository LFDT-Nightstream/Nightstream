#!/usr/bin/env python3
"""The primitives the step and run checkers share, independent of Lean's implementation.

DR-027's unit A5 moved them here from DR-015's step's checkers, which unit F4 deleted. DR-030's
unit H6e deleted the stacked step's checkers that imported them, stack_fs_check.py,
stack_run_check.py, stack_golden_check.py and stack_package_check.py. Today golden_check.py,
circuit_check.py, ivc_check.py, compressed_check.py, lane_fs_check.py, lane_run_check.py,
lane_golden_check.py and lane_package_check.py import them. The Poseidon2 permutation, its
constants and the duplex come from paper/checks/poseidon2_params.py. From the records alone
(DR-007, DR-008, DR-010, DR-011, DR-014, DR-015 and DR-022's field and ring):

* DR-007's framing of tags, the tags, the duplex and DR-023's challenges of C;
* the applications, stateCCS and its step, and DR-010's encoding;
* E = F_q[u]/(u^2 − 2), eq, Π_NC's polynomial and DR-003's twist;
* the ring R_q = F_q[X]/(X^64 + 1);
* DR-015's parameter words, the honest claims at a point, the round replay, DR-014's public term
  and ẽ_a;
* a vector file's header and a tag case's pattern;
* DR-011's commitment key from a seed and its public-parameter digest, of an application or of a
  CCS's words, and DR-014's chain of states.

It checks nothing on its own.
"""
import copy
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paper" / "checks"))
import poseidon2_params as p2  # noqa: E402

Q, N, NR, L0 = p2.Q, 64, 2, 6
NU, L_CAP, B_FRESH, B_C = 2, 64, 1, 2
T_EXP = N * B_C
ABSORB, SQUEEZE = 1, 2
KIND_C, KIND_E, KIND_F = 1, 2, 3
DRAW = 5
PER_SAMPLE = {KIND_C: DRAW, KIND_E: 2, KIND_F: 1}
STEP_DOMAIN = b"ProtogaLattice/v1/step/poseidon2"
ACC_DOMAIN = b"ProtogaLattice/v1/acc/poseidon2"
ZERO, ONE = (0, 0), (1, 0)
REASONS = ("index_at_cap", "length", "non_canonical", "final_check")
SETUP_ID = b"ProtogaLattice/v1/ajtai/shake128-reject64"
KEY_WORDS = 84
PP_DOMAIN = b"ProtogaLattice/v1/pp/poseidon2"


# DR-007's framing, the tags and the samplers -----------------------------------------------------

def le(value, n):
    return value.to_bytes(n, "little")


def frame(kind, label, payload):
    return bytes([kind, len(label)]) + label + le(len(payload), 8) + payload


def tag_input(domain, params, pattern):
    """DR-008: DR-007's frames of the domain, the parameter words and the I/O pattern."""
    data = frame(ABSORB, b"pgl/domain", domain)
    data += frame(ABSORB, b"pgl/params", b"".join(le(int(w), 8) for w in params))
    for kind, label, *rest in pattern:
        if kind == "absorb":
            data += frame(ABSORB, label, le(rest[0], 8))
        else:
            data += frame(SQUEEZE, label, bytes([rest[0]]) + le(rest[1], 4))
    return data


def tag(domain, params, pattern):
    h = hashlib.shake_256(tag_input(domain, params, pattern)).digest(16)
    return [int.from_bytes(h[:8], "little") % Q, int.from_bytes(h[8:], "little") % Q]


def duplex(tag_elems):
    return p2.Duplex(tag_elems)


def challenge_c(xs):
    """DR-023: a challenge of C = [-2, 2]^64 from five field elements. The number
    n = x_0 + x_1 q + ... + x_4 q^4 gives coefficient h = (digit h of n in base 5) - 2."""
    assert len(xs) == DRAW
    n = sum(x * Q**k for k, x in enumerate(xs))
    coeffs = []
    for _ in range(N):
        n, digit = divmod(n, 2 * B_C + 1)
        coeffs.append(digit - B_C)
    return coeffs


def ints(xs):
    return [int(x) for x in xs]


def ring_elems(rings):
    return [int(c) for r in rings for c in r]


def words(bs):
    return [int.from_bytes(bs[i:i + 8], "little") for i in range(0, len(bs) - 7, 8)]


# The applications and DR-010's encoding ----------------------------------------------------------

def state_width(app):
    """DR-014 decision 2: the CCS's state width w, 0 when the application has no `w`."""
    return app.get("w", 0)


def is_public(app, col):
    """Column col is public: 1 <= col <= 2w, the input state then the output state."""
    return 0 < col <= 2 * state_width(app)


def state_step(x):
    """stateCCS's step: x ↦ x^4 + x^3 + x."""
    return (pow(x, 4, Q) + pow(x, 3, Q) + x) % Q


def state_app():
    """stateCCS over z = (1, x, y, t), state width 1, as R1CS (A z) ∘ (B z) − C z: row 0 is
    z_1 z_1 − z_3, row 1 is z_3 (z_1 + z_3) − (z_2 − z_1), and rows 2 and 3 are empty."""
    def cell(row, col, val):
        return {"col": col, "row": row, "val": str(val % Q)}
    return {"rows": 4, "cols": 4, "w": 1,
            "matrices": [[cell(0, 1, 1), cell(1, 3, 1)],
                         [cell(0, 1, 1), cell(1, 1, 1), cell(1, 3, 1)],
                         [cell(0, 3, 1), cell(1, 1, -1), cell(1, 2, 1)]],
            "terms": [{"coeff": "1", "mats": [0, 1]}, {"coeff": str(Q - 1), "mats": [2]}]}


def check_state_app(app, errors, where):
    """An application with a state is stateCCS."""
    if state_width(app) and app != state_app():
        errors.append(f"{where}: the application has a state but is not stateCCS")


def witness_len(app):
    """DR-010 item 2: the witness has m = M ring elements, one per column."""
    return app["cols"]


def theta(coeffs):
    """θ(x) = Σ_t x_t 3^t (DR-010 item 2)."""
    return sum(int(c) * pow(3, t, Q) for t, c in enumerate(coeffs)) % Q


def balanced_digits(v, N):
    """DR-010 item 2's honest digits of v: the N balanced-ternary digits of its centred
    representative, each in {-1, 0, 1}, as field elements."""
    c, out = (v - Q if v > Q // 2 else v), []
    for _ in range(N):
        d = (c + 1) % 3 - 1
        out.append(d % Q)
        c = (c - d) // 3
    assert c == 0
    return out


def ccs_rows(app, z):
    """The application's rows at z: Σ_j c_j ∏_{l ∈ S_j} (M_l z)_i."""
    mz = []
    for cells in app["matrices"]:
        v = [0] * app["rows"]
        for cell in cells:
            v[cell["row"]] = (v[cell["row"]] + int(cell["val"]) * z[cell["col"]]) % Q
        mz.append(v)
    return [sum(int(T["coeff"]) * eval_prod([mz[l][i] for l in T["mats"]]) for T in app["terms"]) % Q
            for i in range(app["rows"])]


def eval_prod(xs):
    out = 1
    for x in xs:
        out = out * x % Q
    return out


def check_encoding(case, N, errors, where):
    """DR-010 items 1 and 2: z_0 = 1, one ring element per column, entry b ≥ 1 is the
    balanced-ternary digits of z_b and decodes to it, entry 0 is zero, every coefficient is in
    {-1, 0, 1}, and z satisfies the application."""
    z, w = ints(case["z"]), [ints(r) for r in case["w"]]
    if len(z) != case["app"]["cols"] or len(w) != witness_len(case["app"]) or z[0] != 1:
        errors.append(f"{where}: the witness does not have DR-010's layout")
        return
    if any(c not in (0, 1, Q - 1) for r in w for c in r):
        errors.append(f"{where}: a witness coefficient is not in {{-1, 0, 1}}")
    if any(c != 0 for c in w[0]):
        errors.append(f"{where}: the constant's entry is not zero")
    for b in range(1, len(z)):
        if w[b] != balanced_digits(z[b], N):
            errors.append(f"{where}: entry {b} is not the balanced-ternary digits of value {b}")
        if theta(w[b]) != z[b] % Q:
            errors.append(f"{where}: value {b} does not decode from the witness")
    if any(ccs_rows(case["app"], z)):
        errors.append(f"{where}: the assignment does not satisfy the application")


# E = F_q[u]/(u^2 - 2), elements (a, b) = a + b u, and DR-003's twist -------------------------------

def e_add(x, y):
    return ((x[0] + y[0]) % Q, (x[1] + y[1]) % Q)


def e_sub(x, y):
    return e_add(x, e_scale(Q - 1, y))


def e_mul(x, y):
    return ((x[0] * y[0] + NR * x[1] * y[1]) % Q, (x[0] * y[1] + x[1] * y[0]) % Q)


def e_scale(c, x):
    return (c * x[0] % Q, c * x[1] % Q)


def e_of(pair):
    return (int(pair[0]) % Q, int(pair[1]) % Q)


def eq_e(xs, ys):
    """eq(x, y) = ∏_i (x_i y_i + (1 − x_i)(1 − y_i)) over E."""
    out = ONE
    for x, y in zip(xs, ys):
        one_x, one_y = e_sub(ONE, x), e_sub(ONE, y)
        out = e_mul(out, e_add(e_mul(x, y), e_mul(one_x, one_y)))
    return out


def bits(v, n):
    """The n bits of v, little-endian, as elements of E."""
    return [ONE if v >> s & 1 else ZERO for s in range(n)]


def horner(p, x):
    acc = ZERO
    for c in reversed(p):
        acc = e_add(e_mul(acc, x), c)
    return acc


def nc(y, b):
    """Π_NC's polynomial NC(y) = ∏_{a=-b+1}^{b-1} (y - a), computed as y ∏_{a=1}^{b-1} (y^2 - a^2)."""
    y2, out = e_mul(y, y), y
    for a in range(1, b):
        out = e_mul(out, e_sub(y2, (a * a % Q, 0)))
    return out


def twist(c):
    """DR-003's twist for X^N + 1: t_0 = c_0 and t_i = -c_{N-i} for 0 < i < N, so that
    ct(tw(c) a) = <c, a>."""
    return [c[0]] + [e_sub(ZERO, c[N - i]) for i in range(1, N)]


def ct_mul(x, y):
    """The constant term of x y in E[X]/(X^N + 1): ct(X^k) is 1 for k = 0, -1 for k = N, and 0
    for every other k < 2N - 1."""
    out = e_mul(x[0], y[0])
    for i in range(1, N):
        out = e_sub(out, e_mul(x[i], y[N - i]))
    return out


def derived_claim(yhat, r_lo):
    """DR-003's y' = ct(tw(e) yhat) for e_t = eq(bits(t), r_lo), t < N = 2^ℓ₀, and
    yhat = yhat_0 + yhat_1 u."""
    e = [eq_e(bits(t, L0), r_lo) for t in range(N)]
    return ct_mul(twist(e), [(a, b) for a, b in zip(yhat[0], yhat[1])])


# R_q = F_q[X]/(X^64 + 1) ---------------------------------------------------------------------------

def ring(xs):
    return [int(c) % Q for c in xs]


def zero():
    return [0] * N


def const(c):
    return [c % Q] + [0] * (N - 1)


def add(x, y):
    return [(a + b) % Q for a, b in zip(x, y)]


def sub(x, y):
    return [(a - b) % Q for a, b in zip(x, y)]


def scale(c, x):
    return [c * v % Q for v in x]


def mul(x, y):
    """The product mod X^N + 1: X^N = -1 moves X^k to -X^(k-N) for k >= N."""
    out = [0] * (2 * N)
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                out[i + j] += a * b
    return [(out[k] - out[k + N]) % Q for k in range(N)]


def power(x, k):
    out = const(1)
    for _ in range(k):
        out = mul(out, x)
    return out


def from_centred(cs):
    return [c % Q for c in cs]


def centred(c):
    return c - Q if c > Q // 2 else c


def inf_norm(x):
    return max(abs(centred(c)) for c in x)


def mat_vec(key, w):
    out = []
    for row in key:
        acc = zero()
        for a, b in zip(row, w):
            acc = add(acc, mul(a, b))
        out.append(acc)
    return out


def pow_beta(beta, i):
    """pow_i(β) = ∏_{l : bit l of i is 1} β_l."""
    out = const(1)
    for l, b in enumerate(beta):
        if (i >> l) & 1:
            out = mul(out, b)
    return out


def rings_of(words):
    return [words[i:i + N] for i in range(0, len(words), N)]


# The parameter words, the claims at a point and the sum-check's final check (DR-015) ------------

def param_words(kappa, m, s):
    """DR-015 section 4: DR-007's words q, N, κ, m, n, d, k, ν, L, B, B_C, T with n = sν, the
    matrices' claim rows (the witness's ν rows are f_RP, outside n), and d = 1, the rows' degree."""
    return [Q, N, kappa, m, s * NU, 1, 1, NU, L_CAP, B_FRESH, B_C, T_EXP]


def claim_values(app, u, w, point):
    """The honest claims at a point: for each claim l ≤ s and coordinate a < 2, in the order
    2l + a, Σ_{j<m} coord_a(eq(bits₁(j), point)) · L_l(u, w)_j, with L_0(u, w) = w and
    L_l(u, w)_j = Σ v w′_b over the cells (j, b, v) of matrix l − 1 outside the public columns,
    w′_0 = u and w′_b = w_b (DR-015 section 1, DR-014 decision 3)."""
    vals = [u] + w[1:]
    cols = [w]
    for cells in app["matrices"]:
        col = [zero() for _ in w]
        for c in cells:
            if not is_public(app, c["col"]):
                col[c["row"]] = add(col[c["row"]], scale(int(c["val"]), vals[c["col"]]))
        cols.append(col)
    eq = [eq_e(bits(j, len(point)), point) for j in range(len(w))]
    out = []
    for col in cols:
        for a in range(2):
            total = zero()
            for e, v in zip(eq, col):
                total = add(total, scale(e[a], v))
            out.append(total)
    return out


def replay(rounds, rho, start):
    """The running claim through the rounds, from c_0 = start: each round's polynomial is
    recovered from its message (m_0, m_2, …, m_k) as
    m_0 + (c_i − 2m_0 − Σ_{j≥2} m_j) X + Σ_{j≥2} m_j X^j, and c_{i+1} is its value at ρ_i."""
    claim = start
    for msg, x in zip(rounds, rho):
        m0, rest = msg[0], msg[1:]
        m1 = e_sub(e_sub(claim, m0), m0)
        for c in rest:
            m1 = e_sub(m1, c)
        claim = horner([m0, m1] + rest, x)
    return claim


def public_term(ctx, point, l):
    """DR-014's P_l at a point: the sum over M_l's cells (row, col, v) in public columns of
    eq(bits(row), point) · v · x_col, with bits(row) little-endian and x the statement's public
    state, x_col at index col − 1."""
    app = ctx["app"]
    x = ints(ctx["statement"].get("state", []))
    out = ZERO
    for c in app["matrices"][l]:
        if is_public(app, c["col"]):
            out = e_add(out, e_scale(int(c["val"]) * x[c["col"] - 1] % Q,
                                     eq_e(bits(c["row"], len(point)), point)))
    return out


def eq_table(x):
    """a_c(x) for c = 0, 1: the ring element whose coefficient k < N is coord_c(eq(bits(k), x))."""
    e = [eq_e(bits(k, L0), x) for k in range(N)]
    return [p[0] for p in e], [p[1] for p in e]


def conj(x):
    return (x[0], -x[1] % Q)


def e_tilde(r, x):
    """ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2 and ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2u) in E, with r̄ the
    conjugate of r, a + bu ↦ a − bu in each coordinate; 1/(2u) is u/(2 NR) = u/4."""
    e, eb = eq_e(r, x), eq_e([conj(c) for c in r], x)
    half, inv_2nr = pow(2, Q - 2, Q), pow(2 * NR, Q - 2, Q)
    return e_scale(half, e_add(e, eb)), e_mul(e_sub(e, eb), (0, inv_2nr))


# The files --------------------------------------------------------------------------------------

def check_header(f, schema, count, errors, **extra):
    """The header fields of a vector file, its count, and unique labels."""
    want = {"schema": schema, "q": str(Q), "N": N, "nonresidue": NR, "hash": "Poseidon2",
            "count": count, **extra}
    for key, v in want.items():
        if f.get(key) != v:
            errors.append(f"{schema}: header {key} is {f.get(key)!r}, expected {v!r}")
    if len(f["cases"]) != f["count"]:
        errors.append(f"{schema}: {len(f['cases'])} cases, the header says {f['count']}")
    labels = [c.get("label") for c in f["cases"]]
    if None not in labels and len(set(labels)) != len(labels):
        errors.append(f"{schema}: labels are not unique")


def tag_pattern(case):
    return [("absorb", bytes.fromhex(o["label"]), o["count"]) if o["kind"] == "absorb"
            else ("squeeze", bytes.fromhex(o["label"]), o["sample"], o["count"])
            for o in case["pattern"]]


def check_state(case, z, errors, where):
    """On stateCCS, the assignment holds the statement's state (x, f(x))."""
    check_state_app(case["app"], errors, where)
    zs, x = ints(case["z"]), ints(case["statement"]["state"])
    if zs[1:1 + 2 * z.w] != x or x[z.w:] != [state_step(v) for v in x[:z.w]]:
        errors.append(f"{where}: the statement's state is not the assignment's (x, f x)")


# The setup (DR-011) -----------------------------------------------------------------------------

def key_element(seed, i, j):
    """DR-011 item 2: coefficient t is the t-th of the first 84 little-endian 8-byte words of
    SHAKE128, four blocks of its rate, that is below q, or 0 if fewer are."""
    out = hashlib.shake_128(SETUP_ID + seed + i.to_bytes(4, "little") + j.to_bytes(8, "little"))
    out = out.digest(8 * KEY_WORDS)
    kept = [w for w in (int.from_bytes(out[8 * k:8 * k + 8], "little") for k in range(KEY_WORDS))
            if w < Q]
    return [kept[t] if t < len(kept) else 0 for t in range(N)]


def ccs_words(app):
    """DR-011 item 4: n, M, s, the terms, then the matrices' cells, then the state width when it
    is not 0 (DR-014 decision 5)."""
    out = [app["rows"], app["cols"], len(app["matrices"]), len(app["terms"])]
    for T in app["terms"]:
        out += [int(T["coeff"]), len(T["mats"])] + T["mats"]
    for cells in app["matrices"]:
        out.append(len(cells))
        for c in cells:
            out += [c["row"], c["col"], int(c["val"])]
    return out + ([state_width(app)] if state_width(app) else [])


def pp_digest(seed, kappa, m, app, params, layout):
    tag_elems, (digest,) = pp_digest_words(seed, kappa, m, ccs_words(app), params, [layout])
    return tag_elems, digest


def pp_digest_words(seed, kappa, m, words, params, layouts, permutation=p2.perm):
    """DR-011 item 4's digest of a CCS given as its words, a sequence of integers, under each of
    several layouts' words of one length (DR-030's unit H7b2): the seed's 8 little-endian 32-bit
    words, κ, m, the words and the layout's words, through Poseidon2 as `permutation`. The
    layouts share the tag and the sponge over the CCS's words, absorbed once."""
    (count,) = {len(layout) for layout in layouts}
    pattern = [("absorb", b"pp/setup", 10), ("absorb", b"pp/ccs", len(words)),
               ("absorb", b"pp/layout", count), ("squeeze", b"pp/digest", KIND_F, 4)]
    tag_elems = tag(PP_DOMAIN, params, pattern)
    seed_words = [int.from_bytes(seed[4 * k:4 * k + 4], "little") for k in range(8)]
    dx = p2.Duplex(tag_elems, permutation=permutation)
    dx.absorb(seed_words + [kappa, m])
    dx.absorb(words)
    digests = []
    for layout in layouts:
        fork = copy.copy(dx)
        fork.state = list(dx.state)
        fork.absorb(layout)
        digests.append(fork.squeeze(4))
    return tag_elems, digests


# DR-033's span layout ---------------------------------------------------------------------------

def span_words(head, spans):
    """A span layout's words in pp (`spanWords`): the head, then 0 for a lane span and 1 for a
    field span."""
    return [head] + [0 if s == "lane" else 1 for s in spans]


def span_places(head, digits, spans):
    """Each span's column's first lane and width on the span layout from `head` (`spanPlace`), the
    lanes in column order: the head's `head - 1` columns take `digits` lanes each, then each span
    the next lanes, `digits` for a field span and one for a lane span."""
    out, at = [], digits * (head - 1)
    for s in spans:
        width = digits if s == "field" else 1
        out.append((at, width))
        at += width
    return out


def span_lanes(first, width, n=N):
    """A column's lanes (k, t) from its first lane: lane l is coefficient l mod n of element l / n."""
    return [divmod(l, n) for l in range(first, first + width)]


def span_elements(head, digits, spans, n=N):
    """The ring elements a span layout takes (`spanElements`): its lanes, n to an element."""
    lanes = digits * (head - 1) + sum(digits if s == "field" else 1 for s in spans)
    return -(-lanes // n)


def span_runs(runs):
    """Span runs (`span`, `start`, `len`) as spans, or None when they do not follow each other."""
    spans = []
    for r in runs:
        if r.get("start") != len(spans) or r.get("span") not in ("lane", "field"):
            return None
        spans += [r["span"]] * r["len"]
    return spans


# DR-014's chain of states -----------------------------------------------------------------------

def check_chain(errors, run, step, where):
    """DR-014 decision 6: each step's output state is the step function `step` of its input
    state."""
    for k, st in enumerate(run["steps"]):
        if ints(st["outputs"]) != step(ints(st["inputs"])):
            errors.append(f"{where} step {k}: the output state is not the step of the input state")
