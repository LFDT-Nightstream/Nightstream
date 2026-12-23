#!/usr/bin/env python3
"""Check vectors/lane_fs/ against DR-030's step on the lane cube, independently of Lean's code.

Usage:  python3 vectors/lane_fs_check.py               check the files
        python3 vectors/lane_fs_check.py --mutate NAME check them under one planted mutation
        python3 vectors/lane_fs_check.py --self-test   each mutation in turn, each must fail

From the records alone (DR-030 sections 1 to 3, on DR-027's stacked step, DR-015's sum-check,
DR-001's fold, DR-003's twist, DR-008's transcript and DR-014's public state) and vectors/README.md,
this script re-implements the step on the lane cube:

* the layout: column c's digit i on lane (k, t), coefficient t of element k, so that
  z_c = Σ_i 3^i cf(w_k)_t; the honest witness, each lane the balanced-ternary digit of its column's
  centred value and 0 where no column owns it;
* the claims at a point r' ∈ E^{6+ℓ₁}: the witness claim Σ_j coord_a(eq(bits₁(j), r'_hi)) w_j, and
  matrix claim l + 1, Σ_y coord_a(eq(bits(y), r')) Σ_{(y, c, v) ∈ M_l^priv} v col_c over the lane
  cube's rows, with col_0 = u and col_c = Σ_i 3^i tw(e_{t_i}) w_{k_i} for c ≥ 1;
* the accumulator (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u), r over all 6 + ℓ₁ coordinates and K holding s
  vectors of E^64, and its digest;
* the readings C_k: ê(r_lo) on claim 0, the constant term e_0 on claim k for k = 1, …, s, and
  μ_0 ê(r_lo) on claim 0 with K_{l} on claim l + 1 for k = s + 1; the multipliers
  G_l = Σ_k eq(λ⃗, bits(k)) C_{k,l} and their action on R_q ⊗ E through the twist;
* the accumulator's linear equation Σ_i ω_i X_i = c_0 from that action;
* the transcript, with every round of k = max(2b, deg + 1) elements of E;
* the three checks: the running claim from γ² ct(ê(β_lo) c_0) ends at
  eq(α, ρ)(NC(v_{1,0}) + γ Σ_j c_j Π_{l∈S_j}(v_{1,l} + P_l(ρ))) + γ² v_{0,s+1}, with DR-014's
  public term at the whole point ρ, and ct(Ŷ_i) = Σ_k eq(λ⃗, bits(k)) v_{i,k} for both instances;
* the output: DR-001's fold at d = 1 and t = 1, the carried point ρ, λ⃗, and the multipliers
  μ_0' = Σ_a K̃(ω_a)(ρ_lo) ẽ_a(r_hi; ρ_hi) and
  K'_{l,t} = Σ_a ẽ_a(r; ρ) ct(ê(β_lo) ω_{2(l+1)+a} X^t), the last read as tw(tw(ê_b(β_lo)) ω)_t
  in each coordinate b (Lean `kCoeffLC_eq_twRead`).

The ring, E, eq, the duplex, the tags, the round replay, the public term and DR-010's balanced
digits come from common_check.py. The ring product here packs the coefficients into one integer
product.

* tags.json: the domain, the words and the pattern at Params.v1 (65 operations) and at the step
  files' sizes, the bytes hashed and the tag;
* transcript.json: each duplex case is its step's transcript, rebuilt from the step's statement
  and proof, with the duplex's outputs; each hash case is its step's accumulator digest;
* step.json: the layout is the README's, the witness is the layout's encoding of the assignment,
  which satisfies the application; both tags, the digest, the proof's length, every challenge, the
  three checks, the output and its index; the values, the claims and F are the honest prover's
  except in F_changed and Y_coefficient_changed, which change only F or only a non-constant
  coefficient of Ŷ_1; acc_w satisfies the input's equation, and the output satisfies its own at
  acc_w + c w exactly on the unchanged cases;
* step_reject.json: each rejection's reason, whether it fails alone, and the recorded checks;
* v1's sizes (2^19 positions, κ = 17, DR-033 item 5): 25 rounds of 8 elements of E, a proof of
  5,952 bytes and an accumulator of 1,978 field elements.

The mutations plant one change in this model: `theta` reads the matrix claims through θ's weights
(3^t)_t in place of e_0, `lane` puts every digit on the next lane, `twist` makes tw the identity in
the lane readings, in the multipliers' action and in K', and `deg4` reads the coefficient rounds as
messages of 2b = 4 elements. lane_run_check.py and lane_golden_check.py import the model and the
mutations from here. It exits 1 on any mismatch.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_check as cc  # noqa: E402

ROOT = HERE / "lane_fs"
Q, N, NR, L0, NU = cc.Q, cc.N, cc.NR, cc.L0, cc.NU
ZERO, ONE = cc.ZERO, cc.ONE
FILES = {"tags": ("v1", 8), "transcript": ("v1", 4), "step": ("v1", 10), "step_reject": ("v1", 23)}
# Accepted cases that change one part of cube_folded's proof, which the step does not read: F, and
# coefficient 1 of Ŷ_1's first coordinate.
ALTERED = {"F_changed": "F", "Y_coefficient_changed": "Y1"}
CHECKS = ("final_check", "final_check_without_e", "claim_check_fresh", "claim_check_acc",
          "final_check_without_public")
WIDTH = 41  # the digits of a field value, on 41 lanes in column order
BIT_APPS = ("bits", "deg5")


# The planted mutations ---------------------------------------------------------------------------

MUTATIONS = {
    "theta": "the matrix claims read through θ's weights (3^t)_t in place of ct's e_0",
    "lane": "the layout puts every digit on the next lane",
    "twist": "the twist tw is the identity in the readings and in K'",
    "deg4": "the coefficient rounds are read as messages of 2b = 4 elements",
}
MUTATION = None


def set_mutation(name):
    global MUTATION
    MUTATION = name


def tw(c):
    """DR-003's twist of X^N + 1 on a vector of F_q: tw(c)_0 = c_0 and tw(c)_i = −c_{N−i}, so that
    ct(tw(c) p) = Σ_t c_t p_t."""
    if MUTATION == "twist":
        return list(c)
    return [c[0]] + [(Q - c[N - i]) % Q for i in range(1, N)]


def lane(k, t, m):
    """Lane (k, t) of a witness of m elements, as the model reads the layout."""
    if MUTATION == "lane":
        k, t = divmod((N * k + t + 1) % (N * m), N)
    return k, t


def matrix_reading():
    """The reading of a matrix claim, ct: the vector e_0 of E^N."""
    if MUTATION == "theta":
        return [(pow(3, t, Q), 0) for t in range(N)]
    return [ONE] + [ZERO] * (N - 1)


# The ring ----------------------------------------------------------------------------------------

SLOT = 17  # bytes a coefficient of the packed product: 64 products below q^2 stay below 2^136


def rmul(x, y):
    """The product mod X^N + 1 of two canonical ring elements, from one integer product of their
    coefficients packed SLOT bytes apart."""
    a = int.from_bytes(b"".join(c.to_bytes(SLOT, "little") for c in x), "little")
    b = int.from_bytes(b"".join(c.to_bytes(SLOT, "little") for c in y), "little")
    bs = (a * b).to_bytes(SLOT * 2 * N, "little")
    p = [int.from_bytes(bs[SLOT * k:SLOT * (k + 1)], "little") for k in range(2 * N)]
    return [(p[k] - p[k + N]) % Q for k in range(N)]


def sparse_mul(p, x):
    """p x mod X^N + 1, one shift of x for each nonzero coefficient of p."""
    out = [0] * N
    for i, a in enumerate(p):
        if a:
            shifted = [Q - v if v else 0 for v in x[N - i:]] + x[:N - i]
            out = [(o + a * v) % Q for o, v in zip(out, shifted)]
    return out


def mat_vec(key, w):
    out = []
    for row in key:
        acc = cc.zero()
        for a, b in zip(row, w):
            acc = cc.add(acc, rmul(a, b))
        out.append(acc)
    return out


def rings(xs):
    return [cc.ring(x) for x in xs]


def clog2(n):
    return (n - 1).bit_length()


# The sizes and the tags (DR-030 section 3, DR-027 section 7) -------------------------------------

class Sizes:
    """A step's sizes on the lane cube: ℓ₁ element bits, so m = 2^ℓ₁ elements and 2^{6+ℓ₁} lanes and
    rows, 2^ℓz columns, s matrices of degree deg, every round of k = max(2b, deg + 1) elements,
    J = s + 2 readings, ℓ₂ = ⌈log₂ J⌉ coordinates of λ⃗, and t = ⌈log₂ ν⌉ = 1."""

    def __init__(self, ell1, ellz, s, deg, b, kappa, w):
        self.ell1, self.ellz, self.s, self.deg, self.b = ell1, ellz, s, deg, b
        self.kappa, self.w = kappa, w
        self.m, self.ell, self.L = 2 ** ell1, L0 + ell1, cc.L_CAP
        self.J, self.t = s + 2, clog2(NU)
        self.ell2 = clog2(self.J)
        self.k = max(2 * b, deg + 1)
        self.words = cc.param_words(kappa, self.m, s)

    @classmethod
    def of_case(cls, case):
        app = case["app"]
        deg = max(len(T["mats"]) for T in app["terms"])
        return cls(case["ell1"], case["ellz"], case["s"], deg, case["b"], case["kappa"],
                   cc.state_width(app))

    def rounds(self):
        """Each round's message length in elements of E: k in every round."""
        lo = 2 * self.b if MUTATION == "deg4" else self.k
        return [lo] * L0 + [self.k] * self.ell1

    def check(self, case, errors, where):
        want = {"ell0": L0, "deg": self.deg, "m": self.m, "k": self.k, "L": self.L,
                "reads": self.J, "ell2": self.ell2, "t": self.t}
        for key, v in want.items():
            if case.get(key) != v:
                errors.append(f"{where}: {key} is {case.get(key)}, expected {v}")
        app = case["app"]
        if app["rows"] != 2 ** self.ell or app["cols"] != 2 ** self.ellz or \
                len(app["matrices"]) != self.s:
            errors.append(f"{where}: the application is not {self.s} matrices on the lane cube's "
                          f"2^{self.ell} rows and 2^{self.ellz} columns")
        if cc.ints(case["params"]) != self.words:
            errors.append(f"{where}: the parameter words are not DR-015's")


def step_pattern(z):
    """DR-027 section 7's pattern, with the rounds of z.rounds()."""
    pat = [("absorb", b"pgl/pp", 4), ("absorb", b"pgl/index", 1), ("absorb", b"acc/digest", 4),
           ("absorb", b"fresh/cm", z.kappa * N)]
    if z.w:
        pat.append(("absorb", b"pgl/state", 2 * z.w))
    pat += [("squeeze", b"sum/alpha", cc.KIND_E, z.ell), ("squeeze", b"sum/beta", cc.KIND_E, L0),
            ("squeeze", b"sum/gamma", cc.KIND_E, 1)]
    for n in z.rounds():
        pat += [("absorb", b"sum/round", 2 * n), ("squeeze", b"sum/r", cc.KIND_E, 1)]
    return pat + [("absorb", b"sum/values", 2 * 2 * z.J),
                  ("squeeze", b"sum/lambda", cc.KIND_E, z.ell2),
                  ("absorb", b"sum/claims", 2 * 2 * N), ("squeeze", b"fold/sigma", cc.KIND_C, 1),
                  ("squeeze", b"fold/delta", cc.KIND_C, 1), ("absorb", b"fold/F", z.t * N),
                  ("squeeze", b"fold/alpha", cc.KIND_C, 1), ("squeeze", b"fold/c", cc.KIND_C, 1)]


def acc_len(z):
    """The digest's input: cm, Ŷ, β, e and u as ring elements, r, λ⃗ and μ_0 as elements of E, and
    K's s N elements of E, two field elements each."""
    return (z.kappa + 2 + z.t + 2) * N + NU * (z.ell + z.ell2 + 1) + NU * z.s * N


def acc_pattern(z):
    return [("absorb", b"acc/instance", acc_len(z)), ("squeeze", b"acc/digest", cc.KIND_F, 4)]


def tags(z):
    return (cc.tag(cc.STEP_DOMAIN, z.words, step_pattern(z)),
            cc.tag(cc.ACC_DOMAIN, z.words, acc_pattern(z)))


# The layout and the encoding (DR-030 sections 1 and 2) -------------------------------------------

def lanes_of(case, z):
    """The case's layout as the model reads it: for each column, its digits' lanes (k, t)."""
    return [[lane(k, t, z.m) for k, t in col] for col in case["layout"]]


def readme_layout(cols, bits):
    """The README's layouts: on bits and deg5 column c is one bit at coefficient c mod 64 of
    element c / 64; otherwise column c ≥ 1 holds 41 digits on lanes 41 (c - 1) to 41 c - 1, lane l
    coefficient l mod 64 of element l / 64 (DR-033, item 4)."""
    if bits:
        return [[]] + [[(c // N, c % N)] for c in range(1, cols)]
    return [[]] + [[divmod(WIDTH * (c - 1) + i, N) for i in range(WIDTH)] for c in range(1, cols)]


def check_layout(lanes, cols, bits, errors, where):
    if lanes != readme_layout(cols, bits):
        errors.append(f"{where}: the layout is not the README's")


def bal_digits(v, n):
    """DR-010's n balanced-ternary digits of v's centred representative, or None if more."""
    c, out = cc.centred(v), []
    for _ in range(n):
        d = (c + 1) % 3 - 1
        out.append(d % Q)
        c = (c - d) // 3
    return out if c == 0 else None


def encode(lanes, z, m):
    """The layout's honest witness of z: each digit on its lane, 0 on the lanes no column owns."""
    w = [[0] * N for _ in range(m)]
    for c, col in enumerate(lanes):
        ds = bal_digits(z[c], len(col)) if col else []
        if ds is None:
            return None
        for (k, t), d in zip(col, ds):
            w[k][t] = d
    return w


def decode(lanes, w):
    """z = G cf(w): 1 at the constant column, Σ_i 3^i cf(w_k)_t over column c's digits elsewhere."""
    return [1] + [sum(pow(3, i, Q) * w[k][t] for i, (k, t) in enumerate(col)) % Q
                  for col in lanes[1:]]


def check_encoding(z, w, app, lanes, m, errors, where):
    """z_0 = 1, the witness has m elements with coefficients in {-1, 0, 1}, it is the layout's
    encoding of z and decodes to it, and z satisfies the application."""
    z, w = cc.ints(z), rings(w)
    if len(z) != app["cols"] or len(w) != m or z[0] != 1:
        errors.append(f"{where}: the witness or the assignment does not have the layout's sizes")
        return
    if any(c not in (0, 1, Q - 1) for r in w for c in r):
        errors.append(f"{where}: a witness coefficient is not in {{-1, 0, 1}}")
    if encode(lanes, z, m) != w:
        errors.append(f"{where}: the witness is not the layout's encoding of the assignment")
    if decode(lanes, w) != z:
        errors.append(f"{where}: the witness does not decode to the assignment")
    if any(cc.ccs_rows(app, z)):
        errors.append(f"{where}: the assignment does not satisfy the application")


def check_state_app(app, errors, where):
    """An application with a state is stateCCS with its rows padded to the lane cube."""
    if cc.state_width(app) and dict(app, rows=4) != cc.state_app():
        errors.append(f"{where}: the application has a state but is not stateCCS")


def check_state(case, z, errors, where):
    """On stateCCS, the assignment holds the statement's state (x, f(x))."""
    check_state_app(case["app"], errors, where)
    zs, x = cc.ints(case["z"]), cc.ints(case["statement"]["state"])
    if zs[1:1 + 2 * z.w] != x or x[z.w:] != [cc.state_step(v) for v in x[:z.w]]:
        errors.append(f"{where}: the statement's state is not the assignment's (x, f x)")


# The claims (DR-030 section 2) -------------------------------------------------------------------

def col_values(lanes, u, w, radix=3):
    """Each column's ring value: u at the constant column, Σ_i radix^i tw(e_{t_i}) w_{k_i} over the
    lanes (k_i, t_i) of its digits elsewhere, so that ct(col_c) = z_c."""
    tws = [tw([1 if i == t else 0 for i in range(N)]) for t in range(N)]
    out = [u]
    for col in lanes[1:]:
        acc = cc.zero()
        for i, (k, t) in enumerate(col):
            acc = cc.add(acc, cc.scale(pow(radix, i, Q), sparse_mul(tws[t], w[k])))
        out.append(acc)
    return out


def lane_claims(app, lanes, point, u, w, radix=3):
    """The 2(s + 1) claims of (u, w) at the point r' of the lane cube, claim l coordinate a at
    index 2l + a: the witness claim Σ_j coord_a(eq(bits₁(j), r'_hi)) w_j, and matrix claim l + 1,
    Σ_y coord_a(eq(bits(y), r')) Σ v col_c over the cells (y, c, v) of matrix l outside the public
    columns, computed as Σ_c (Σ_{(y, c, v)} v coord_a(eq(bits(y), r'))) col_c."""
    hi = point[L0:]
    eqh = [cc.eq_e(cc.bits(j, len(hi)), hi) for j in range(len(w))]
    out = []
    for a in range(2):
        total = cc.zero()
        for e, wj in zip(eqh, w):
            total = cc.add(total, cc.scale(e[a], wj))
        out.append(total)
    cols = col_values(lanes, u, w, radix)
    eqs = {}
    for cells in app["matrices"]:
        wt = [{}, {}]
        for c in cells:
            if cc.is_public(app, c["col"]):
                continue
            if c["row"] not in eqs:
                eqs[c["row"]] = cc.eq_e(cc.bits(c["row"], len(point)), point)
            for a in range(2):
                wt[a][c["col"]] = (wt[a].get(c["col"], 0) + int(c["val"]) * eqs[c["row"]][a]) % Q
        for a in range(2):
            total = cc.zero()
            for col, v in wt[a].items():
                total = cc.add(total, cc.scale(v, cols[col]))
            out.append(total)
    return out


# The accumulator, the readings and the multipliers (DR-030 section 3) ----------------------------

def acc_of(j):
    """An accumulator (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u) from its JSON."""
    return {"cm": rings(j["cm"]), "r": [cc.e_of(x) for x in j["r"]],
            "lam": [cc.e_of(x) for x in j["lam"]], "mu0": cc.e_of(j["mu0"]),
            "K": [[cc.e_of(x) for x in row] for row in j["K"]], "Y": rings(j["Y"]),
            "beta": rings(j["beta"]), "e": cc.ring(j["e"]), "u": cc.ring(j["u"])}


def zero_acc(z):
    """The starting accumulator: every entry 0."""
    return {"cm": [cc.zero()] * z.kappa, "r": [ZERO] * z.ell, "lam": [ZERO] * z.ell2, "mu0": ZERO,
            "K": [[ZERO] * N for _ in range(z.s)], "Y": [cc.zero()] * NU,
            "beta": [cc.zero()] * z.t, "e": cc.zero(), "u": cc.zero()}


def pairs_flat(xs):
    return [c for x in xs for c in x]


def acc_prefix(a):
    return (cc.ring_elems(a["cm"]) + pairs_flat(a["r"]) + pairs_flat(a["lam"]) + list(a["mu0"])
            + [c for row in a["K"] for c in pairs_flat(row)])


def acc_elements(a):
    """The digest's input: cm, r, λ⃗, μ_0, K, Ŷ, β, e and u, an element of E as its two coordinates,
    the constant first."""
    return acc_prefix(a) + cc.ring_elems(a["Y"] + a["beta"] + [a["e"], a["u"]])


def acc_digest(acc_tag, a, elements=acc_elements):
    dx = cc.duplex(acc_tag)
    dx.absorb(elements(a))
    return dx.squeeze(4)


def e_hat(x):
    """ê(x) on the N coefficients: eq(bits(t), x)."""
    return [cc.eq_e(cc.bits(t, L0), x) for t in range(N)]


def readings(rlo, mu0, K, s):
    """The s + 2 readings as vectors C_{k,l} ∈ E^N (None for zero): ê(r_lo) on claim 0, the matrix
    reading on claim k for k = 1, …, s, and μ_0 ê(r_lo) on claim 0 with K_l on claim l + 1."""
    eh, mat = e_hat(rlo), matrix_reading()
    C = [[(eh if k == 0 else mat) if l == k else None for l in range(s + 1)] for k in range(s + 1)]
    C.append([[cc.e_mul(mu0, x) for x in eh]] + [list(row) for row in K])
    return C


def lam_weights(lam, J):
    """eq(λ⃗, bits(k)) for each reading k < J, bits(k) the little-endian bits of k."""
    return [cc.eq_e(cc.bits(k, len(lam)), lam) for k in range(J)]


def multipliers(C, lam):
    """G_l = Σ_k eq(λ⃗, bits(k)) C_{k,l}."""
    wt = lam_weights(lam, len(C))
    G = []
    for l in range(len(C[0])):
        g = [ZERO] * N
        for k in range(len(C)):
            if C[k][l] is not None:
                g = [cc.e_add(a, cc.e_mul(wt[k], b)) for a, b in zip(g, C[k][l])]
        G.append(g)
    return G


def acc_multipliers(acc, s):
    return multipliers(readings(acc["r"][:L0], acc["mu0"], acc["K"], s), acc["lam"])


def twist_coords(C):
    """The multiplier of C ∈ E^N: g_0 + g_1 u with g_b = tw(coord_b ∘ C)."""
    return tw([x[0] for x in C]), tw([x[1] for x in C])


def mul_coord(C, y0, y1):
    """C's multiplier times y_0 + y_1 u in R_q ⊗ E, u² = NR."""
    g0, g1 = twist_coords(C)
    return (cc.add(rmul(g0, y0), cc.scale(NR, rmul(g1, y1))), cc.add(rmul(g0, y1), rmul(g1, y0)))


def stack_claim(G, X):
    """Ŷ = Σ_l G_l · X_l for the claims X (claim l at X[2l], X[2l + 1])."""
    out = [cc.zero(), cc.zero()]
    for l, g in enumerate(G):
        a, b = mul_coord(g, X[2 * l], X[2 * l + 1])
        out = [cc.add(out[0], a), cc.add(out[1], b)]
    return out


def read_values(C, X):
    """v_k = Σ_l Σ_t C_{k,l,t} (X_{2l,t} + X_{2l+1,t} u)."""
    out = []
    for row in C:
        v = ZERO
        for l, c in enumerate(row):
            if c is not None:
                for t in range(N):
                    v = cc.e_add(v, cc.e_mul(c[t], (X[2 * l][t], X[2 * l + 1][t])))
        out.append(v)
    return out


def c0_of(acc):
    """c_0 = e + Σ_a pow_a(β) Ŷ_a."""
    return cc.add(acc["e"], cc.add(acc["Y"][0], rmul(acc["beta"][0], acc["Y"][1])))


def linear_equation(acc, s):
    """The accumulator's equation Σ_i ω_i X_i = c_0 over its claims at r: X_{l,0} enters coordinate
    0 through g_0 and coordinate 1 through g_1, and X_{l,1} through NR g_1 and g_0, so
    ω_{2l} = g_0 + β_0 g_1 and ω_{2l+1} = NR g_1 + β_0 g_0."""
    beta = acc["beta"][0]
    omega = []
    for g in acc_multipliers(acc, s):
        g0, g1 = twist_coords(g)
        omega += [cc.add(g0, rmul(beta, g1)), cc.add(cc.scale(NR, g1), rmul(beta, g0))]
    return omega, c0_of(acc)


def out_generators(acc, s, beta_lo, rho):
    """The output multipliers' generators of the input's equation at (β_lo, ρ):
    μ_0' = Σ_a K̃(ω_a)(ρ_lo) ẽ_a(r_hi; ρ_hi), with K̃(ω)(x) = ct(ê(β_lo) ω a(x)), and
    K'_{l,t} = Σ_a ẽ_a(r; ρ) K_t(ω_{2(l+1)+a}), with K_t(c) = ct(ê(β_lo) c X^t) read as
    tw(tw(ê_b(β_lo)) c)_t in coordinate b."""
    omega, _ = linear_equation(acc, s)
    a0, a1 = cc.eq_table(rho[:L0])
    et_hi = cc.e_tilde(acc["r"][L0:], rho[L0:])
    mu0 = ZERO
    for a in range(2):
        k = cc.derived_claim([rmul(omega[a], a0), rmul(omega[a], a1)], beta_lo)
        mu0 = cc.e_add(mu0, cc.e_mul(k, et_hi[a]))
    eb = e_hat(beta_lo)
    tb = (tw([x[0] for x in eb]), tw([x[1] for x in eb]))
    et = cc.e_tilde(acc["r"], rho)
    K = []
    for l in range(1, s + 1):
        row = [ZERO] * N
        for a in range(2):
            k0, k1 = (tw(rmul(tb[b], omega[2 * l + a])) for b in range(2))
            row = [cc.e_add(row[t], cc.e_mul(et[a], (k0[t], k1[t]))) for t in range(N)]
        K.append(row)
    return mu0, K


def stacked_rows(app, lanes, acc, w, s):
    """The two stacked rows at the carried point: coord_a(Σ_l G_l X_l(u, w)) − Ŷ_a."""
    X = lane_claims(app, lanes, acc["r"], acc["u"], w)
    Y = stack_claim(acc_multipliers(acc, s), X)
    return [cc.sub(Y[0], acc["Y"][0]), cc.sub(Y[1], acc["Y"][1])]


def equation_holds(app, lanes, acc, w, s):
    """Σ_a pow_a(β) row_a = e."""
    r0, r1 = stacked_rows(app, lanes, acc, w, s)
    return cc.add(r0, rmul(acc["beta"][0], r1)) == acc["e"]


# The proof and the transcript (DR-027 section 7) -------------------------------------------------

def parts(z):
    """The proof's parts in bytes: the rounds, v_1, v_0, Ŷ_1, Ŷ_0 and F."""
    return [16 * n for n in z.rounds()] + [16 * z.J] * 2 + [2 * 8 * N] * 2 + [z.t * 8 * N]


def proof_len(z):
    return sum(parts(z))


def decode_proof(z, proof):
    """The rounds, v_1, v_0, Ŷ_1, Ŷ_0 and F, or None when the length is not proof_len or a word is
    not below q."""
    if len(proof) != proof_len(z):
        return None
    ws = cc.words(proof)
    if any(x >= Q for x in ws):
        return None
    chunks, pos = [], 0
    for size in parts(z):
        chunks.append(ws[pos // 8:(pos + size) // 8])
        pos += size

    def es(c):
        return [(c[2 * j], c[2 * j + 1]) for j in range(len(c) // 2)]
    rounds = [es(c) for c in chunks[:z.ell]]
    v1, v0 = es(chunks[z.ell]), es(chunks[z.ell + 1])
    Y1, Y0, F = (cc.rings_of(c) for c in chunks[z.ell + 2:])
    return {"rounds": rounds, "v1": v1, "v0": v0, "Y1": Y1, "Y0": Y0, "F": F}


def transcript(z, stmt, digest, msgs):
    """The step's operations in DR-027's order, as the vector files write them."""
    ops = [("absorb", b"pgl/pp", cc.ints(stmt["pp"])), ("absorb", b"pgl/index", [stmt["index"]]),
           ("absorb", b"acc/digest", digest), ("absorb", b"fresh/cm", cc.ring_elems(stmt["fresh"]))]
    if z.w:
        ops.append(("absorb", b"pgl/state", cc.ints(stmt["state"])))
    ops += [("squeeze", b"sum/alpha", cc.KIND_E, z.ell), ("squeeze", b"sum/beta", cc.KIND_E, L0),
            ("squeeze", b"sum/gamma", cc.KIND_E, 1)]
    for msg in msgs["rounds"]:
        ops += [("absorb", b"sum/round", pairs_flat(msg)), ("squeeze", b"sum/r", cc.KIND_E, 1)]
    ops += [("absorb", b"sum/values", pairs_flat(msgs["v1"] + msgs["v0"])),
            ("squeeze", b"sum/lambda", cc.KIND_E, z.ell2),
            ("absorb", b"sum/claims", cc.ring_elems(msgs["Y1"] + msgs["Y0"])),
            ("squeeze", b"fold/sigma", cc.KIND_C, 1), ("squeeze", b"fold/delta", cc.KIND_C, 1),
            ("absorb", b"fold/F", cc.ring_elems(msgs["F"])),
            ("squeeze", b"fold/alpha", cc.KIND_C, 1), ("squeeze", b"fold/c", cc.KIND_C, 1)]
    return ops


def run_ops(step_tag, ops):
    dx = cc.duplex(step_tag)
    outs = []
    for op in ops:
        if op[0] == "absorb":
            dx.absorb(op[2])
        else:
            outs.append(dx.squeeze(cc.PER_SAMPLE[op[2]] * op[3]))
    return outs


def ops_json(ops):
    return [{"kind": "absorb", "label": op[1].hex(), "elements": [str(x) for x in op[2]]}
            if op[0] == "absorb" else
            {"kind": "squeeze", "label": op[1].hex(), "sample": op[2], "count": op[3]}
            for op in ops]


def challenges(z, stmt, step_tag, digest, msgs):
    """Every challenge, each from the request after the transcript before it."""
    outs = run_ops(step_tag, transcript(z, stmt, digest, msgs))

    def es(xs):
        return [(xs[2 * i], xs[2 * i + 1]) for i in range(len(xs) // 2)]
    ell = z.ell
    return {"alpha": es(outs[0]), "beta_lo": es(outs[1]), "gamma": es(outs[2])[0],
            "r": [es(o)[0] for o in outs[3:3 + ell]], "lam": es(outs[3 + ell]),
            "sigma": cc.challenge_c(outs[4 + ell]), "delta": cc.challenge_c(outs[5 + ell]),
            "alpha_fold": cc.challenge_c(outs[6 + ell]), "c": cc.challenge_c(outs[7 + ell])}


def challenges_json(ch):
    def s(p):
        return [str(p[0]), str(p[1])]
    return {"alpha": [s(x) for x in ch["alpha"]], "beta_lo": [s(x) for x in ch["beta_lo"]],
            "gamma": s(ch["gamma"]), "r": [s(x) for x in ch["r"]], "lam": [s(x) for x in ch["lam"]],
            "sigma": ch["sigma"], "delta": ch["delta"], "alpha_fold": ch["alpha_fold"],
            "c": ch["c"]}


# The checks --------------------------------------------------------------------------------------

def final_check(ctx, z, ch, msgs, acc, without_e=False, without_public=False):
    """The running claim, from γ² ct(ê(β_lo) c_0), ends at
    eq(α, ρ)(NC(v_{1,0}) + γ Σ_j c_j Π_{l∈S_j}(v_{1,l+1} + P_l(ρ))) + γ² v_{0,s+1}."""
    c0 = c0_of(dict(acc, e=cc.zero()) if without_e else acc)
    gamma, rho = ch["gamma"], ch["r"]
    g2 = cc.e_mul(gamma, gamma)
    start = cc.e_mul(g2, cc.derived_claim([c0, cc.zero()], ch["beta_lo"]))
    v1, v0 = msgs["v1"], msgs["v0"]
    ys = [cc.e_add(v1[l + 1], ZERO if without_public else cc.public_term(ctx, rho, l))
          for l in range(z.s)]
    comb = ZERO
    for T in ctx["app"]["terms"]:
        p = (int(T["coeff"]) % Q, 0)
        for l in T["mats"]:
            p = cc.e_mul(p, ys[l])
        comb = cc.e_add(comb, p)
    front = cc.e_mul(cc.eq_e(ch["alpha"], rho), cc.e_add(cc.nc(v1[0], z.b), cc.e_mul(gamma, comb)))
    value = cc.e_add(front, cc.e_mul(g2, v0[z.s + 1]))
    return cc.replay(msgs["rounds"], rho, start) == value


def claim_check(ch, Y, v, J):
    """ct(Ŷ) = Σ_k eq(λ⃗, bits(k)) v_k, with ct(Ŷ) = ct(Ŷ_0) + ct(Ŷ_1) u."""
    total = ZERO
    for wk, vk in zip(lam_weights(ch["lam"], J), v):
        total = cc.e_add(total, cc.e_mul(wk, vk))
    return (Y[0][0], Y[1][0]) == total


def checks_of(ctx, z, ch, msgs, acc):
    out = {"final_check": final_check(ctx, z, ch, msgs, acc),
           "final_check_without_e": final_check(ctx, z, ch, msgs, acc, without_e=True),
           "claim_check_fresh": claim_check(ch, msgs["Y1"], msgs["v1"], z.J),
           "claim_check_acc": claim_check(ch, msgs["Y0"], msgs["v0"], z.J)}
    if z.w:
        out["final_check_without_public"] = final_check(ctx, z, ch, msgs, acc, without_public=True)
    return out


def fold(z, acc, fresh_cm, msgs, ch):
    """(cm + c fresh, ρ, λ⃗, μ_0', K', Ŷ_0 + c Ŷ_1, (σ^{2^l} + α_F δ^{2^l})_{l<t},
    Σ_{i<t} α_F^{i+1} F_i, u + c)."""
    c, sigma, delta, alpha = (cc.from_centred(ch[k]) for k in ("c", "sigma", "delta", "alpha_fold"))
    beta = [cc.add(cc.power(sigma, 2 ** l), rmul(alpha, cc.power(delta, 2 ** l)))
            for l in range(z.t)]
    e, ak = cc.zero(), cc.const(1)
    for f in msgs["F"]:
        ak = rmul(ak, alpha)
        e = cc.add(e, rmul(f, ak))
    mu0, K = out_generators(acc, z.s, ch["beta_lo"], ch["r"])
    return {"cm": [cc.add(a, rmul(c, b)) for a, b in zip(acc["cm"], fresh_cm)], "r": ch["r"],
            "lam": ch["lam"], "mu0": mu0, "K": K,
            "Y": [cc.add(a, rmul(c, b)) for a, b in zip(msgs["Y0"], msgs["Y1"])],
            "beta": beta, "e": e, "u": cc.add(acc["u"], c)}


def verify(ctx, z, acc, proof, step_tag, acc_tag, lift_cap=False, *, elements=acc_elements):
    """The verifier on ctx["statement"] with the input accumulator acc: the first reason in
    DR-027's order (a fold index of L or more, a wrong length, a word not below q, the front end's
    check), or None with the output; and the digest, messages, challenges and checks it computed."""
    stmt = ctx["statement"]
    out = {"reason": None, "output": None, "ch": None, "checks": None,
           "digest": acc_digest(acc_tag, acc, elements), "msgs": decode_proof(z, proof)}
    if out["msgs"] is not None:
        out["ch"] = challenges(z, stmt, step_tag, out["digest"], out["msgs"])
        out["checks"] = checks_of(ctx, z, out["ch"], out["msgs"], acc)
    if stmt["index"] >= z.L and not lift_cap:
        out["reason"] = "index_at_cap"
    elif out["msgs"] is None:
        out["reason"] = "length" if len(proof) != proof_len(z) else "non_canonical"
    elif not all(out["checks"][k] for k in ("final_check", "claim_check_fresh", "claim_check_acc")):
        out["reason"] = "final_check"
    else:
        out["output"] = fold(z, acc, rings(stmt["fresh"]), out["msgs"], out["ch"])
    return out


def only_check(ctx, z, acc, proof, step_tag, acc_tag, reason):
    """Whether the reason's check is the only one that fails: accepted with the cap lifted, on the
    first proof_len bytes, on the words reduced modulo q, or, for the front end's check, always."""
    if reason == "final_check":
        return True
    if reason == "index_at_cap":
        return verify(ctx, z, acc, proof, step_tag, acc_tag, lift_cap=True)["reason"] is None
    if reason == "length":
        return len(proof) > proof_len(z) and \
            verify(ctx, z, acc, proof[:proof_len(z)], step_tag, acc_tag)["reason"] is None
    reduced = b"".join((x % Q).to_bytes(8, "little") for x in cc.words(proof))
    return verify(ctx, z, acc, reduced, step_tag, acc_tag)["reason"] is None


def honest_parts(z, app, lanes, acc, w_acc, w_fresh, ch, radix=3):
    """The honest prover's values, claims and F at the challenges: the readings, with C at the
    output's generators (ρ_lo, μ_0', K'), of the claims of (1, w_fresh) and (u, w_acc) at ρ, their
    stacks under the output's multipliers, and F = 0."""
    rho = ch["r"]
    mu0, K = out_generators(acc, z.s, ch["beta_lo"], rho)
    C = readings(rho[:L0], mu0, K, z.s)
    G = multipliers(C, ch["lam"])
    X1 = lane_claims(app, lanes, rho, cc.const(1), w_fresh, radix)
    X0 = lane_claims(app, lanes, rho, acc["u"], w_acc, radix)
    return {"v1": read_values(C, X1), "v0": read_values(C, X0), "Y1": stack_claim(G, X1),
            "Y0": stack_claim(G, X0), "F": [cc.zero()] * z.t}


# v1's sizes -------------------------------------------------------------------------------------

V1 = Sizes(19, 19, 4, 7, 2, 17, 0)  # Params.v1, which the tags use: 2^19 positions, κ = 17


def check_record_sizes(errors):
    """v1's sizes at 2^19 and κ = 17 (DR-033, item 5): 25 rounds, each of 8 elements of E, a proof
    of 5,952 bytes and an accumulator of 1,978 field elements."""
    z = V1
    if z.rounds() != [8] * 25 or proof_len(z) != 5952 or acc_len(z) != 1978:
        errors.append(f"v1: {len(z.rounds())} rounds of {sorted(set(z.rounds()))} "
                      f"elements, a proof of {proof_len(z)} bytes and an accumulator of "
                      f"{acc_len(z)} elements, not 25 of 8, 5,952 and 1,978")


# The files ---------------------------------------------------------------------------------------

def load(name, errors):
    f = json.loads((ROOT / f"{name}.json").read_text())
    version, count = FILES[name]
    cc.check_header(f, f"pgl-vectors/lane_fs/{name}/{version}", count, errors, width=16, rate=12)
    return f


BITS, CUBE = Sizes(1, 7, 3, 2, 2, 2, 0), Sizes(2, 2, 3, 2, 2, 2, 0)
STATE, DEG5 = Sizes(2, 2, 3, 2, 2, 2, 1), Sizes(1, 7, 3, 5, 2, 2, 0)
TAGS = {"v1_lane_step": (cc.STEP_DOMAIN, V1, step_pattern),
        "v1_lane_acc": (cc.ACC_DOMAIN, V1, acc_pattern),
        "vectors_bits": (cc.STEP_DOMAIN, BITS, step_pattern),
        "vectors_cube": (cc.STEP_DOMAIN, CUBE, step_pattern),
        "vectors_state": (cc.STEP_DOMAIN, STATE, step_pattern),
        "vectors_deg5": (cc.STEP_DOMAIN, DEG5, step_pattern),
        "vectors_acc_bits": (cc.ACC_DOMAIN, BITS, acc_pattern),
        "vectors_acc_cube": (cc.ACC_DOMAIN, CUBE, acc_pattern)}


def check_tags(errors):
    f = load("tags", errors)
    if len(step_pattern(V1)) != 65:
        errors.append("tags.json: the pattern at Params.v1 does not have its 65 operations")
    seen = set()
    for case in f["cases"]:
        where = f"tags.json {case['label']}"
        pattern, domain = cc.tag_pattern(case), case["domain"].encode()
        if case["label"] not in TAGS:
            errors.append(f"{where}: not a tag the README names")
            continue
        seen.add(case["label"])
        want_domain, z, want_pattern = TAGS[case["label"]]
        if domain != want_domain or cc.ints(case["params"]) != z.words or \
                pattern != want_pattern(z):
            errors.append(f"{where}: the domain, the words or the pattern are not DR-030's")
        if cc.tag_input(domain, case["params"], pattern).hex() != case["input"]:
            errors.append(f"{where}: tag input differs")
        if cc.tag(domain, case["params"], pattern) != cc.ints(case["tag"]):
            errors.append(f"{where}: tag differs")
    if seen != set(TAGS):
        errors.append(f"tags.json: missing {sorted(set(TAGS) - seen)}")
    return len(f["cases"])


def context(case, z, errors, where):
    """The case's sizes, layout, tags and application; the model's lanes and tags."""
    z.check(case, errors, where)
    lanes = lanes_of(case, z)
    check_layout(lanes, case["app"]["cols"], case["app_name"] in BIT_APPS, errors, where)
    check_state_app(case["app"], errors, where)
    step_tag, acc_tag = tags(z)
    if step_tag != cc.ints(case["step_tag"]):
        errors.append(f"{where}: step tag differs")
    if acc_tag != cc.ints(case["acc_tag"]):
        errors.append(f"{where}: accumulator tag differs")
    return lanes, step_tag, acc_tag


def check_step(errors):
    f = load("step", errors)
    cases = {c["label"]: c for c in f["cases"]}
    for case in f["cases"]:
        where = f"step.json {case['label']}"
        z = Sizes.of_case(case)
        lanes, step_tag, acc_tag = context(case, z, errors, where)
        check_encoding(case["z"], case["w"], case["app"], lanes, z.m, errors, where)
        if z.w:
            check_state(case, z, errors, where)
        stmt, proof = case["statement"], bytes.fromhex(case["proof"])
        acc = acc_of(stmt["acc"])
        w, acc_w = rings(case["w"]), rings(case["acc_w"])
        v = verify(case, z, acc, proof, step_tag, acc_tag)
        if v["digest"] != cc.ints(case["acc_digest"]):
            errors.append(f"{where}: accumulator digest differs")
        if case["proof_len"] != proof_len(z) or len(proof) != proof_len(z):
            errors.append(f"{where}: proof length is not DR-030's")
        if v["msgs"] is None or challenges_json(v["ch"]) != case["challenges"]:
            errors.append(f"{where}: derived challenges differ")
            continue
        if v["reason"] is not None or not case["accept"]:
            errors.append(f"{where}: the verifier gives {v['reason']}, the case says accept")
            continue
        if v["output"] != acc_of(case["output"]) or case["output_index"] != stmt["index"] + 1:
            errors.append(f"{where}: the output differs from the case's")
        honest = honest_parts(z, case["app"], lanes, acc, acc_w, w, v["ch"])
        changed = {k for k in honest if honest[k] != v["msgs"][k]}
        want = {ALTERED[case["label"]]} if case["label"] in ALTERED else set()
        if changed != want:
            errors.append(f"{where}: the parts {sorted(changed)} are not the honest prover's, "
                          f"expected {sorted(want)}")
        if case["label"] == "Y_coefficient_changed":
            Y1, H1 = v["msgs"]["Y1"], honest["Y1"]
            if Y1[1] != H1[1] or [i for i in range(N) if Y1[0][i] != H1[0][i]] != [1]:
                errors.append(f"{where}: Ŷ_1 is not the honest one with coefficient 1 changed")
        if case["label"] in ALTERED and v["output"] == acc_of(cases["cube_folded"]["output"]):
            errors.append(f"{where}: the output equals cube_folded's")
        if not equation_holds(case["app"], lanes, acc, acc_w, z.s):
            errors.append(f"{where}: acc_w does not satisfy the input accumulator's equation")
        c = cc.from_centred(v["ch"]["c"])
        w_out = [cc.add(a, rmul(c, b)) for a, b in zip(acc_w, w)]
        if equation_holds(case["app"], lanes, v["output"], w_out, z.s) != \
                (case["label"] not in ALTERED):
            errors.append(f"{where}: the output's equation at acc_w + c w is not as expected")
    return len(f["cases"]), cases


def compact_elements(a):
    return acc_prefix(a) + cc.ring_elems(a["beta"] + [c0_of(a), a["u"]])


def check_compact(errors, cube):
    fixture = json.loads((ROOT / "compact_v2.json").read_text())
    if (fixture["schema"], fixture["fixture"], len(fixture["steps"])) != (
            "pgl-vectors/lane_fs/compact/v2", "cube", 2):
        errors.append("compact_v2.json: expected two compact folds on the cube fixture")
        return
    z = Sizes.of_case(cube)
    acc = zero_acc(z)
    pattern = [("absorb", b"acc/instance", len(compact_elements(acc))),
               ("squeeze", b"acc/digest", cc.KIND_F, 4)]
    tag = cc.tag(b"ProtogaLattice/v2/acc-c0/poseidon2", z.words, pattern)
    if tag != cc.ints(fixture["tag"]):
        errors.append("compact_v2.json: accumulator tag differs")
    step_tag, _ = tags(z)
    for index, step in enumerate(fixture["steps"]):
        where = f"compact_v2.json fold {index}"
        case = {**cube, "statement": {**cube["statement"], "index": index}}
        result = verify(case, z, acc, bytes.fromhex(step["proof"]), step_tag, tag,
                        elements=compact_elements)
        if result["digest"] != cc.ints(step["input_digest"]):
            errors.append(f"{where}: input accumulator digest differs")
        if result["reason"] is not None:
            errors.append(f"{where}: verifier rejected the proof ({result['reason']})")
            return
        folded = result["output"]
        c0 = c0_of(folded)
        if c0 != cc.ring(step["c0"]):
            errors.append(f"{where}: c0 differs")
        acc = {**folded, "Y": [cc.zero() for _ in range(NU)], "e": c0}
        if acc_digest(tag, acc, compact_elements) != cc.ints(step["output_digest"]):
            errors.append(f"{where}: output accumulator digest differs")


def check_transcript(errors, steps):
    """Each duplex case is its step's transcript, rebuilt from the step's statement and proof, with
    the duplex's outputs; each hash case is its step's accumulator digest."""
    f = load("transcript", errors)
    for case in f["cases"]:
        where = f"transcript.json {case['label']}"
        step = steps.get(case.get("step"))
        if step is None:
            errors.append(f"{where}: names no case of step.json")
            continue
        z = Sizes.of_case(step)
        step_tag, acc_tag = tags(z)
        if case["type"] == "duplex":
            msgs = decode_proof(z, bytes.fromhex(step["proof"]))
            if msgs is None:
                errors.append(f"{where}: the step's proof does not decode")
                continue
            ops = transcript(z, step["statement"], cc.ints(step["acc_digest"]), msgs)
            if cc.ints(case["tag"]) != step_tag or case["ops"] != ops_json(ops):
                errors.append(f"{where}: the operations are not the step's transcript")
            if [cc.ints(o) for o in case["outputs"]] != run_ops(step_tag, ops):
                errors.append(f"{where}: duplex outputs differ")
            if [(op[0], op[1], len(op[2])) if op[0] == "absorb" else op for op in ops] != \
                    step_pattern(z):
                errors.append(f"{where}: the operations do not follow the step's pattern")
        elif case["type"] == "hash":
            acc = acc_of(step["statement"]["acc"])
            if cc.ints(case["tag"]) != acc_tag or cc.ints(case["input"]) != acc_elements(acc) \
                    or case["n"] != 4:
                errors.append(f"{where}: the input is not the accumulator's elements")
            if cc.ints(case["output"]) != acc_digest(acc_tag, acc):
                errors.append(f"{where}: the digest differs")
            if case["label"] == "digest_zero_bits" and acc != zero_acc(z):
                errors.append(f"{where}: the step's accumulator is not the zero accumulator")
        else:
            errors.append(f"{where}: unknown type {case['type']}")
    return len(f["cases"])


def check_reject(errors):
    """Each case's reason in the verifier's order, whether it fails alone, and the recorded checks;
    every reason fails alone in some case; some case fails only a check of λ⃗ and some only the
    final check; and each weakened verifier accepts some case the real one rejects."""
    f = load("step_reject", errors)
    alone, seen = set(), {"claim_only": False, "final_only": False, "without_e": False,
                          "without_public": False}
    for case in f["cases"]:
        where = f"step_reject.json {case['label']}"
        z = Sizes.of_case(case)
        _, step_tag, acc_tag = context(case, z, errors, where)
        acc, proof = acc_of(case["statement"]["acc"]), bytes.fromhex(case["proof"])
        v = verify(case, z, acc, proof, step_tag, acc_tag)
        if v["digest"] != cc.ints(case["acc_digest"]):
            errors.append(f"{where}: accumulator digest differs")
        if case["accept"] or v["reason"] != case["reason"]:
            errors.append(f"{where}: the reason is {v['reason']}, the case says {case['reason']}")
        checks = v["checks"] or {}
        for key in CHECKS:
            if case.get(key) != checks.get(key):
                errors.append(f"{where}: {key} is {checks.get(key)}, the case says {case.get(key)}")
        only = only_check(case, z, acc, proof, step_tag, acc_tag, v["reason"])
        if only != case["only_check"]:
            errors.append(f"{where}: only_check is {only}, the case says {case['only_check']}")
        if only:
            alone.add(v["reason"])
        if checks and case["statement"]["index"] < z.L:
            claims = checks["claim_check_fresh"] and checks["claim_check_acc"]
            seen["claim_only"] |= checks["final_check"] and not claims
            seen["final_only"] |= claims and not checks["final_check"]
            seen["without_e"] |= claims and checks["final_check_without_e"] and \
                not checks["final_check"]
            seen["without_public"] |= claims and checks.get("final_check_without_public", False) \
                and not checks["final_check"]
    for want in cc.REASONS:
        if want not in alone:
            errors.append(f"step_reject.json: no case fails {want} alone")
    for key, ok in seen.items():
        if not ok:
            errors.append(f"step_reject.json: no case for {key}")
    return len(f["cases"])


def check():
    errors = []
    check_record_sizes(errors)
    n_tags = check_tags(errors)
    n_step, steps = check_step(errors)
    check_compact(errors, steps["cube"])
    n_tr = check_transcript(errors, steps)
    n_rej = check_reject(errors)
    return errors, (f"lane_fs: {n_tags} tags, {n_tr} transcript cases and {n_step} steps match "
                    f"DR-030, two compact folds agree, and {n_rej} rejections fail for their stated reasons")


# The command line --------------------------------------------------------------------------------

def run_cli(check_fn, argv):
    """No flag: check the vectors, exit 1 on any mismatch. --mutate NAME: check them under one
    planted mutation of the model, which must make the check fail, so it exits 1. --self-test: each
    mutation in turn; it exits 0 only when every one makes the check fail with a mismatch."""
    if not argv:
        errors, summary = check_fn()
        for e in errors:
            print(e, file=sys.stderr)
        if errors:
            return 1
        print(summary)
        return 0
    if len(argv) == 2 and argv[0] == "--mutate" and argv[1] in MUTATIONS:
        set_mutation(argv[1])
        errors, _ = check_fn()
        for e in errors:
            print(e, file=sys.stderr)
        print(f"mutation {argv[1]} ({MUTATIONS[argv[1]]}): {len(errors)} mismatches",
              file=sys.stderr)
        return 1 if errors else 0
    if argv == ["--self-test"]:
        caught = 0
        for name, what in MUTATIONS.items():
            set_mutation(name)
            try:
                errors, _ = check_fn()
            except Exception as ex:  # a crash is not a mismatch the checks found
                errors, crash = [], f"{type(ex).__name__}: {ex}"
            else:
                crash = None
            if errors:
                caught += 1
                print(f"{name} ({what}): rejected, {len(errors)} mismatches, first: {errors[0]}")
            else:
                print(f"{name} ({what}): NOT rejected" + (f", crashed: {crash}" if crash else ""))
        set_mutation(None)
        print(f"self-test: {caught} of {len(MUTATIONS)} mutations rejected")
        return 0 if caught == len(MUTATIONS) else 1
    print(__doc__.split("\n\n")[1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(run_cli(check, sys.argv[1:]))
