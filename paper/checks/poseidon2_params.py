"""DR-008's Poseidon2 parameters for v1's field F_q, q = 2^64 - 59 (DR-022, DR-025, DR-026).

Plain Python. It reimplements the Poseidon2 reference's parameter rules (HorizenLabs/poseidon2,
poseidon2_rust_params.sage at 055bde3, read, not run) and checks the reimplementation against
published parameters before applying it to q:

1. Round numbers: the reference's security inequalities and search, with its margin (R_F + 2,
   R_P * 1.075), reproduce the published (R_F, R_P) for Goldilocks, BabyBear, KoalaBear,
   Mersenne-31 and BN254. DR-025's rule takes the larger of that R_P and the smallest R_P with
   ePrint 2026/1905's conservative bound C_res2 = alpha^(2.5 (R_F - 1) + 1.5 R_P) >= 2^128 at the
   chosen R_F.
2. Round constants: the reference's Grain LFSR reproduces the published Goldilocks constants at
   widths 8, 12 and 16.
3. The internal matrix M_I = J + diag(d): the reference's generate_matrix_partial. It continues
   the Grain stream after the round constants, draws t words of n bits, reads each mod p as D_i,
   and keeps the first draw for which M = J - I + diag(D) meets its condition: the minimal
   polynomial of M^k is irreducible of degree t for every k <= 2t. Then d = D - 1. This
   reproduces HorizenLabs' published diagonals for Goldilocks at widths 8, 12 and 16 and for
   BabyBear at width 16. The reference then requires its subspace-trail algorithms. With one
   S-box, algorithms 2 and 3 say that e_0 generates F_p^t under M^k for every k <= 4t, which the
   script checks. Algorithm 1 follows from the minimal-polynomial condition for k <= t - 1: M^k
   then has no eigenvalue in F_p and no invariant subspace but 0 and F_p^t (inferred). The
   reference's other procedure, generate_matrix_partial_small_entries, takes entries in {2, ..., 5}.
   It cannot serve at t >= 5: two equal entries give M the eigenvector e_i - e_j. v1's diagonal
   (DR-025) is SuperNeo's list of small integers instead, and the script checks the reference's
   conditions on it: the minimal polynomials, the subspace trails, an invertible M_I, and
   D = d + 1 with distinct entries outside {0, 1}, which published diagonals meet too.
4. The external matrix M_E = circ(2 M4, M4, M4, M4) with Plonky3's M4 = circ(2, 3, 1, 1): every
   square submatrix of M4 has a nonzero determinant mod p, so M4 is MDS.
5. The permutation: with our generator's constants it reproduces HorizenLabs' published
   Goldilocks width-12 known-answer vector (their diagonal and 4x4 matrix), and Plonky3's
   published width-16 vector (`default_goldilocks_poseidon2_16`, p3-goldilocks 0.8.0: their
   diagonal and their 4x4 matrix circ(2, 3, 1, 1)), whose round constants are our generator's.

v1's instance (DR-026), the one SuperNeo uses: t = 16, capacity 4, rate 12, x^7, 8 full and 22
partial rounds, the reference's Grain constants for (8, 22), the internal diagonal [1, 2, -2, 3,
-3, 4, -4, -5, 6, -6, 7, -7, 8, -8, 9, -9] in F_q, and Plonky3's M4. The script pins, by
assertions: the parameters, the bound, the SHA-256 of the constants and the diagonal and the
permutation of (0, ..., 15), both equal to SuperNeo's published values, DR-008's tags for v1's
step, DR-030's step on the lane cube, and its accumulator, both equal to the tags Lean emits
(vectors/lane_fs/tags.json), a step's samples and an accumulator digest on fixed inputs, the
permutation counts, equal to Lean's `V1LaneSpongeCalls`, and the cost table. The tags, samples and
digest depend on DR-007's 12 parameter words, which the script checks against Lean's
vectors/params/v1.json with the step's proof length and accumulator size.

`python3 poseidon2_params.py` checks vectors/poseidon2/v1.json, the constants, diagonal and
permutation that Lean and Rust reproduce; `--write` rewrites it.
"""
import hashlib
import json
import sys
from fractions import Fraction
from itertools import combinations
from math import ceil, floor, gcd, lgamma, log
from pathlib import Path

Q = 2**64 - 59
GOLDILOCKS = 2**64 - 2**32 + 1
BABYBEAR = 2**31 - 2**27 + 1
KOALABEAR = 2**31 - 2**24 + 1
M31 = 2**31 - 1
BN254 = 0x30644E72E131A029B85045B68181585D2833E84879B9709143E1F593F0000001


# 1. Round numbers ------------------------------------------------------------------------------

def log_base(x, b):
    return log(x) / log(b)


def log2_binomial(n, k):
    return (lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)) / log(2)


def secure(p, t, R_F, R_P, alpha, M):
    """The reference's sat_inequiv_alpha: statistical, interpolation and three Groebner bounds,
    and the 2023/537 binomial bound."""
    n = p.bit_length()
    R_F_1 = 6 if M <= floor(log_base(p, 2) - (alpha - 1) / 2.0) * (t + 1) else 10
    R_F_2 = 1 + ceil(log_base(2, alpha) * min(M, n)) + ceil(log_base(t, alpha)) - R_P
    R_F_3 = log_base(2, alpha) * min(M, log_base(p, 2)) - R_P
    R_F_4 = t - 1 + log_base(2, alpha) * min(M / (t + 1), log_base(p, 2) / 2) - R_P
    R_F_5 = (t - 2 + M / (2 * log_base(alpha, 2)) - R_P) / (t - 1)
    R_F_max = max(ceil(R_F_1), ceil(R_F_2), ceil(R_F_3), ceil(R_F_4), ceil(R_F_5))
    r = floor(t / 3)
    over = (R_F - 1) * t + R_P + r + r * (R_F / 2) + R_P + alpha
    under = r * (R_F / 2) + R_P + alpha
    return R_F >= R_F_max and ceil(2 * log2_binomial(over, under)) >= M


def round_numbers(p, t, alpha, M=128):
    """The reference's find_FD_round_numbers with the margin, for the cost t R_F + R_P, keeping
    its loop as written (the margin updates R_P_t inside the R_F loop)."""
    best, best_cost = None, float("inf")
    for R_P_t in range(1, 500):
        for R_F_t in range(4, 100, 2):
            if secure(p, t, R_F_t, R_P_t, alpha, M):
                R_F_t += 2
                R_P_t = int(ceil(R_P_t * 1.075))
                cost = t * R_F_t + R_P_t
                if cost < best_cost or (cost == best_cost and R_F_t < best[0]):
                    best, best_cost = (R_F_t, R_P_t), cost
    return best


def resultant_exponent(R_F, R_P):
    """2 log_alpha C_res2 = 5 (R_F - 1) + 3 R_P: ePrint 2026/1905's conservative bound for its
    bivariate resultant attack (section 6), doubled to stay an integer."""
    return 5 * (R_F - 1) + 3 * R_P


def resultant_log2_hundredths(alpha, R_F, R_P):
    """100 log2 C_res2, rounded: the k with 2^(2k - 1) <= C_res2^200 < 2^(2k + 1)."""
    return (alpha ** (100 * resultant_exponent(R_F, R_P))).bit_length() // 2


def shared_round_numbers(p, t, alpha, M=128):
    """DR-025's rule: the reference's (R_F, R_P), with R_P raised to the smallest that keeps
    C_res2 >= 2^M at that R_F."""
    R_F, R_P = round_numbers(p, t, alpha, M)
    R_P_res = next(r for r in range(1, 500) if alpha ** resultant_exponent(R_F, r) >= 2 ** (2 * M))
    return R_F, max(R_P, R_P_res)


def smallest_alpha(p):
    return next(a for a in range(3, 100) if gcd(a, p - 1) == 1)


PUBLISHED = [  # (name, p, t, alpha, R_F, R_P): Plonky3 and HorizenLabs instances
    ("Goldilocks", GOLDILOCKS, 8, 7, 8, 22), ("Goldilocks", GOLDILOCKS, 12, 7, 8, 22),
    ("Goldilocks", GOLDILOCKS, 16, 7, 8, 22), ("BabyBear", BABYBEAR, 16, 7, 8, 13),
    ("BabyBear", BABYBEAR, 24, 7, 8, 21), ("KoalaBear", KOALABEAR, 16, 3, 8, 20),
    ("KoalaBear", KOALABEAR, 24, 3, 8, 23), ("Mersenne-31", M31, 16, 5, 8, 14),
    ("Mersenne-31", M31, 24, 5, 8, 22), ("BN254", BN254, 3, 5, 8, 56),
]
for name, p, t, alpha, R_F, R_P in PUBLISHED:
    assert smallest_alpha(p) == alpha, (name, smallest_alpha(p))
    assert round_numbers(p, t, alpha) == (R_F, R_P), (name, t, round_numbers(p, t, alpha))


# 2. Round constants ----------------------------------------------------------------------------

def grain(p, t, R_F, R_P, sbox=0, field=1):
    """The reference's Grain LFSR: 80 initial bits, 160 discarded, then self-shrinking pairs."""
    n = p.bit_length()
    bits = [int(c) for c in (format(field, "02b") + format(sbox, "04b") + format(n, "012b")
                             + format(t, "012b") + format(R_F, "010b") + format(R_P, "010b"))]
    bits += [1] * 30

    def step():
        b = bits[62] ^ bits[51] ^ bits[38] ^ bits[23] ^ bits[13] ^ bits[0]
        bits.pop(0)
        bits.append(b)
        return b

    for _ in range(160):
        step()
    while True:
        first, second = step(), step()
        if first == 1:
            yield second


def field_elements(gen, p, count):
    n = p.bit_length()
    out = []
    while len(out) < count:
        v = int("".join(str(next(gen)) for _ in range(n)), 2)
        if v < p:
            out.append(v)
    return out


def round_constants(p, t, R_F, R_P):
    """R_F t + R_P constants: t per full round, one per partial round, in round order."""
    flat = field_elements(grain(p, t, R_F, R_P), p, R_F * t + R_P)
    rounds, i = [], 0
    for r in range(R_F + R_P):
        k = t if r < R_F // 2 or r >= R_F // 2 + R_P else 1
        rounds.append(flat[i:i + k])
        i += k
    return rounds


HL_GOLDILOCKS_8 = round_constants(GOLDILOCKS, 8, 8, 22)
assert HL_GOLDILOCKS_8[0][:3] == [0xdd5743e7f2a5a5d9, 0xcb3a864e58ada44b, 0xffa2449ed32f8cdc]
# Plonky3's GOLDILOCKS_POSEIDON2_RC_16_*: the same generator at t = 16.
P3_GOLDILOCKS_16 = round_constants(GOLDILOCKS, 16, 8, 22)
assert P3_GOLDILOCKS_16[0][:3] == [0x15ebea3fc73397c3, 0xd73cd9fbfe8e275c, 0x8c096bfce77f6c26]
assert P3_GOLDILOCKS_16[4] == [0x28eff4b01103d100] and P3_GOLDILOCKS_16[25] == [0xde884e9a17ced59e]
assert P3_GOLDILOCKS_16[-1][-1] == 0x400d2bf56aa2a577


# 3. Linear layers ------------------------------------------------------------------------------

HL_M4 = [[5, 7, 1, 3], [4, 6, 1, 1], [1, 3, 5, 7], [1, 1, 4, 6]]
P3_M4 = [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]]


def external_matrix(t, m4=P3_M4):
    """circ(2 M4, M4, ..., M4) for t a multiple of 4."""
    return [[(2 if i // 4 == j // 4 else 1) * m4[i % 4][j % 4] for j in range(t)] for i in range(t)]


def internal_matrix(p, diag):
    t = len(diag)
    return [[(1 + (diag[i] if i == j else 0)) % p for j in range(t)] for i in range(t)]


def mat_mul(A, B, p):
    return [[sum(a * b for a, b in zip(row, col)) % p for col in zip(*B)] for row in A]


def charpoly(A, p):
    """Characteristic polynomial, low degree first, by Hessenberg reduction."""
    n = len(A)
    H = [row[:] for row in A]
    for m in range(1, n - 1):
        piv = next((i for i in range(m, n) if H[i][m - 1] % p), None)
        if piv is None:
            continue
        if piv != m:
            H[m], H[piv] = H[piv], H[m]
            for row in H:
                row[m], row[piv] = row[piv], row[m]
        inv = pow(H[m][m - 1], p - 2, p)
        for i in range(m + 1, n):
            u = H[i][m - 1] * inv % p
            if u:
                H[i] = [(a - u * b) % p for a, b in zip(H[i], H[m])]
                for row in H:
                    row[m] = (row[m] + u * row[i]) % p
    polys = [[1]]
    for k in range(n):
        nxt = poly_sub(poly_mul([-H[k][k] % p, 1], polys[k], p), [0], p)
        prod = 1
        for i in range(k - 1, -1, -1):
            prod = prod * H[i + 1][i] % p
            nxt = poly_sub(nxt, [prod * H[i][k] % p * c % p for c in polys[i]], p)
        polys.append(nxt)
    return trim(polys[n])


def trim(a):
    while len(a) > 1 and a[-1] == 0:
        a = a[:-1]
    return a


def poly_mul(a, b, p):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] = (r[i + j] + x * y) % p
    return trim(r)


def poly_sub(a, b, p):
    n = max(len(a), len(b))
    return trim([((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)])


def poly_mod(a, f, p):
    a = trim(a[:])
    inv = pow(f[-1], p - 2, p)
    while len(a) >= len(f) and a != [0]:
        c, s = a[-1] * inv % p, len(a) - len(f)
        a = trim([(x - c * f[i - s]) % p if i >= s else x for i, x in enumerate(a)])
    return a


def poly_gcd(a, b, p):
    while trim(b) != [0]:
        a, b = b, poly_mod(a, b, p)
    return a


def irreducible(f, p):
    """Ben-Or's test: f has no factor of degree i <= n/2, so gcd(f, x^(p^i) - x) = 1 for each."""
    h = [0, 1]
    for _ in range((len(f) - 1) // 2):
        r, base, e = [1], h, p
        while e:
            if e & 1:
                r = poly_mod(poly_mul(r, base, p), f, p)
            base = poly_mod(poly_mul(base, base, p), f, p)
            e >>= 1
        h = r
        if len(poly_gcd(f, poly_sub(h, [0, 1], p), p)) != 1:
            return False
    return True


def krylov_full(A, p):
    """e_0, A e_0, ..., A^(t-1) e_0 span F_p^t."""
    t = len(A)
    v, rows = [1] + [0] * (t - 1), []
    for _ in range(t):
        rows.append(v)
        v = [sum(a * b for a, b in zip(row, v)) % p for row in A]
    return rank(rows, p) == t


def rank(rows, p):
    rows, r = [row[:] for row in rows], 0
    for c in range(len(rows[0])):
        piv = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = pow(rows[r][c], p - 2, p)
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                u = rows[i][c] * inv % p
                rows[i] = [(a - u * b) % p for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def minpoly_ok(p, diag):
    """The reference's check_minpoly_condition: the minimal polynomial of M_I^k is irreducible of
    degree t for k <= 2t. It has degree t exactly when it is the characteristic polynomial."""
    t = len(diag)
    M = internal_matrix(p, diag)
    P = M
    for _ in range(2 * t):
        if not irreducible(charpoly(P, p), p):
            return False
        P = mat_mul(P, M, p)
    return True


def trails_ok(p, diag):
    """The reference's algorithms 2 and 3 with one S-box: e_0 generates F_p^t under M_I^k, k <= 4t."""
    M = internal_matrix(p, diag)
    P = M
    for _ in range(4 * len(diag)):
        if not krylov_full(P, p):
            return False
        P = mat_mul(P, M, p)
    return True


def distinct_outside_01(p, diag):
    """M_I's diagonal D = d + 1 has distinct entries, none of them 0 or 1."""
    D = [(d + 1) % p for d in diag]
    return len(set(D)) == len(D) and not set(D) & {0, 1}


def reference_diagonal(p, t, R_F, R_P):
    """The reference's generate_matrix_partial: after the round constants, draw t words of n bits
    from the same Grain stream, each read mod p as D_i, until J - I + diag(D) passes minpoly_ok.
    Returns the number of rejected draws and d = D - 1, the diagonal of M_I = J + diag(d)."""
    gen, n = grain(p, t, R_F, R_P), p.bit_length()
    field_elements(gen, p, R_F * t + R_P)
    for draw in range(1000):
        diag = [(int("".join(str(next(gen)) for _ in range(n)), 2) - 1) % p for _ in range(t)]
        if minpoly_ok(p, diag):
            return draw, diag
    raise AssertionError("no diagonal in 1000 draws")


def mds(m, p):
    """Every square submatrix has a nonzero determinant mod p."""
    def det(a):
        if len(a) == 1:
            return a[0][0]
        return sum((-1) ** j * a[0][j] * det([row[:j] + row[j + 1:] for row in a[1:]])
                   for j in range(len(a)))
    n = len(m)
    return all(det([[m[i][j] for j in cols] for i in rows]) % p
               for k in range(1, n + 1) for rows in combinations(range(n), k)
               for cols in combinations(range(n), k))


assert irreducible([1, 0, 1], 7) and not irreducible([1, 0, 1], 5) and not irreducible([0, 1, 1], 7)
assert irreducible([1, 1, 0, 1], 5) and not irreducible([3, 1, 0, 1], 5)
assert charpoly([[0, 1], [1, 0]], 7) == [6, 0, 1] and charpoly([[1, 2, 0], [0, 3, 1], [4, 0, 2]], 7) == [0, 4, 1, 1]


# 4. The permutation ---------------------------------------------------------------------------

def permute(state, p, alpha, R_F, R_P, rc, diag, m4=P3_M4):
    """M_E, then R_F/2 full rounds, R_P partial rounds and R_F/2 full rounds. M_I maps x to
    y_i = sum(x) + diag_i x_i, as the reference's mat_internal_diag_m_1."""
    ME = external_matrix(len(state), m4)

    def ext(x):
        return [sum(m * v for m, v in zip(row, x)) % p for row in ME]

    x = ext(state)
    for r, consts in enumerate(rc):
        if r < R_F // 2 or r >= R_F // 2 + R_P:
            x = ext([pow((v + c) % p, alpha, p) for v, c in zip(x, consts)])
        else:
            x[0] = pow((x[0] + consts[0]) % p, alpha, p)
            total = sum(x) % p
            x = [(total + d * v) % p for d, v in zip(diag, x)]
    return x


# HorizenLabs' Goldilocks instances (poseidon2_instance_goldilocks.rs, and the width-12
# known-answer test in poseidon2.rs): the constants and the diagonal come from our Grain generator
# (the diagonal is checked below), and the permutation of (0, ..., 11) must match theirs.
assert HL_GOLDILOCKS_8[4][0] == 0x488897d85ff51f56 and HL_GOLDILOCKS_8[5][0] == 0x1140737ccb162218
assert HL_GOLDILOCKS_8[6][0] == 0xa7eeb9215866ed35 and HL_GOLDILOCKS_8[-1][0] == 0xe9dd318bae1f3961
HL_GOLDILOCKS_12 = round_constants(GOLDILOCKS, 12, 8, 22)
assert HL_GOLDILOCKS_12[0][:3] == [0x13dcf33aba214f46, 0x30b3b654a1da6d83, 0x1fc634ada6159b56]
HL_DIAG_12 = [0xc3b6c08e23ba9300, 0xd84b5de94a324fb6, 0x0d0c371c5b35b84f, 0x7964f570e7188037,
              0x5daf18bbd996604b, 0x6743bc47b9595257, 0x5528b9362c59bb70, 0xac45e25b7127b68b,
              0xa2077d7dfbb606b5, 0xf3faac6faee378ae, 0x0c6388b51545e883, 0xd27dbb6944917b60]
HL_KAT_12 = [0x01eaef96bdf1c0c1, 0x1f0d2cc525b2540c, 0x6282c1dfe1e0358d, 0xe780d721f698e1e6,
             0x280c0b6f753d833b, 0x1b942dd5023156ab, 0x43f0df3fcccb8398, 0xe8e8190585489025,
             0x56bdbf72f77ada22, 0x7911c32bf9dcd705, 0xec467926508fbe67, 0x6a50450ddf85a6ed]
assert permute(list(range(12)), GOLDILOCKS, 7, 8, 22, HL_GOLDILOCKS_12, HL_DIAG_12, HL_M4) == HL_KAT_12

# HorizenLabs' published MAT_DIAG*_M_1 are the reference's diagonals: the draw that passes, after
# the given number of rejected draws, is theirs (first and last entries shown for 8 and 16).
assert reference_diagonal(GOLDILOCKS, 12, 8, 22) == (8, HL_DIAG_12)
assert distinct_outside_01(GOLDILOCKS, HL_DIAG_12)
for p, t, R_P, draws, first, last in [
        (GOLDILOCKS, 8, 22, 3, 0xa98811a1fed4e3a5, 0x3f7af9125da962fe),
        (GOLDILOCKS, 16, 22, 46, 0xde9b91a467d6afc0, 0x774487b8c40089bb),
        (BABYBEAR, 16, 13, 18, 0x0a632d94, 0x5231c802)]:
    draw, diag = reference_diagonal(p, t, 8, R_P)
    assert (draw, diag[0], diag[-1]) == (draws, first, last), (p, t, draw)
    assert distinct_outside_01(p, diag)

# Plonky3's default Goldilocks width-16 instance (MATRIX_DIAG_16_GOLDILOCKS:
# -2, 1, 2, 1/2, 3, 4, -1/2, -3, -4, 1/2^3, 1/2^4, 1/2^5, -1/2^3, -1/2^4, -1/2^5, 1/2^32) and its
# known-answer test test_default_goldilocks_poseidon2_width_16.
G = GOLDILOCKS
P3_DIAG_16 = [-2, 1, 2, pow(2, -1, G), 3, 4, -pow(2, -1, G), -3, -4, pow(8, -1, G), pow(16, -1, G),
              pow(32, -1, G), -pow(8, -1, G), -pow(16, -1, G), -pow(32, -1, G), pow(2**32, -1, G)]
P3_DIAG_16 = [d % G for d in P3_DIAG_16]
assert P3_DIAG_16[0] == 0xfffffffeffffffff and P3_DIAG_16[15] == 0xfffffffe00000002
assert distinct_outside_01(GOLDILOCKS, P3_DIAG_16)
P3_KAT_16_IN = [0x4d3f967fab9d4979, 0x57e1fba55677697e, 0x57429a86e75a3774, 0x31d379f3a592b5eb,
                0x497232e1b648e3f1, 0x325a7db57173c39e, 0xa802252d78bee916, 0x8920f55e154adef8,
                0xa1225bc9c7913658, 0xd687be5097ffd038, 0x89f514ef0c913e48, 0x21fd4a9cf548cd84,
                0x570a1586ada436ff, 0x46bfbf38ccd740ae, 0x23651b3f3ab26484, 0xe90f3b02127fa552]
P3_KAT_16_OUT = [0xf0f7717837c7032a, 0xf12fbcc838feb15b, 0xd8661f6fa4165ad8, 0x351cdc546760d1a9,
                 0x99474334bf02445f, 0x46fc4e9ceb376d6a, 0x4601808321fcd920, 0xc58bfd0342dc60df,
                 0xb7f3acd43f3c029c, 0x5c7afa6a6997dfc5, 0xecbef8b82906c887, 0xd490e3b4e945d87c,
                 0x31866766b83ebe0b, 0xb32d52f6e7a5bea2, 0x9522431667b3c5f9, 0xeaf5638a69518f65]
assert permute(P3_KAT_16_IN, GOLDILOCKS, 7, 8, 22, P3_GOLDILOCKS_16, P3_DIAG_16) == P3_KAT_16_OUT


# 5. v1's parameters ----------------------------------------------------------------------------

# The values this script computes for v1 and pins. The tags, the samples and the accumulator digest
# depend on V1_PARAMS, which match Lean's vectors/params/v1.json (checked below).
PIN = {
    "perm": [0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d, 0xa38b9423ad3d4ea1, 0x6f7b7e7691131e05,
             0x36b6f8db311dad70, 0x85b48edbd81021a7, 0x93c942c94d475a94, 0x7272d6c125f83173,
             0x91d4dba51c47970a, 0x99d715382e5edf4c, 0x496ac7557794bdec, 0x040816f41cb90eb9,
             0xde62e16d8bc6cb0d, 0x8be4e36b2c0e0ec2, 0x9a020cafb51bd341, 0xc24fe443ac09ad09],
    "step_tag": [5053108406132448126, 9194861601340991460],
    "acc_tag": [5608227817609446834, 8882037263987475139],
    "alpha": [2247064057505215749, 17793747620096481018],
    "samples": "a388ddf4ace15625ed6f508380ee614e2a8ccf5c9b3ea645b5a43c5b892192ff",
    "acc_digest": [4517205746244921480, 18330830910656546910, 12212659890605826228,
                   12682059493473013913],
    "calls": (177, 165),
    "costs": {"transcript": 26550, "digests": 49500, "total": 76050,
              "native multiplications": 600},
    "widths": {8: (8, 22, 1471, 126506), 12: (8, 22, 736, 86848), 16: (8, 22, 507, 76050),
               24: (8, 22, 300, 64200)},
}
# What SuperNeo publishes for its instance: the SHA-256 of its constants and diagonal, and the
# first two words of its permutation of (0, ..., 15). v1's equal them (DR-026), so each project
# checks the other's.
SUPERNEO = {
    "constants": "92cf8267fbf1cefd9abec22f0868024a6c3b4c6b9d33d3e3931961d2e4c6b8fc",
    "perm": [0x6c19d75e3d73bf90, 0x06b1a0b06ce9921d],
}

ALPHA = 7
assert gcd(ALPHA, Q - 1) == 1
WIDTH, CAPACITY = 16, 4
RATE = WIDTH - CAPACITY
R_F, R_P = shared_round_numbers(Q, WIDTH, ALPHA)
assert round_numbers(Q, WIDTH, ALPHA) == (8, 22) and (R_F, R_P) == (8, 22)
# C_res2 at R_F = 8: 2^141.77 at 22 partial rounds. 19 is the smallest count with C_res2 >= 2^128.
assert 7 ** resultant_exponent(8, 18) < 2**256 <= 7 ** resultant_exponent(8, 19)
assert (resultant_log2_hundredths(7, 8, 22), resultant_log2_hundredths(7, 8, 19)) == (14177, 12914)
RC = round_constants(Q, WIDTH, R_F, R_P)
# SuperNeo's diagonal (DR-025), d_i as elements of F_q.
DIAG = [d % Q for d in [1, 2, -2, 3, -3, 4, -4, -5, 6, -6, 7, -7, 8, -8, 9, -9]]
assert minpoly_ok(Q, DIAG) and trails_ok(Q, DIAG) and distinct_outside_01(Q, DIAG)
assert rank(internal_matrix(Q, DIAG), Q) == WIDTH
assert mds(P3_M4, Q) and rank(external_matrix(WIDTH), Q) == WIDTH


def words_digest(words):
    return hashlib.sha256(b"".join(w.to_bytes(8, "little") for w in words)).hexdigest()


CONSTANTS_DIGEST = words_digest([c for row in RC for c in row] + DIAG)
assert sum(len(r) for r in RC) == 150


def perm(state):
    return permute(state, Q, ALPHA, R_F, R_P, RC, DIAG)


PERM_KAT = perm(list(range(WIDTH)))
assert PERM_KAT == PIN["perm"]
assert (CONSTANTS_DIGEST, PERM_KAT[:2]) == (SUPERNEO["constants"], SUPERNEO["perm"])

VECTOR = Path(__file__).resolve().parents[2] / "vectors" / "poseidon2" / "v1.json"


def vector_text():
    """vectors/poseidon2/v1.json: field elements as decimal strings, as in vectors/."""
    dec = lambda xs: [str(x) for x in xs]
    return json.dumps({
        "schema": "pgl-vectors/poseidon2/v1/v1",
        "source": "paper/checks/poseidon2_params.py (DR-008, DR-022, DR-025, DR-026)",
        "q": str(Q), "width": WIDTH, "capacity": CAPACITY, "rate": RATE, "alpha": ALPHA,
        "rounds_full": R_F, "rounds_partial": R_P,
        "m4": P3_M4,
        "round_constants": [dec(row) for row in RC],
        "internal_diagonal": dec(DIAG),
        "sha256_constants_then_diagonal": CONSTANTS_DIGEST,
        "permutation": {"input": dec(range(WIDTH)), "output": dec(PERM_KAT)},
    }, indent=1) + "\n"


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    VECTOR.parent.mkdir(exist_ok=True)
    VECTOR.write_text(vector_text())
assert VECTOR.read_text() == vector_text(), f"{VECTOR} is stale; run with --write"


# 6. The duplex, the tags and one step ----------------------------------------------------------

class Duplex:
    """DR-008's duplex: absorb position a, squeeze position s, starting at a = 0, s = rate."""

    def __init__(self, tag, width=WIDTH, capacity=CAPACITY, permutation=perm):
        self.rate = width - capacity
        self.state = [0] * width
        self.state[self.rate], self.state[self.rate + 1] = tag
        self.a, self.s, self.permutation, self.calls = 0, self.rate, permutation, 0

    def permute(self):
        self.state = self.permutation(self.state)
        self.calls += 1

    def absorb(self, xs):
        for x in xs:
            if self.a == self.rate:
                self.permute()
                self.a = 0
            self.state[self.a] = (self.state[self.a] + x) % Q
            self.a += 1
        self.s = self.rate

    def squeeze(self, n):
        out = []
        for _ in range(n):
            if self.s == self.rate:
                self.permute()
                self.s, self.a = 0, 0
            out.append(self.state[self.s])
            self.s += 1
        return out


# v1's step (DR-030's step on the lane cube, DR-027's transcript, DR-015's front end) on a CCS of
# degree 7 with s = 4 matrices (DR-026) whose rows are the 2^(6 + 19) lanes of a key of 2^19 ring
# elements (DR-033, item 5), over N = 64 coefficients with κ = 17 (DR-030): one sum-check over E of 6 + 19 = 25
# rounds, each sending KH = max(2b, 7 + 1) = 8 elements of E at b = 2. Then each instance's
# READS = s + 2 = 6 values of E, the fresh input's then the accumulator's, λ⃗ ∈ E^LAM with
# LAM = ⌈log2 6⌉ = 3, the stacked claims Ŷ_1 and Ŷ_0, ν = 2 ring elements each, then DR-001's fold
# at degree 1 of the ν stacked rows with t = ⌈log2 ν⌉ = 1, which sends F. The accumulator
# (cm, r, λ⃗, μ_0, K, Ŷ, β, e, u) carries the point r ∈ E^25, λ⃗, μ_0 ∈ E and the s multipliers
# K ∈ E^(s × N), 2 field elements per element of E.
N, KAPPA, LO, HI, S, NU, B_NC, DEG = 64, 17, 6, 19, 4, 2, 2, 7
KH = max(2 * B_NC, DEG + 1)
ELL = LO + HI
READS = S + 2
LAM = (READS - 1).bit_length()
T_BETA = (NU - 1).bit_length()
ACC = (KAPPA + NU + T_BETA + 2) * N + NU * ELL + NU * (LAM + 1 + S * N)
FRESH = KAPPA * N
PROOF = 2 * ELL * KH + 2 * READS * NU + 2 * NU * N + T_BETA * N
assert 2 ** LO == N
assert (KH, READS, LAM, T_BETA, ACC, FRESH, PROOF, PROOF * 8) == (8, 6, 3, 1, 1978, 1088, 744, 5952)
# DR-007's words q, N, κ, m, n, d, k, ν, L, B, B_C, T of Params.v1: N = 64, κ = 17, m = 2^19,
# n = sν = 8, B_C = 2 for C = [-2, 2]^64 and T = N B_C = 128. Lean writes the same words to
# vectors/params/v1.json, with the proof's bytes and the accumulator's elements (`V1LaneSizes`).
V1_PARAMS = [Q, N, KAPPA, 2**HI, S * NU, 1, 1, NU, 64, 1, 2, 128]
PARAMS_VECTOR = Path(__file__).resolve().parents[2] / "vectors" / "params" / "v1.json"
LEAN_PARAMS = json.loads(PARAMS_VECTOR.read_text())
assert [int(w) for w in LEAN_PARAMS["words"]] == V1_PARAMS
assert {k: int(v) for k, v in LEAN_PARAMS["sizes"].items()} == {"proof_bytes": PROOF * 8, "acc_elems": ACC}
SAMPLE_C, SAMPLE_E, SAMPLE_F = 1, 2, 3
DRAW = 5
ELEMENTS = {SAMPLE_C: DRAW, SAMPLE_E: 2, SAMPLE_F: 1}
STEP_DOMAIN = b"ProtogaLattice/v1/step/poseidon2"
ACC_DOMAIN = b"ProtogaLattice/v1/acc/poseidon2"


def step_pattern():
    """The I/O pattern of one step on the lane cube, DR-027's (section 7) with every round of KH
    elements of E (Lean's `stackStepPattern` at `kl = kh`, as `laneHash` takes it):
    ("absorb", label, elements) and ("squeeze", label, sample kind, samples)."""
    ops = [("absorb", "pgl/pp", 4), ("absorb", "pgl/index", 1), ("absorb", "acc/digest", 4),
           ("absorb", "fresh/cm", FRESH), ("squeeze", "sum/alpha", SAMPLE_E, ELL),
           ("squeeze", "sum/beta", SAMPLE_E, LO), ("squeeze", "sum/gamma", SAMPLE_E, 1)]
    for _ in range(ELL):
        ops += [("absorb", "sum/round", 2 * KH), ("squeeze", "sum/r", SAMPLE_E, 1)]
    return ops + [("absorb", "sum/values", 2 * READS * NU), ("squeeze", "sum/lambda", SAMPLE_E, LAM),
                  ("absorb", "sum/claims", 2 * NU * N), ("squeeze", "fold/sigma", SAMPLE_C, 1),
                  ("squeeze", "fold/delta", SAMPLE_C, 1), ("absorb", "fold/F", T_BETA * N),
                  ("squeeze", "fold/alpha", SAMPLE_C, 1), ("squeeze", "fold/c", SAMPLE_C, 1)]


def acc_pattern():
    """The accumulator digest's pattern (Lean's `laneAccPattern`)."""
    return [("absorb", "acc/instance", ACC), ("squeeze", "acc/digest", SAMPLE_F, 4)]


def frame(kind, label, payload):
    return bytes([kind, len(label)]) + label + len(payload).to_bytes(8, "little") + payload


def tag(domain, pattern):
    """The first 16 bytes of SHAKE256 of the pattern in DR-007's framing, as two words mod q."""
    data = frame(1, b"pgl/domain", domain)
    data += frame(1, b"pgl/params", b"".join(w.to_bytes(8, "little") for w in V1_PARAMS))
    for op in pattern:
        if op[0] == "absorb":
            data += frame(1, op[1].encode(), op[2].to_bytes(8, "little"))
        else:
            data += frame(2, op[1].encode(), bytes([op[2]]) + op[3].to_bytes(4, "little"))
    h = hashlib.shake_256(data).digest(16)
    return [int.from_bytes(h[:8], "little") % Q, int.from_bytes(h[8:], "little") % Q]


def challenge_c(xs):
    """DR-023: a challenge of C = [-2, 2]^64 from five field elements. Coefficient h is digit h
    of x_0 + x_1 q + ... + x_4 q^4 in base 5, minus 2."""
    n = sum(x * Q**k for k, x in enumerate(xs))
    return [n // 5**h % 5 - 2 for h in range(N)]


def run(pattern, domain, width=WIDTH, permutation=perm):
    """Run a pattern on the absorbed elements 0, 1, 2, ...; return the duplex and the samples."""
    d = Duplex(tag(domain, pattern), width, CAPACITY, permutation)
    counter, samples = 0, []
    for op in pattern:
        if op[0] == "absorb":
            d.absorb(range(counter, counter + op[2]))
            counter += op[2]
        else:
            samples.append((op[1], d.squeeze(ELEMENTS[op[2]] * op[3])))
    return d, samples


STEP_TAG = tag(STEP_DOMAIN, step_pattern())
ACC_TAG = tag(ACC_DOMAIN, acc_pattern())
STEP, STEP_SAMPLES = run(step_pattern(), STEP_DOMAIN)
ACC_RUN, ACC_SAMPLES = run(acc_pattern(), ACC_DOMAIN)
DELTA = challenge_c(dict(STEP_SAMPLES)["fold/delta"])
STEP_OUT_DIGEST = words_digest([x for _, xs in STEP_SAMPLES for x in xs])
# Lean's `V1LaneSpongeCalls`: 65 operations, at most 177 permutations for the step's transcript
# and 165 for the accumulator digest.
assert len(step_pattern()) == 65 and (STEP.calls, ACC_RUN.calls) == PIN["calls"] == (177, 165)
assert all(-2 <= c <= 2 for c in DELTA) and len(DELTA) == 64
assert STEP_TAG == PIN["step_tag"] and ACC_TAG == PIN["acc_tag"]
# The tags Lean emits for v1's step and accumulator (`vectors/lane_fs/tags.json`).
LEAN_TAGS = {c["label"]: [int(x) for x in c["tag"]] for c in json.loads(
    (PARAMS_VECTOR.parents[1] / "lane_fs" / "tags.json").read_text())["cases"]}
assert (LEAN_TAGS["v1_lane_step"], LEAN_TAGS["v1_lane_acc"]) == (STEP_TAG, ACC_TAG)
assert STEP_SAMPLES[0][0] == "sum/alpha" and STEP_SAMPLES[0][1][:2] == PIN["alpha"]
assert STEP_OUT_DIGEST == PIN["samples"]
assert ACC_SAMPLES[0][1] == PIN["acc_digest"]

# DR-023's decoder reads five uniform elements, a uniform n below q^5, and the challenge is
# n mod 5^64 in base 5. With q^5 = a 5^64 + r, r of the 5^64 challenges have a + 1 preimages and
# the others a. The distance from the uniform law on C is r (5^64 - r) / (5^64 q^5), below
# 2^-173, and no challenge is more than (a + 1) 5^64 / q^5 < 1 + 2^-171 times as likely.
C_SIZE = 5**N
FIBER, R = divmod(Q**DRAW, C_SIZE)
assert 0 < R < C_SIZE
assert Fraction(R * (C_SIZE - R), C_SIZE * Q**DRAW) < Fraction(1, 2**173)
assert Fraction((FIBER + 1) * C_SIZE, Q**DRAW) < 1 + Fraction(1, 2**171)


# 7. Cost ---------------------------------------------------------------------------------------

def sboxes(t, R_F, R_P):
    return t * R_F + R_P


def mults_per_sbox(alpha):
    """Squarings and multiplications for x^alpha, natively."""
    return alpha.bit_length() - 1 + bin(alpha).count("1") - 1


def count(pattern, domain, width):
    return run(pattern, domain, width, permutation=lambda s: s)[0].calls


# F' has one row 0·0·0 + x^7 = y per S-box (DR-019, DR-026).
SBOXES = PER_PERM = sboxes(WIDTH, R_F, R_P)
PER_STEP = STEP.calls + 2 * ACC_RUN.calls
COSTS = {
    "transcript": STEP.calls * PER_PERM,
    "digests": 2 * ACC_RUN.calls * PER_PERM,
    "total": PER_STEP * PER_PERM,
    "native multiplications": SBOXES * mults_per_sbox(ALPHA),
}
assert (SBOXES, mults_per_sbox(ALPHA)) == (150, 4)
assert COSTS == PIN["costs"]
WIDTHS = {}
for t in (8, 12, 16, 24):
    rf, rp = shared_round_numbers(Q, t, ALPHA)
    calls = count(step_pattern(), STEP_DOMAIN, t) + 2 * count(acc_pattern(), ACC_DOMAIN, t)
    WIDTHS[t] = (rf, rp, calls, calls * sboxes(t, rf, rp))
assert WIDTHS == PIN["widths"]


if __name__ == "__main__":
    hexs = lambda xs: ", ".join(f"0x{x:016x}" for x in xs)
    print(f"q = 2^64 - 59, alpha = {ALPHA}, t = {WIDTH}, rate = {RATE}, R_F = {R_F}, R_P = {R_P}")
    print(f"C_res2 = 2^{resultant_log2_hundredths(ALPHA, R_F, R_P) / 100} at R_P = {R_P}, "
          f"2^{resultant_log2_hundredths(ALPHA, R_F, 19) / 100} at 19")
    print(f"internal diagonal: {hexs(DIAG)}")
    print(f"{sum(map(len, RC))} round constants and the diagonal: sha256 {CONSTANTS_DIGEST}")
    print(f"perm(0..15): {hexs(PERM_KAT)}")
    print(f"{VECTOR.relative_to(VECTOR.parents[2])} matches")
    print(f"words, as Lean's vectors/params/v1.json has them: {V1_PARAMS}")
    print(f"  step tag: {hexs(STEP_TAG)}; accumulator tag: {hexs(ACC_TAG)}")
    print(f"  step on 0, 1, 2, ...: {STEP.calls} permutations, alpha_0 = {hexs(STEP_SAMPLES[0][1][:2])}")
    print(f"  delta = {DELTA}")
    print(f"  sha256 of every sample: {STEP_OUT_DIGEST}")
    print(f"  accumulator digest of 0..{ACC - 1}: {hexs(ACC_SAMPLES[0][1])} ({ACC_RUN.calls} permutations)")
    print(f"S-boxes per permutation {SBOXES}, rows of F' {PER_PERM}; per step {COSTS}")
    print(f"by width (R_F, R_P, permutations, rows per step): {WIDTHS}")
