"""Reproduces numbers behind the errata and the two improvements: the message counts of the quotient part sent in
a basis, the extraction bounds and their bit sizes, the relaxed-opening instance, the D.4 tree
size, the probability and degree arithmetic, the repair-cost arithmetic, and the Goldilocks remark.
Plain Python. Most of these numbers are also kernel-checked in the Lean development; the
Goldilocks remark, the probability and degree arithmetic, the decimal bit sizes, the Theorem 3
identity, the two percentages and the range checks over k and d are not."""
from math import comb, log2

counts_corrected = lambda k, d: ((k + 1) * (k + 2) // 2 - 1) * comb(k + d - 2, k)
counts_table4 = lambda k, d: k * (k + 1) // 2 * comb(k + d - 2, k)
counts_basis = lambda k, d: comb(k + d, d) - 1
counts_homog_fold = lambda k, d: comb(k + d, d) - 1 - k

boot_quotients = lambda kp, d: (kp * (kp + 1) // 2 - 1) * comb(kp + d - 3, kp - 1)
boot_table4 = lambda kp, d: kp * (kp - 1) // 2 * comb(kp + d - 3, kp - 1)
boot_basis = lambda kp, d: comb(kp - 1 + d, d) - 1

TABLE = {(k, d): (counts_corrected(k, d), counts_table4(k, d), counts_basis(k, d), counts_homog_fold(k, d))
         for k, d in [(1, 2), (2, 2), (3, 2), (2, 5), (3, 5)]}
assert TABLE == {(1, 2): (2, 1, 2, 1), (2, 2): (5, 3, 5, 3), (3, 2): (9, 6, 9, 6),
                 (2, 5): (50, 30, 20, 18), (3, 5): (180, 120, 55, 52)}
assert all(counts_corrected(k, 2) == counts_basis(k, 2) > counts_table4(k, 2) for k in range(1, 60))
assert all(boot_quotients(kp, 2) == boot_basis(kp, 2) for kp in range(1, 60))
assert all(boot_table4(2, d) == d - 1 and boot_basis(2, d) == d for d in range(2, 60))
assert all(counts_basis(k, d) < counts_corrected(k, d) for k in range(1, 41) for d in range(3, 41))
assert all(counts_homog_fold(k, 2) == counts_table4(k, 2) for k in range(1, 60))
assert all(counts_homog_fold(1, d) == counts_table4(1, d) for d in range(2, 41))
assert all(counts_homog_fold(k, d) < counts_table4(k, d) for k in range(2, 41) for d in range(3, 41))

M_LOG = 23
FOLD_DEGREE = M_LOG + 1  # v1's fold: range rows log m + 1, claim rows log n + 1 (DR-010)
BOOT_DEGREE = 25  # the deferred boot's fold, with DR-004's selector (Lean's v1Boot.foldDegree)
RING_BYTES = 42 * 64 // 8  # v1's ring, F_q[X]/(Phi_43) (DR-012)
BOOT = (boot_quotients(2, BOOT_DEGREE), boot_basis(2, BOOT_DEGREE))
assert BOOT == (48, 25)
BOOT_BYTES = ((BOOT[0] + 2) * RING_BYTES, (BOOT[1] + 2) * RING_BYTES)
assert BOOT_BYTES == (16800, 9072)

T = 480
new_bound = lambda k, g: 2 * (k + 1) * (2 * T) ** k * g
proof_bound = lambda k, g: 2 * (2 * T) ** (2 * k) * (k * k + k + 1) * g
RATIOS = [proof_bound(k, 1) // new_bound(k, 1) for k in (1, 2, 3)]
assert RATIOS == [1440, 2150400, 2875392000]
assert all(proof_bound(k, 1) == RATIOS[k - 1] * new_bound(k, 1) for k in (1, 2, 3))
GAIN_BITS = [round(log2(r), 2) for r in RATIOS]
assert GAIN_BITS == [10.49, 21.04, 31.42]

boot_bound = lambda kp, g: 2 * kp * (2 * T) ** (kp - 1) * g
assert boot_bound(2, 7) == new_bound(1, 7)
assert all(boot_bound(2, 7) < new_bound(k, 7) for k in (2, 3, 4))
theorem3_bound = lambda kp, g, g1: 2 * (kp - 1) * (2 * T) ** (2 * kp) * g * (2 * g1)
assert all(theorem3_bound(2, g, g1) == (2 * T) ** 3 * g1 * boot_bound(2, g) for g in (1, 9) for g1 in (1, 9))

DELTA_BOUND_BITS = round(log2(2 * (2 ** 25 - 1)) - 128)
assert DELTA_BOUND_BITS == -102
TABLE3_DEGREE = -(-244 // 10) + 1
assert TABLE3_DEGREE == 26
EXTRA_RING = counts_table4(1, TABLE3_DEGREE) - counts_table4(1, 2)
assert EXTRA_RING == 24
CYCLE_BYTES = (936704, 1072096)
REPAIR_BYTES = (113216, 38976)
assert REPAIR_BYTES[1] == 2 * 2 * 29 * RING_BYTES  # k' digits of s = 2 sub-digit commitments, kappa = 29
assert sum(REPAIR_BYTES) == 152192 and round(100 * (CYCLE_BYTES[1] - CYCLE_BYTES[0]) / CYCLE_BYTES[0], 1) == 14.5
BOOT_SAVING_PCT = round(100 * (BOOT_BYTES[0] - BOOT_BYTES[1]) / CYCLE_BYTES[1], 1)
assert BOOT_SAVING_PCT == 0.7
# v1's AFK22 tree of one step (DR-010): the fold's 8 rows, t + 1 = 4 and d + 1 = 25; Pi_NC's 29
# rounds of degree 4 after alpha in E^29; Pi_CCS's 23 rounds of degree 3 after tau in E^23.
FOLD_TREE = 8 * (3 + 1) * (FOLD_DEGREE + 1)
NC_TREE = 2 ** (6 + M_LOG) * 1 * 5 ** (6 + M_LOG)
CCS_TREE = 2 ** 23 * 4 ** 23
assert FOLD_TREE == 800 and NC_TREE == 10 ** 29 and CCS_TREE == 2 ** 69
assert 2 ** 174 < FOLD_TREE * NC_TREE * CCS_TREE < 2 ** 175

Q = 11
centred = lambda a: min(a % Q, Q - a % Q)
C = (0, 2)
w0 = w1 = 6
outputs = {y: (w0 + (y - 1) * w1) % Q for y in C}
assert outputs == {0: 0, 2: 1} and max(centred(v) for v in outputs.values()) == 1
assert centred(6) == 5 and centred((2 - 0) * 6) == 1

GOLDILOCKS = 2 ** 64 - 2 ** 32 + 1


def is_prime(n):
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def poly_gcd_degree(a, b, p):
    def trim(f):
        while f and f[-1] % p == 0:
            f.pop()
        return f
    a, b = trim([c % p for c in a]), trim([c % p for c in b])
    while b:
        inv = pow(b[-1], p - 2, p)
        while len(a) >= len(b):
            factor = a[-1] * inv % p
            shift = len(a) - len(b)
            for i, c in enumerate(b):
                a[shift + i] = (a[shift + i] - factor * c) % p
            a = trim(a)
        a, b = b, a
    return len(a) - 1


assert is_prime(GOLDILOCKS) and GOLDILOCKS % 16 == 1 and GOLDILOCKS % 64 == 1
X32_PLUS_1 = [1] + [0] * 31 + [1]
DIFF = [0] * 19
DIFF[0], DIFF[9], DIFF[18] = 1, -2, 4
assert poly_gcd_degree(DIFF, X32_PLUS_1, GOLDILOCKS) > 0

if __name__ == "__main__":
    print("quotient-part counts (corrected index set, Table 4, basis, homogenized fold):")
    for (k, d), row in TABLE.items():
        print(f"  k = {k}, d = {d}: {row}")
    print(f"PGL-Boot with k' = 2 at fold degree {BOOT_DEGREE}: {BOOT[0]} quotient coefficients, {BOOT[1]} in the basis;"
          f" message with the k' values e_j: {BOOT_BYTES[0]} B against {BOOT_BYTES[1]} B")
    print(f"D.4's probability bound about 2^{DELTA_BOUND_BITS}; degree at Table 3 {TABLE3_DEGREE}, {EXTRA_RING} more ring elements per fold at k = 1")
    print(f"DR-004 repair: {REPAIR_BYTES[0]} proof + {REPAIR_BYTES[1]} commitment bytes per boot; cycle proof {CYCLE_BYTES[0]} -> {CYCLE_BYTES[1]} bytes; compact boot saves {BOOT_SAVING_PCT}% of a cycle")
    print(f"DR-004 repair adds {sum(REPAIR_BYTES)} bytes per boot; proof per cycle grows by {round(100 * (CYCLE_BYTES[1] - CYCLE_BYTES[0]) / CYCLE_BYTES[0], 1)}%")
    print(f"D.4's 2*rho*B_ext over the direct bound 2(k+1)(2T)^k gamma', T = {T}: {RATIOS} ({GAIN_BITS} bits)")
    print(f"AFK22 tree of one v1 step: fold {FOLD_TREE} * Pi_NC {NC_TREE} * Pi_CCS {CCS_TREE} leaves, about 2^{log2(FOLD_TREE * NC_TREE * CCS_TREE):.1f}")
    print(f"ZMod {Q} instance: outputs {outputs}, opening {w1} of centred norm {centred(w1)}")
    print(f"Goldilocks mod 64 = {GOLDILOCKS % 64}, so X^32 + 1 splits completely there and the challenge"
          f" difference 1 - 2X^9 + 4X^18 shares a factor with it")
