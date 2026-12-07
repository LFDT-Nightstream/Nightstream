# -*- coding: utf-8 -*-
"""DR-006: TTRP against Pi_NC at v1, and two ways to lower the fold degree that keep Pi_NC.

TTRP formulas are from docs/Succinct-Shortness-Check-...-2026-2146.md (Theorem 3, Theorem 4,
Lemma 6, Table 4). Pi_NC and fold sizes follow formal/ProtogaLattice/Spec/Parameters/Profile.lean
(ncProofBits, foldMsgs). v1 is DR-012's: the Goldilocks prime, R_q = F_q[X]/(Phi_43),
m = 2^23, DR-010's fold of 8 rows (t = 3), and the 120-bit target. Plain Python; nothing here is
checked in Lean."""
import random
from math import comb, log2, sqrt, ceil

Q = 2**64 - 2**32 + 1
N, LOG_SLOTS = 42, 6                     # Pi_NC pads the 42 coefficients to 64 slots (DR-012)
LOGM, ELL_N = 23, 23                     # m = 2^23 ring elements; Pi_CCS's 2^23 rows (DR-010)
M_COEFFS = N * 2 ** LOGM                 # TTRP projects cf(vec(W)): m*phi integer coefficients
NU_E = 2                                 # [E : F_q] for Pi_NC (DR-003)
T_BATCH = 3                              # t = ceil(log2(8)): DR-010's 8 fold rows
RING_BYTES = N * 64 // 8                 # 336
ZQ_BYTES, E_BYTES = 8, 16                # E = F_{q^2}, Pi_NC's extension (DR-003)
TARGET = 120                             # DR-012
SLOT_DEGREE = next(e for e in range(1, 43) if pow(Q, e, 43) == 1)
SLOT_BYTES = SLOT_DEGREE * 8             # TTRP's sum-check runs over R_q's CRT slots F_{q^e}
B_HONEST_L2 = sqrt(M_COEFFS)             # ternary fresh witness (v1's B = 1), worst case
CLAIM_DEGREE = ELL_N + 1                 # DR-010's claim rows: eq(u, .) over ell_n coordinates
FOLD_DEGREE = max(LOGM + 1, CLAIM_DEGREE)  # DR-010 item 4: the range rows' and the claim rows'


def p_inf(mu, c, k):
    return (0.5 + (mu - 1) / 2 ** (c + 1)) ** k


def p_var(mu, c, k, delta):
    """Lemma 5 and Theorem 3 (TTRP, lines 385-410) with theta = delta * eta2."""
    ratio4 = 3 * (1 + 2 / c) ** (mu - 1)          # eta4 / eta2^2
    good = (1 - delta) ** 2 / (ratio4 - 2 * delta + delta ** 2)
    return (1 - good) ** k


def k_needed(mu, c, slack, bits):
    """Smallest k with both failure bounds below 2^-bits, slack = sqrt(2k/delta) (Theorem 4)."""
    base_inf = 0.5 + (mu - 1) / 2 ** (c + 1)
    if base_inf >= 1:
        return None
    ratio4 = 3 * (1 + 2 / c) ** (mu - 1)
    for k in range(1, 5000):
        delta = 2 * k / slack ** 2
        if delta >= 1:
            return None
        base_var = 1 - (1 - delta) ** 2 / (ratio4 - 2 * delta + delta ** 2)
        if k * log2(base_inf) <= -bits and k * log2(base_var) <= -bits:
            return k
    return None


print("== TTRP Table 4 rows at the paper's k: both failure bounds of Theorem 3")
for m_log, slack_log, k_paper, mu, c in [(20, 7, 296, 4, 11), (20, 10, 292, 4, 10), (21, 7, 296, 3, 7),
                                         (21, 10, 278, 3, 7), (24, 7, 296, 4, 11), (24, 10, 292, 4, 10)]:
    k = k_paper
    delta = 2 * k / 2 ** (2 * slack_log)
    print(f"m=2^{m_log} slack=2^{slack_log} mu={mu} c={c} k={k}: "
          f"log2 p_var={log2(p_var(mu, c, k, delta)):.1f} log2 p_inf={log2(p_inf(mu, c, k)):.1f}")

print("\n== Pi_NC at v1 (Lean Params.ncProofBits, foldMsgs)")
nc_bytes = (2 * 2 * (LOG_SLOTS + LOGM) * NU_E * 64 + 1 * NU_E * N * 64) // 8
print(f"Pi_NC proof per fresh input: {nc_bytes} B")


def fold_msgs(k, d):
    return T_BATCH + comb(k + d, d) - 1 - k


for d in (FOLD_DEGREE, 2, 3, 5):
    print(f"fold degree {d}: k=1 {fold_msgs(1, d)} ring elements ({fold_msgs(1, d) * RING_BYTES} B), "
          f"k=2 {fold_msgs(2, d)} ({fold_msgs(2, d) * RING_BYTES} B)")

print(f"\n== TTRP at v1: q = 2^64 - 2^32 + 1, M = {N} * 2^{LOGM} = 2^{log2(M_COEFFS):.2f} coefficients, "
      f"honest l2 bound 2^{log2(B_HONEST_L2):.2f}, p <= 2^-{TARGET}")
print("overflow condition used: B_hat = sqrt(k (c/2)^(mu-1)) * B_honest < q / (2^(mu+1) c^(mu-1) M)")
kprime = 2
print(f"q mod 43 = {Q % 43}, order {SLOT_DEGREE}: R_q is one slot, F_(q^{SLOT_DEGREE}), {SLOT_BYTES} B")
for slack_log in (7, 10):
    best = []
    for mu in range(2, 8):
        for c in range(2, 41):
            k = k_needed(mu, c, 2 ** slack_log, TARGET)
            if k is None:
                continue
            b_hat = sqrt(k * (c / 2) ** (mu - 1)) * B_HONEST_L2
            limit = Q / (2 ** (mu + 1) * c ** (mu - 1) * M_COEFFS)
            d = M_COEFFS ** (1 / mu)
            repr_ = k * d * ((mu - 2) * c * c + 2 * c)
            best.append((repr_, mu, c, k, log2(b_hat), log2(limit), b_hat < limit))
    feasible = sorted(x for x in best if x[6])
    print(f"slack 2^{slack_log}: {len(feasible)} feasible (mu, c) pairs of {len(best)}")
    for repr_, mu, c, k, lb, ll, ok in feasible[:3]:
        size = k * ZQ_BYTES + (kprime + 1) * RING_BYTES + 2 * LOGM * SLOT_BYTES
        print(f"  mu={mu} c={c} k={k}: repr 2^{log2(repr_):.1f} entries, proof {size} B, "
              f"log2 B_hat={lb:.1f} < log2 limit={ll:.1f}, prover ~2^{log2(k * c * M_COEFFS):.1f} Z_q ops, "
              f"extracted l2 bound 2^{slack_log + log2(B_HONEST_L2):.2f}")
    small = min(feasible, key=lambda x: x[3])
    size = small[3] * ZQ_BYTES + (kprime + 1) * RING_BYTES + 2 * LOGM * SLOT_BYTES
    print(f"  smallest proof: mu={small[1]} c={small[2]} k={small[3]}: proof {size} B, "
          f"repr 2^{log2(small[0]):.1f} entries (the verifier samples each of them per fold)")
    for mu in (4, 5, 6):
        rows = [x for x in best if x[1] == mu]
        if rows:
            r = min(rows)
            print(f"  smallest repr at mu={mu}: c={r[2]} k={r[3]} feasible={r[6]} "
                  f"(log2 B_hat={r[4]:.1f}, limit={r[5]:.1f})")

print(f"\n== Feasible internal ranks c at v1 by tensor order mu (p <= 2^-{TARGET}, c from 2 to 40)")
for slack_log in (7, 10):
    for mu in range(2, 8):
        ok = []
        for c in range(2, 41):
            k = k_needed(mu, c, 2 ** slack_log, TARGET)
            if k is None:
                continue
            b_hat = sqrt(k * (c / 2) ** (mu - 1)) * B_HONEST_L2
            if b_hat < Q / (2 ** (mu + 1) * c ** (mu - 1) * M_COEFFS):
                ok.append((c, k))
        desc = f"c in {ok[0][0]}..{ok[-1][0]}, k from {min(x[1] for x in ok)} to {max(x[1] for x in ok)}" if ok else "none"
        print(f"slack 2^{slack_log} mu={mu}: {desc}")

mu, c, k = 4, 10, 292
b_hat = sqrt(k * (c / 2) ** (mu - 1)) * B_HONEST_L2
limit = Q / (2 ** (mu + 1) * c ** (mu - 1) * M_COEFFS)
theta = (2 * k / 2 ** 20) * c ** (mu - 1) / 2 ** mu
literal = Q / (2 ** (mu + 1) * sqrt(theta) * c ** (mu - 1) * M_COEFFS)
print(f"\nTable 4's m=2^24 row (mu=4, c=10, k=292, slack 2^10) at v1: log2 B_hat={log2(b_hat):.2f}, "
      f"limit at the extraction threshold={log2(limit):.2f}; literal reading (honest B < bound): "
      f"log2 bound={log2(literal):.2f} against log2 B={log2(B_HONEST_L2):.2f}")
print(f"Table 4 Repr formula k d ((mu-2) c^2 + 2c) with d = 2^6: 2^{log2(292 * 64 * (2 * 100 + 20)):.2f} (table: 2^22.83)")

floor_k = None
for c in range(2, 2049):
    k = k_needed(2, c, 2 ** 10, TARGET)
    if k and sqrt(k * (c / 2)) * B_HONEST_L2 < Q / (8 * c * M_COEFFS):
        floor_k = k if floor_k is None else min(floor_k, k)
print(f"\nsmallest k at p <= 2^-{TARGET} with mu = 2 and c up to 2048 (slack 2^10): {floor_k}; "
      f"limit as c grows: {TARGET} / log2(3/2) = {TARGET / log2(1.5):.1f}")

fold_now = fold_msgs(1, FOLD_DEGREE) * RING_BYTES
saving_claims = fold_now - fold_msgs(1, CLAIM_DEGREE) * RING_BYTES
saving = fold_now - fold_msgs(1, 2) * RING_BYTES
print(f"per fold now: fold message {fold_now} B + Pi_NC {nc_bytes} B = {fold_now + nc_bytes} B; "
      f"degree {FOLD_DEGREE} instead of the claim rows' {CLAIM_DEGREE} costs {saving_claims} B; "
      f"instead of 2 {saving} B ({100 * saving / (fold_now + nc_bytes):.1f}%)")

paper_size = 292 * ZQ_BYTES + (kprime + 1) * RING_BYTES + 2 * LOGM * SLOT_BYTES
print(f"TTRP proof at the paper's k=292 (p ~ 2^-90): {paper_size} B")

def blocked(bits, b):
    """Blocks of at most b bits over `bits` coordinates: their count and the E entries of their
    tensors (one coordinate pair per entry when b = 1, as today)."""
    sizes = [b] * (bits // b) + ([bits % b] if bits % b else [])
    return len(sizes), (NU_E * sum(2 ** z for z in sizes) if b > 1 else NU_E * bits)


print("\n== Option B: give the fold the tensors of blocks of r_hi (range rows' degree = blocks + 1)")
print("block bits, blocks; range rows only: fold degree (capped below by the claim rows' 24), x_RP,")
print("k=1 fold msgs; range and claim rows (u's 23 coordinates blocked too): fold degree, x, msgs")
for b in (1, 2, 3, 4, 6, 8, 12):
    blocks, x_rp = blocked(LOGM, b)
    d_range = max(CLAIM_DEGREE, blocks + 1)
    cblocks, x_u = blocked(ELL_N, b)
    d_both = max(blocks + 1, cblocks + 1)
    x_both = x_rp + NU_E + x_u + 2 * 3     # x_RP's tensors and y-hat, u's tensors, the 6 claims
    print(f"  b={b:2d} blocks={blocks:2d}  range only: d={d_range:2d} x_RP={x_rp + NU_E:5d} "
          f"msgs={fold_msgs(1, d_range)} ({fold_msgs(1, d_range) * RING_BYTES} B)  both: d={d_both:2d} "
          f"x={x_both:5d} msgs={fold_msgs(1, d_both)} ({fold_msgs(1, d_both) * RING_BYTES} B), "
          f"k=2 msgs={fold_msgs(2, d_both)}")

print("\n== Option C: shared-point sum-check before the fold (Cyclo Fig. 3 step 4, SuperNeo)")
extra = 2 * (LOG_SLOTS + LOGM) * E_BYTES + 2 * NU_E * RING_BYTES
print(f" range claims only: fold degree stays {CLAIM_DEGREE}, msgs {fold_msgs(1, CLAIM_DEGREE)} "
      f"({fold_msgs(1, CLAIM_DEGREE) * RING_BYTES} B) plus about {extra} B of sum-check and claims")
extra_both = extra + 2 * ELL_N * E_BYTES + 2 * 3 * NU_E * RING_BYTES
print(f" range and claim rows: fold degree 2, msgs {fold_msgs(1, 2)} ({fold_msgs(1, 2) * RING_BYTES} B) "
      f"plus about {extra_both} B, against {fold_now} B now; k=2 msgs {fold_msgs(2, 2)}")

print("\n== Option B identity: eq(r, j) is the product of one block-tensor entry per block")
P = 2**61 - 1
random.seed(2146)
ell, blocks = 8, (3, 3, 2)
r = [random.randrange(P) for _ in range(ell)]


def eq_point(point, bits):
    out = 1
    for x, bit in zip(point, bits):
        out = out * (x if bit else 1 - x) % P
    return out


tensors, start = [], 0
for size in blocks:
    part = r[start:start + size]
    tensors.append([eq_point(part, [(u >> i) & 1 for i in range(size)]) for u in range(2 ** size)])
    start += size
ok = True
for j in range(2 ** ell):
    bits = [(j >> i) & 1 for i in range(ell)]
    prod, start = 1, 0
    for size, tensor in zip(blocks, tensors):
        u = sum(bits[start + i] << i for i in range(size))
        prod = prod * tensor[u] % P
        start += size
    ok &= prod == eq_point(r, bits)
print(f"blocks {blocks} over F_(2^61-1), all {2 ** ell} indices: {'holds' if ok else 'FAILS'}")
assert ok
