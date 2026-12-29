# DR-022: The field 2^64 − 59 and the ring X^64 + 1

**Accepted 2026-11-13.** Replace DR-012's Goldilocks field and `Φ_43` ring
with one profile over `q = 2^64 − 59` and `R_q = F_q[X]/(X^64 + 1)`.
The decision also covered rank 18, Akita for final compression and
SHAKE for challenges outside `F′`. [DR-030](DR-030-hybrid-encoding.md)
sets the current rank to 17.

## Why change the field

The unmerged WHIR design (DR-021) cut a 66-step proof from 385,342,373
to 2,833,805 bytes but spent 78.4 s building setup trees per key.
Akita (Dao et al., ePrint 2026/1983, §3.1 equation 20 and Appendix N.1)
uses a power-of-two cyclotomic ring and needs a small splitting number.
Goldilocks splits `X^64 + 1` completely. Akita's p64 prime has `q ≡ 5 mod 8`
and gives two factors. The ring also matches ProtogaLattice §2.3.

A ring element occupies 512 bytes. The sum-check extension is
`E = F_q[u]/(u² − 2)` because 2 is a nonsquare. The old 128-point
transform and WHIR's large power-of-two domains required more factors
of two in `q − 1`. The change also invalidated the old range, ring and
hash gadgets and their vectors.

## Units in `X^64 + 1`

The factors are `X^32 ± r` with `r² = −1` and `ord_128(q) = 32`.
The two-factor bound comes from Lyubashevsky and Seiler, ePrint
2017/523, Corollary 1.2. See [`negaIsUnit_of_infNorm_le`](../../formal/ProtogaLattice/Foundations/Ring/Nega/Units.lean)
for the modulus, order and `2B² < q` conditions. At this prime and degree,
[`nega64_isUnit`](../../formal/ProtogaLattice/Spec/Parameters/Ring.lean)
requires a nonzero element of infinity norm at most 4. Differences of
distinct challenges meet those hypotheses.

## The challenge box

`[−2, 2]^64` was the smallest symmetric box that met DR-012's selection
target. The historical term `18/3^64` for a ternary box exceeded the
budget. Symmetry retained the expansion convention `T = N·B_C = 128`
(ProtogaLattice §6.1). [DR-023](DR-023-challenge-decoder.md) gives the decoder.

## Rank and assumptions

The original rank 18 applied DR-012's full-width norm convention with the
15-child refresh. The default and classical estimates cleared the target.
The quantum estimate for refresh did not. DR-024 changed the count and
the target convention. DR-027 removed refresh, DR-031 chose rank 16 on
a narrower key, and DR-030 raised the rank with the new layout.

The [original assessment](README.md#decision-history) records the estimates and the literature
considered on 2026-11-13, including Chen (ePrint 2021/418 and 2020/440),
Luo (arXiv 2604.15858, 2604.22900, 2605.17404 and 2605.17412), and
Ducas, Engelberts and de Perthuis (arXiv 2510.10540). These were inputs
to parameter selection. [TRUST.md](../../TRUST.md) describes the assumptions.

## Hashes

DR-008's Poseidon2 duplex supplies every challenge `F′` recomputes.
The original cubic S-box took one row under DR-019. DR-025 amended the
round rule and DR-026 replaced the instance. Native checks and DR-011
setup may use SHAKE. [DR-028](DR-028-akita-compression.md) specifies
the compression transcript and the assumption about Akita openings.
