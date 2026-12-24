# DR-049. L_∞-native SIS estimator policy for Akita schedules

## Context

Akita commitment schedules (`LayerZero-Labs/akita@d50f700`) declare two kinds of Module-SIS
security instances per matrix:

1. Direct Euclidean (L_2) instances, carrying a squared collision bound.
2. Box-constrained (L_∞) instances, carrying a coefficient infinity-norm bound, selected under
   Akita's 169-bit ADPS16 quantum policy (targeting ML-DSA-65 SelfTargetMSIS at BKZ block size
   638, 169.07 ADPS16 quantum bits).

For an L_∞ instance with scalar rows n, scalar columns m, modulus q, and box bound B_∞, two
Euclidean relaxations behave differently relative to the actual L_∞ problem:

- **Active-sublattice L_2 relaxation (non-bounding diagnostic):** optimizes the Euclidean SIS
  estimator at B_2(d) = B_∞ · sqrt(d) over active sublattice dimension d ≤ m. This constrains
  the solution's support to d coordinates and ignores the remaining m − d columns, pricing a
  different constrained problem rather than an upper or lower bound on L_∞-SIS (across the 239
  L_∞ instances in the v1 snapshot, 25 have native β above sublattice β, while on others
  sublattice β reads up to 2.31× higher).
- **Full-width L_2 relaxation:** runs the Euclidean SIS estimator at B_2 = B_∞ · sqrt(m). Because
  every L_∞ solution of norm B_∞ is also an L_2 solution of norm at most B_∞ · sqrt(m), this
  is a **valid but loose lower bound**: it grants the attacker the Euclidean budget of all m
  coordinates while BKZ spends it on a Z-shape slope of d ≪ m coordinates, producing a vector
  whose L_∞ norm exceeds B_∞ by roughly sqrt(m / d) and is not a valid L_∞-SIS solution. It
  under-reports block size by roughly 1.14×–1.70×.

When `key28` schedules were added alongside v1's `key30` and direct-fresh schedules (DR-048),
this trade-off became explicit: every `key28` row clears Akita's 169-bit ADPS16 quantum target
with margin under the L_∞-native estimator, whereas on the looser full-width L_2 lower bound
`key28` recursive reads 106.00 / 142.53 bits (ADPS16 quantum / MATZOV) — matching v1's existing
direct-fresh schedules (106.27 / 142.81 bits), and sitting ~1.86 / 1.94 bits below v1's
registered `key30` full-width floors (107 / 144 bits).

## Decision

1. **Gate Akita L_∞ instances on the L_∞-native estimator in `paper/checks/msis_cost.py`.**
   In `paper/checks/msis_cost.py` and `paper/checks/akita_msis.py`, the L_∞ estimator prices
   each box-constrained instance directly in its own norm (one BKZ-β run over the full q-ary
   lattice whose terminating sieve must output a vector inside [−B_∞, B_∞]^m, with no Euclidean
   relaxation). Every schedule checked by `paper/checks/akita_msis.py` must clear β ≥ 639
   (169.34 ADPS16 quantum bits, above ML-DSA-65's 638-block target).

2. **Gate direct L_2 instances on the Euclidean SIS estimator in `paper/checks/msis_cost.py`.**
   Every direct L_2 instance in `key30`, `key30` direct-fresh, `key28`, and `key19` must clear
   the 173.0-bit ADPS16 quantum floor; every schedule achieves at least 173.57 bits.

3. **Explicitly accept `key28` sitting below v1's full-width L_2 floors while preserving all
   four original v1 `key30` regression floors.**
   - `paper/checks/akita_msis.py` retains all four original v1 `key30` snapshot assertions
     unchanged (L_2 q ≥ 173.0, active-sublattice L_2 q ≥ 177.0, full-width L_2 q ≥ 107.0,
     full-width L_2 MATZOV ≥ 144.0) in addition to the L_∞-native floor (β ≥ 639), across all
     254 unique instances recorded in `paper/checks/akita_msis_estimates.json` (75 in `key30`,
     138 in `key30` direct-fresh, and 41 in `key20` direct-fresh).
   - `paper/checks/akita_msis.py --proto-v2` gates the six `key28` and `key19` schedules on the
     L_2 floor (q ≥ 173.0), the L_∞-native floor (β ≥ 639), exact parity with the committed
     snapshot `paper/checks/akita_msis_v2_estimates.json`, and explicit per-family regression
     floors (including `key28` recursive diagnostic full-width floors `q ≥ 106.0` and
     `MATZOV ≥ 142.5`), explicitly accepting that `key28` sits at 106.00 / 142.53 bits on the
     looser full-width L_2 lower bound (consistent with v1 direct-fresh at 106.27 / 142.81 bits).

## Measured Schedule Summary

Reproduced by `python3 -B paper/checks/akita_msis.py` and
`python3 -B paper/checks/akita_msis.py --proto-v2` (60-digit arithmetic in
`paper/checks/msis_cost.py`):

| Schedule family | L_2 min ADPS16 q | L_∞-native min β (ADPS16 q / MATZOV) | Diagnostic sublattice L_2 q (non-bounding) | Diagnostic full-width L_2 (loose lower, ADPS16 q / MATZOV) |
|---|---|---|---|---|
| v1 `key30` (6 registered rows, 75 unique instances) | 173.57 bits (terminal radius 175.43) | β = 642 (170.13 / 218.28 bits) | 177.55 bits | 107.86 / 144.47 bits |
| v1 direct-fresh (`crates/protogalattice/artifacts/key30_fresh.aks`, 138 unique instances) | 173.57 bits | β = 639 (169.34 / 214.20 bits at W24:L5.g0.outer) | 177.55 bits | 106.27 / 142.81 bits (W26:L1.g0.outer) |
| `key28` recursive (`crates/protogalattice/artifacts/key28_v27.aks`, `crates/protogalattice/artifacts/key28_v28.aks`) | 173.57 bits | β = 647 (171.46 / 218.50 bits) | 177.55 bits | 106.00 / 142.53 bits ((28,28):L1.open) |
| `key28` direct (`crates/protogalattice/artifacts/key28_direct_v27.aks`, `crates/protogalattice/artifacts/key28_direct_v28.aks`) | 173.57 bits | β = 650 (172.25 / 218.50 bits) | 177.55 bits | 106.27 / 142.81 bits ((26,27):root.open) |
| `key19` recursive (`crates/protogalattice/artifacts/key19.aks`, test) | 173.57 bits | β = 650 (172.25 / 218.50 bits) | 179.67 bits | 112.36 / 149.20 bits |
| `key19` direct (`crates/protogalattice/artifacts/key19_direct.aks`, test) | 173.57 bits | β = 639 (169.34 / 214.20 bits) | 179.67 bits | 113.95 / 150.86 bits |

## Consequences and Limits

- Single-matrix BKZ estimates model best-known lattice attacks rather than formal worst-case
  proofs, and they do not include protocol reduction or rewinding losses (see `TRUST.md`).
- **Unvalidated L_∞ cross-check:** unlike `sis_l2` (which is calibrated against
  `paper/checks/msis_estimates.json` from `malb/lattice-estimator`), the L_∞ estimator in
  `paper/checks/msis_cost.py` has not yet been cross-checked in-repo against
  `malb/lattice-estimator` (`norm=oo`) in Sage (Sage is not installed in CI, and as
  `paper/checks/msis_estimates.py` notes, `norm=oo` did not finish on 2^30-column instances in
  4.5 hours). Numerically checking dropped columns (`d < m` from `max(n + 1, 600)` up to `m`)
  across all `key30`, `key28` recursive, and `key28` direct L_∞ instances yields zero reduction
  in the L_∞ estimator's block size β. Cross-checking that L_∞ estimator against
  `malb/lattice-estimator` on representative `key28` instances in Sage remains an explicit
  follow-up before enabling `key28` in the default verifier.
- **Margin note:** `key28` recursive clears the β ≥ 639 floor with +9 blocks of margin above
  ML-DSA-65's 638 (β = 647), and `key28` direct clears it with +12 blocks (β = 650); v1
  direct-fresh and test-only `key19` direct sit at the exact floor β = 639 (+1 block above 638).
  Note that the per-family diagnostic floors in `paper/checks/akita_msis.py` (including
  106.0 / 142.5 for `key28` recursive full-width L_2) are tight regression pins matching the
  current measurements below v1's 107 / 144 registered floors rather than security margins.
- If an improved direct L_∞-SIS attack reduces the estimated cost below β = 638, both v1
  direct-fresh and `key28` would need refreshed Akita schedules under an updated policy.
- This policy governs Akita's internal L_∞ matrices only; the lane IVC chain extraction bounds
  (`paper/checks/v1_security.py` and `paper/checks/v2_security.py`) remain direct L_2
  whole-witness estimates (DR-033, DR-048), and the rank drop from 17 to 16 does not depend on
  this Akita estimator choice.
