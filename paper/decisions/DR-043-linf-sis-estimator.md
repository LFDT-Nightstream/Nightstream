# DR-043. L_∞-native SIS estimator policy for Akita schedules

## Context

Akita commitment schedules (`LayerZero-Labs/akita@d50f700`) declare two kinds of Module-SIS
security instances per matrix:

1. Direct Euclidean (L_2) instances, carrying a squared collision bound.
2. Box-constrained (L_∞) instances, carrying a coefficient infinity-norm bound, selected under
   Akita's 169-bit ADPS16 quantum policy (targeting ML-DSA-65 SelfTargetMSIS at BKZ block size
   638, 169.07 ADPS16 quantum bits).

For an L_∞ instance with scalar rows n, scalar columns m, modulus q, and box bound B_∞, naive
Euclidean relaxations do not price an attack on the actual L_∞ problem:

- **Active-sublattice L_2 relaxation:** optimizes the Euclidean SIS estimator at
  B_2(d) = B_∞ · sqrt(d) over active sublattice dimension d ≤ m. This constrains the solution's
  support to d coordinates and ignores the remaining m − d columns, pricing a harder constrained
  problem and over-reporting block size by up to ~2.4×.
- **Full-width L_2 relaxation:** runs the Euclidean SIS estimator at B_2 = B_∞ · sqrt(m). This
  grants the attacker the Euclidean budget of all m coordinates while BKZ spends it on a Z-shape
  slope of d ≪ m coordinates, producing a vector whose L_∞ norm exceeds B_∞ by roughly
  sqrt(m / d) and is not a valid L_∞-SIS solution. It under-reports block size by roughly
  1.14×–1.70×.

When `key28` schedules were added alongside v1's `key30` and direct-fresh schedules (DR-042),
this discrepancy became explicit: every `key28` row clears Akita's 169-bit ADPS16 quantum
target with margin under the L_∞-native estimator, whereas the diagnostic full-width L_2
relaxation reads 106.00–106.27 ADPS16 quantum bits (just as it reads 106.27 bits on v1's
existing direct-fresh schedules and 107.86 bits on v1's registered `key30` schedules).

## Decision

1. **Gate Akita L_∞ instances on the L_∞-native estimator in `paper/checks/msis_cost.py`.**
   In `paper/checks/msis_cost.py` and `paper/checks/akita_msis.py`, the L_∞ estimator prices
   each box-constrained instance directly in its own norm (one BKZ-β run over the full q-ary
   lattice whose terminating sieve must output a vector inside [−B_∞, B_∞]^m, with no Euclidean
   relaxation). Over all 279 instances in the v1 `key30` and direct-fresh schedules, it agrees
   with or sits at most 1 block size above Akita's own SIS estimator, so requiring β ≥ 639 in
   `paper/checks/akita_msis.py` guarantees β ≥ 638 (169.07 ADPS16 quantum bits) under Akita's
   estimator.

2. **Gate direct L_2 instances on the Euclidean SIS estimator in `paper/checks/msis_cost.py`.**
   Every direct L_2 instance in `key30`, `key28`, and `key19` must clear the 173.0-bit ADPS16
   quantum floor; every schedule achieves at least 173.57 bits.

3. **Keep the two Euclidean relaxations strictly as diagnostics, while preserving all original
   v1 `key30` regression floors.**
   - `paper/checks/akita_msis.py` retains all four original v1 `key30` snapshot assertions
     unchanged (L_2 q ≥ 173.0, active-sublattice L_2 q ≥ 175.0, full-width L_2 q ≥ 107.0,
     full-width L_2 MATZOV ≥ 144.0) in addition to the L_∞-native floor (β ≥ 639), so nothing
     weakens v1's existing regression checks.
   - `paper/checks/akita_msis.py --proto-v2` gates the six `key28` and `key19` schedules on the
     L_2 floor (q ≥ 173.0) and the L_∞-native floor (β ≥ 639), and does not gate on the
     diagnostic full-width L_2 relaxation.

## Measured Schedule Summary

Reproduced by `python3 -B paper/checks/akita_msis.py` and
`python3 -B paper/checks/akita_msis.py --proto-v2` (60-digit arithmetic in
`paper/checks/msis_cost.py`):

| Schedule family | L_2 min ADPS16 q | L_∞-native min β (ADPS16 q / MATZOV) | Diagnostic sublattice L_2 q | Diagnostic full-width L_2 (ADPS16 q / MATZOV) |
|---|---|---|---|---|
| v1 `key30` (6 registered rows) | 173.57 bits (terminal radius 175.43) | β = 642 (170.13 / 218.28 bits) | 177.55 bits | 107.86 / 144.47 bits |
| v1 direct-fresh (`crates/protogalattice/artifacts/key30_fresh.aks`) | — | β = 639 (169.34 bits at W24:L5.g0.outer) | 177.55 bits | 106.27 / 142.81 bits (W26:L1.g0.outer) |
| `key28` recursive (`crates/protogalattice/artifacts/key28_v27.aks`, `crates/protogalattice/artifacts/key28_v28.aks`) | 173.57 bits | β = 647 (171.46 / 218.50 bits) | 177.55 bits | 106.00 / 142.53 bits ((28,28):L1.open) |
| `key28` direct (`crates/protogalattice/artifacts/key28_direct_v27.aks`, `crates/protogalattice/artifacts/key28_direct_v28.aks`) | 173.57 bits | β = 650 (172.25 / 218.50 bits) | 177.55 bits | 106.27 / 142.81 bits ((26,27):root.open) |
| `key19` recursive (`crates/protogalattice/artifacts/key19.aks`, test) | 173.57 bits | β = 650 (172.25 / 218.50 bits) | 179.67 bits | 112.36 / 149.20 bits |
| `key19` direct (`crates/protogalattice/artifacts/key19_direct.aks`, test) | 173.57 bits | β = 639 (169.34 / 214.20 bits) | 179.67 bits | 113.95 / 150.86 bits |

## Consequences and Limits

- Single-matrix BKZ estimates model best-known lattice attacks rather than formal worst-case
  proofs, and they do not include protocol reduction or rewinding losses (see `TRUST.md`).
- If an improved direct L_∞-SIS attack reduces the estimated cost below β = 638, both v1
  direct-fresh and `key28` would need refreshed Akita schedules under an updated policy.
- This policy governs Akita's internal L_∞ matrices only; the lane IVC chain extraction bounds
  (`paper/checks/v1_security.py` and `paper/checks/v2_security.py`) remain direct L_2
  whole-witness estimates (DR-033, DR-042).
