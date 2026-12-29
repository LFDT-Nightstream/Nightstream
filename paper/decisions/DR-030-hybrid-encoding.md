# DR-030: The hybrid witness encoding

**Accepted 2026-11-21.** Proposed 2026-11-20 and amended 2026-11-21.
Pack logical columns into ring coefficients and run the merged sum-check
on those lanes. This replaces DR-010 item 2 and changes DR-015's cube,
DR-027's readings, DR-028's key size, DR-029's segment capacity and
DR-031's rank. [DR-033 items 4 and 5](DR-033-superneo-configuration.md)
replace alignment and size. Rank 17 remains.

## 1. The layout

In the original Micro census, bits and small values occupied 81.3% of
live columns. DR-010 gave each a ring element. Adopt SuperNeo's layout
and factored matrices (`e57744b`, `neo-reductions` and the bounded-depth
relation). A lane `λ` is coefficient `λ mod 64` of element `⌊λ/64⌋`.
A column uses disjoint lanes, one per balanced ternary digit.
The public layout fixes their positions before proving.

The original rule packed up to 36 digits and aligned wider values on
their own element. The cutoff was below the modeled crossover under
all three cost assumptions. At 41 digits the tiled costs were nearly
equal. DR-033 now packs field spans into 41 consecutive lanes in column
order, even across an element boundary. A ternary value uses one lane.
A bit still needs its Boolean constraint because the range admits `−1`.

## 2. The relation

A fresh opening requires `Aw = cm`, ternary coefficients throughout
`w` and a satisfying field assignment `z = G·cf(w)` with the public
columns set to `x`. The fixed map `G` weights digit `i` by `3^i`.
Factoring each matrix as `M_l G` avoids expanding the stored cells.
An entry `v` on coefficient `t` becomes `v X^(−t)` in the ring.
Taking the constant term recovers the field contribution, by
SuperNeo's twist (DR-027 §3).

**What the extractor gives.** In the accepted tree argument the
zero-check enforces range on every lane and the CCS on the decoded
assignment. The `β_lo` check recovers the accumulator equation
coefficient by coefficient. DR-027's fold and chain retain their
collision alternatives. A width too small for an honest value prevents
encoding. It never exempts a lane from the range check. See
[the lane specification](../../formal/ProtogaLattice/Spec/Folding/Lane/)
and [the audited targets](../../formal/STATUS.md) for the tree and
opening hypotheses.

## 3. The merged sum-check on the lane cube

Use the same `6 + ℓ_hi` variables for rows and lanes. Pad unused rows
with zero and require `rows ≤ 64m`. The sum-check polynomial is
`eq(X,α)·(NC(w̃₁(X)) + γF(X)) + γ² Acc(X)`. Both the CCS and range
terms depend on the low six coordinates. Every round therefore sends
eight extension elements. The accumulator carries all of `r′`.
DR-027 §7 still gives the transcript with `kl = kh`.

The low coordinates now index rows. The accumulator batches coefficients
inside the constant term using `ρ_{l,a} = ê(β_lo)·ω_{l,a}` from the
previous linear equation. Its matrix reading is
`Σ_a ẽ_a(r′)·ct(ρ_{l,a}·Y_l)`. Each matrix needs a full vector `K_l`
in `E^64` (`laneWtK`, `readCf_laneCf_last`). The verifier recomputes
these weights. The original rank-17 accumulator at `2^21` required
1,982 field elements including 512 for the four vectors. The earlier
1,490 estimate omitted the dense representation. The proof carries
no multipliers.

**The knowledge error.** The original count under uniform challenges
was `65 + 9ℓ_hi` units over `E` and four over `C`. The first six
rounds rose from degree four to eight. See [the step counts](../checks/step_security.py).

## 4. The step

The original `2^21`-element key accommodated one projected WASM
segment per step. Under the step selection rule, `2^21` used 254 of
255 units, while `2^22` exceeded the target. At the chain bound
16,777,216, the historical ADPS16 quantum estimates were 116.60 bits
at rank 16 and 127.20 at rank 17. This set the rank. DR-033 reduced
the key to `2^19` once packing permitted it.

## 5. Products gated by a bit

Unit H8 specialized the old cubic compiler. Over a field,
`a·b² = 0` expresses a zero product. For a checked bit `pad`,
`a₂ − pad = a₀·(1 − pad)²` expresses selection in one row.
Without the bit check the latter substitution is invalid. The Micro
memory block fell from 3,975,979 rows to 1,863,899. DR-032 later
made general products single-row operations.

## 6. F′

H4's original `laneFPrime_v1_sized` counted 106,943 columns and
107,014 rows at `2^21`. The dense weights alone took 7,772 rows
(`laneWtKFC_v1_sized`). Each accumulator digest required 166
permutations. Both costs mattered because the recursive verifier
computes the successor and hashes both states.

## 7. What does not change

The degree-one fold on two stacked rows, the ternary norm bound, the
field, ring, challenges and expansion factor stay the same. The
commitment sees 64 ternary coefficients in either layout.

## Cost

[The original model](../checks/hybrid_costs.py) used the S4 census
and timed kernels. It excluded witness construction and compression.
For one Small segment the estimated fold was 2.72 to 2.90 s. Three
historical runs with memory took 2.82, 2.73 and 3.11 s including
witness export. See [the original comparison](README.md#decision-history).

<details>
<summary>Historical inputs and results checked by hybrid_costs.py</summary>

The model compares DR-010 (rank 16, `2^20`) with the original hybrid
(rank 17, `2^21`). Both predate DR-033.

**Segment capacity.** Subtracting SuperNeo's memory step from the S4
census left 265,494 field values and 2,405,184 bits at Micro, and
223,030 field values and 2,020,416 bits at Small. The Lean census
recorded 1,056,040 fewer products in Micro's one-row memory block.

| Micro memory | Before H8 | One-row forms |
| --- | ---: | ---: |
| Field values | 967,937 | 852,707 |
| Ring elements | 1,016,239 | 868,608 |
| Columns | 3,931,210 | 1,819,130 |
| Rows | 3,975,979 | 1,863,899 |

| Ring elements including projected F′ | Before H8 | One-row forms |
| --- | ---: | ---: |
| WASM Micro | 1,413,408 | 1,265,777 |
| WASM Small | 1,507,748 | 1,374,521 |
| interleaving, 8 steps merged | 1,224,916 | 1,125,273 |

The largest segment had 5,623,969 rows. Element count set `ℓ_hi = 21`
in all three cases. At one step per segment instead of eight, a
64-step run could hold 64 segments instead of 8.

**Original step selection.** The table records units over `E` and
the knowledge error reported at the time under uniform challenges.

| Positions | DR-010 | Hybrid |
| --- | --- | --- |
| 2^18 | 203 units, 2^−120.33 | 227 units, 2^−120.17 |
| 2^20 | 221, 2^−120.21 | 245, 2^−120.06 |
| 2^21 | 230, 2^−120.15 | 254, 2^−120.01 |
| 2^22 | 239, 2^−120.10 | 263, 2^−119.96 |

At the chain bound in section 4 the other historical ADPS16 quantum
estimates were 121.37 bits at rank 16 and `2^20` and 122.43 at rank 17
and `2^22`. At rank 17 and `2^21` the ADPS16 classical and default
figures were 140.16 and 166.79 bits respectively (DR-022).

**Proof and verifier sizes.** The proof grew from 5,696 to 6,208 bytes
per fold. DR-010's accumulator had 1,412 field elements. Dense
multipliers increased each projected hybrid digest from 125 to 166
permutations (section 3).

Before that correction, the F′ projection at fixed rank 17 and `2^21`
went from 91,943 columns by 92,014 rows to 93,731 by 93,802. The
additional 1,788 rows and columns included eight more permutations.

| Source of additional rows | Rows |
| --- | ---: |
| Coefficient rounds | 900 |
| Round chain | 144 |
| Equality tables | 144 |
| Public term | 288 |
| Two digests of the longer point | 300 |
| Accumulator scaling | 12 |

The segment model used 97,077 live columns including inputs.
The first block column in Lean was 110,831, a difference of 13,754.
Section 6 gives the corrected F′ dimensions.

**Kernel costs.** The 2026-11-20 benchmark used `b1e5b00` arithmetic
on an Apple M5 Pro with 18 threads. Rates came from the third set of
seven repetitions. The scratch benchmark was never committed. The
script reproduces the projections from the recorded rates.

At rank 18 the initial estimate of 3.82 to 4.31 µs per packed block
implied a crossover at 32.6 to 36.9 digits. The benchmark gave 3.33 µs
for `b1e5b00`, moving the crossover to 42.8 digits, or 41.6 with tiles.
At rank 17, 41 tiled lanes cost 1.711 µs against 1.714 µs aligned.

| Kernels | Aligned, µs | Packed, µs | Crossover, digits | Saving per element vs rank 18, ns (rank 16 / 17) |
| --- | ---: | ---: | ---: | ---: |
| `b1e5b00` | 2.14 | 3.25 | 42.2 | 177 / 89 |
| Tiled | 1.71 | 2.67 | 41.1 | 134 / 67 |
| Tiled, unblinded | 1.35 | 2.31 | 37.5 | 94 / 47 |

**Projected fold times in seconds.** Ranges reflect local versus
uniform column access at 0.74 to 3.98 ns per entry. The end-to-end
case uses two Micro segments and one interleaving segment. The
Enzo-like case substitutes Small for Micro. The rank 18 projection
using the original whole-step census was 5.07 to 5.54 s for the
tiled Enzo-like case.

| Workload | `b1e5b00` | Tiled | Tiled, unblinded |
| --- | ---: | ---: | ---: |
| WASM Micro segment | 3.05 to 3.25 | 2.50 to 2.70 | 2.04 to 2.24 |
| WASM Small segment | 3.27 to 3.47 | 2.68 to 2.88 | 2.18 to 2.38 |
| interleaving segment, 8 steps merged | 2.62 to 2.75 | 2.14 to 2.26 | 1.73 to 1.86 |
| End-to-end | 8.72 to 9.24 | 7.13 to 7.66 | 5.82 to 6.34 |
| Enzo-like | 9.17 to 9.69 | 7.49 to 8.01 | 6.10 to 6.62 |
| Enzo-like, before H8 | 10.25 to 10.87 | 8.40 to 9.02 | 6.88 to 7.49 |
| DR-010, a Micro segment in 8 steps | 15.64 | 12.65 | 10.16 |
| DR-010, the end-to-end test | 41.74 | 33.82 | 27.22 |
| DR-010, Enzo-like | 42.28 | 34.25 | 27.56 |

The projected tiled speedup for the Enzo-like case was 4.3 to 4.6×.
For Micro with local access, aligned elements accounted for 83% of
the time, including 1.462 s for the memory block's 852,707 field values.

```text
aligned elements    1,212,247 × 1.71 µs     2.078 s    83%
packed blocks          53,530 × 2.67 µs     0.143 s
rows                5,409,569 × 25.2 ns     0.137 s
fixed                                       0.100 s
entries                55.7 M × 0.74 ns     0.041 s
```

**Calibration.** DR-029 measured full folds of 2.53 s and 2.04 s
with the original and tiled kernels. The model gave 2.41 s and
1.93 s, or 0.95 of each measurement. In DR-031, lowering the rank
from 18 to 16 cut F′ live columns by 5,842, from 97,523 to 91,681.
The predicted savings for bits and toy folds were 0.150 s and 0.023 s.
Measured medians fell by 0.114 s and 0.024 s. Using the bits median
alone implied 100 ns saved per element, raising the projected rank 17
Enzo-like time by 0.07 s.

</details>

### The lane fold's cost

H6b and H6c used five changes identified by number in the Lean sources.

1. Combine aligned elements with the same public pattern before the
   ring product. Use a dot product for twisted reads.
2. Build equality tables only for retained positions.
3. Limit witness work to elements that the assignment reaches.
4. Evaluate the degree-four range term at five points and extend it.
5. Share column weights and row reads and defer reduction of dot products.

These were implementation choices. The identities in
[the executable model](../../formal/ProtogaLattice/Implementation/Folding/Lane/Computation/)
do not verify the native kernels.

## Layout binding and termination

A valid truncated prefix can pass compression. The application must
check termination. For a per-circuit span layout, `pgl/pp` absorbs the
head and each span after the CCS words. See
[`spanWords`](../../formal/ProtogaLattice/Implementation/Folding/Lane/Computation/Layout.lean)
and [`ppDigest_binds`](../../formal/ProtogaLattice/Implementation/Transcript/FiatShamir/Seeded.lean)
for the encoding limits and collision alternative.
[A layout given lane by lane](../../crates/protogalattice/src/folding/setup.rs)
has no span words.

## Limits of the comparison

The census treated range-checked words as full field values. It did
not measure separate 21-digit spans for 32-bit words. Whether segments
fit together depends on geometry (DR-033 item 7). The original
comparison covered SuperNeo's accumulator only in outline.

The [historical trials](README.md#decision-history) include the H6d
compression and memory runs, H6f timing checks and H7b2 layout changes.
Single trials at different loads establish neither constant-time behavior
nor current performance parity. Use the [live comparison](../../crates/pgl-starstream/live/README.md)
for current timings.
