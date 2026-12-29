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
