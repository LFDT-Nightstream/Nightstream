# DR-027: Stacked claims, one claim per instance after the merged sum-check

**Proposed 2026-11-17. Implemented 2026-11-18.**
After DR-015's merged sum-check, send one combined claim per instance.
Use one slot and restore DR-018's 64-step cap. DR-028 and DR-031
changed the size and rank. [DR-030](DR-030-hybrid-encoding.md) moved
the step to the lane cube and changed how it represents the multipliers.

## 1. The readings

The original proof spent 10,240 of 15,488 bytes sending claims at
`2^22`. The final check needed just six linear readings. For coefficients
`C_{k,l} ∈ E^D`, reading `k` evaluates `Σ_l Σ_t C_{k,l,t} Y_{l,t}`.
The fresh input supplies one witness reading for the range check and
four matrix readings for the CCS. The accumulator supplies one weighted
reading (`mergedRead`, `finalV`, `mergedFinalL_eq_finalV`).

Both instances send all six values so they can share the same multipliers.
The six values that only the stack check reads cost 96 bytes.

## 2. The stacked claim

After `r′`, each instance sends its readings `v_k`. The verifier draws
`λ⃗ ∈ E^3` and computes `G_l = Σ_k eq(λ⃗, bits(k)) C_{k,l}`.
Each instance sends `Ŷ = Σ_l G_l · Y_l` in `R ⊗ E`, two ring elements.
The verifier checks `ctR(Ŷ) = Σ_k eq(λ⃗, bits(k)) v_k` and runs
DR-015's final check on the values (`stackMult`, `stackClaim`).

Three binary coordinates cost three error units. Powers of a single
challenge would have cost five for the same proof length.

## 3. The ring twist

SuperNeo Lemma 6 gives the identity
`ct(tw(c) · p) = Σ_t c_t p_t`. Apply it to the coordinates of each
multiplier over `E`. This combines the witness functional and the
matrix functional with weights `3^t` in one claim. Scalar weights alone
would need two claims per instance. See [the negacyclic twist](../../formal/ProtogaLattice/Foundations/Ring/Nega/Twist.lean)
and `ctR_stackClaim` under `RingTwist`.

## 4. The fold

At fixed multipliers and point, exactness is two homogeneous linear
rows in `(u, Ŷ, w)` (`stackRows_eq_zero_iff`). DR-001's degree-one
fold therefore uses `t = 1`. With the same `G` on both instances, the
output claim is `Ŷ_0 + c Ŷ_1`. The two honest rows vanish, so the
honest prover sends one zero ring element for `F`.

## 5. The accumulator

`StackAccRel` requires an opening `A w = cm`, norm at most `γ` and
`Σ_a pow_a(β) row_a(u, Ŷ, w) = e`. The latter gives the linear
equation that the next merged sum-check reads (`StackAccInst.toLin`,
`stackAccEq_iff_lin`). Zero satisfies the initial relation at any point
and multipliers with witness zero (`stackAccRel_zero`).

On the position cube the verifier reconstructed `G` from `r′_lo`, `λ⃗`
and `μ`, just 28 base-field elements. The accumulator carried `r′_hi`.
On the lane cube the point includes both parts of `r′` and reconstruction
also needs dense matrix weights (DR-030 §3).

## 6. The refresh

The stacked refresh was discarded. Its sizes and bounds never applied
to the one-slot implementation.

## 7. The transcript and the parameter words

The verifier reconstructs `G` from the path. After the final round
point it follows this order (`stackStepPattern`). Absorb counts are
base-field elements.

| Operation | Label | Count |
|---|---|---|
| Absorb | `sum/values` | 24, fresh before accumulator |
| Squeeze | `sum/lambda` | 3 elements of `E` |
| Absorb | `sum/claims` | 256, `Ŷ_1` before `Ŷ_0` |
| Squeeze | `fold/sigma`, then `fold/delta` | 1 element of `C` each |
| Absorb | `fold/F` | 64 |
| Squeeze | `fold/alpha`, then `fold/c` | 1 element of `C` each |

The pattern changed the tags. The parameter words retained `n = sν = 8`,
so `ν = 2` fixes four matrices, six readings and three coordinates.

## 8. Soundness

With exact claims and two children per coordinate, `eq_of_stack_tree`
gives the true readings. `stack_sound_tree` assumes exact claims. The
step-level `stack_step_tree_extract` uses the fold to discharge that
premise, subject to the stated collision alternative.

**The binding route.** With openings fixed, `stack_count` adds three
units for `λ⃗`. The historical position step at `2^22` had a binding
fraction `3/|C| + 239/|E|` (`stack_bindError_eq`). Its extraction
threshold was about `2^−119.48` (`V1StackBindArithmetic`). The counts
assume uniform challenges. [TRUST.md](../../TRUST.md) separates those
assumptions from the deployed transcript.

**Completeness.** From valid honest inputs, `stack_step_complete` gives
acceptance for every `c ∈ C` and output bound `γ + T(b − 1)` with
`e* = 0`. `run_complete_zero` starts with the zero accumulator and
requires a schedule within the cap.

## 9. Sizes and recursion

At rank 18 and `2^22`, the proof fell to 5,952 bytes and the accumulator
from 2,220 to 1,544 field elements (`V1StackSizes`). At `2^20` the
one-slot verifier took 94,148 rows against 135,363 for two slots.
These historical sizes precede DR-030.

## Dropping the refresh

On 2026-11-17 a bounded run was deemed sufficient. Removing DR-020
and DR-024 eliminated the second circuit, its slot and child
commitments. The original final proof performed the last fold, so `n`
steps used `n` folds. DR-033 item 6 removes that fold for compressed
proofs. The run cap remains 64 steps. For a light chain from zero the
honest budget is `64·128 = 8192` and the historical `V1StackFoldChain`
uses the chain bound 16,777,216.

## The review

1. Bind values and claims in the order in §7. Derive the multipliers locally.
2. Uniform challenges are a hypothesis of the counts in §8.
3. The extra six readings in §1 make a shared multiplier possible.
4. Use the step-level theorem for extraction, as in §8.

## Historical citations

The [original unit references](README.md#decision-history) distinguish
Phase A's A7 (claim checks), A8a (weights) and A8b (transcript and
final check) from Stage A's A5 (shared definitions) and A7 (Rust IVC).
B1 denotes one-slot recursion, including sizes in B1.5 and column
assembly in B1.6. See the [original record](README.md#decision-history) for the retired formats.
