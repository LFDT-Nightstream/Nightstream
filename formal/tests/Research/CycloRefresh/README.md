# Repeated refresh with one Cyclo accumulator

**Keep the production limit in place.** The Lean experiment proves a conditional reduction for any number of refreshes. The missing step is a polynomial-time way to supply the local evidence from an accepted Nightstream proof. The branch changes only the formal workspace.

The design borrows the extraction order from [ProtogaLattice, Proposition 1](https://opencryptology.org/2026/1317/text). Each reverse step supplies the opening and the bound that the previous step needs. The shifted representation, eleven reset challenges, and replay schedule are specific to this experiment. The security claims of [Cyclo](https://opencryptology.org/2026/359/text) and ProtogaLattice concern their own protocols.

## What the reduction proves

Let `r` count refreshes after the first. The first boundary covers 65 application steps. Each later boundary covers 63 light steps and one pending step. A final tail contains 0 through 63 steps. Shorter executions before the first refresh fall outside this experiment.

[Experiment.reconstruct](Composition.lean) takes a fixed matrix, a registered circuit predicate, a scheme, and a fresh relation. It requires `Scheme.CircuitSound`, membership in the finite trial space, paired acceptance, and no local fault. Its result gives an explicit list of application witnesses. The list has the original claim's length, satisfies [Scheme.ValidRun](../../../ProtogaLattice/Spec/IVC/Scheme/Construction2.lean), and reaches the claimed final state.

| Reverse step | What Lean uses | What follows |
|---|---|---|
| [Interval.recover](Interval.lean) | A shifted seed with base norm at most 1,408, a ternary hard witness, and at most 64 increments of norm at most 128 | The low balanced trit of three times the opening recovers the hard witness. The scaled norm is at most 29,185. |
| [Batch.align](Suffix.lean) | The current opening, the alternate openings at this boundary, and checked light increment openings on both paths | Subtracting each path's hard and light contributions aligns its commitment with the eleven reset columns. |
| [Fork.decode](Fork.lean) | Aligned commitments, distinct short coins, ternary column bounds, and the residual commitment equation | The recovered pending input opens its commitment. The ten digit openings satisfy the parent equations. |
| [Digits.recompose](Opening.lean) | Nine high trits and the low trit with those checked equations | The parent opens the expected accumulator, has scaled norm at most 29,524, and decodes to the low trit. |
| [previous_ready and gather_sound](Chain.lean) | A registered low trit, matching roots and epochs, and valid rows with matching boundary states at each reached cursor | The same induction hypothesis applies to the parent. Appending each block to the suffix reconstructs the history. |

[Batch.roundtrip](RoundTrip.lean) proves exact recovery of all eleven inputs for well-formed paired runs. Both paths may change the hard witness and subsequent light updates. The theorem requires the same original inputs before the changed challenge. It also requires access to the openings used to subtract each suffix.

## Replay errors and cost

The experiment fixes a deterministic prover strategy. Each of the `11r` challenge positions has a uniform independent coordinate in a nonempty set `D` inside the short challenge set. The retry sequence is uniform, independent of the original tape, and shared across coordinates. A replay changes one coordinate of the original tape and runs the strategy again. It never calls an earlier extractor. A proof for a deployed transcript must justify this model.

Let `p` be the probability that the original run accepts and the search misses a required replay or returns an invalid history. All probabilities use the full trial space, including rejected original runs. For an arbitrary defect predicate on a single transcript, let `ε` be the probability of acceptance with that defect. Let `δᵢ` be the probability of a paired trial without that defect on any selected run that still fails local check `i`.

[Experiment.flat_reduction](Composition.lean) proves the following inequality by counting finite trials.

```text
p ≤ 11r / |D| + (1 + 11r) ε + Σᵢ δᵢ
```

The sum includes the terminal check, the first boundary, and the `r` later boundaries. [Replay.transfer](Transfer.lean) exchanges a selected challenge with its original value. Swapping these values throughout the retry sequence preserves the first successful index. This injection bounds each selected sibling's defect mass by the original defect mass. No independence between selected siblings is required.

The full short challenge set has size `5^64`. That value controls only the first term. The other terms still need bounds. A decoder that ignores its inputs can make the residual term large enough to render the inequality uninformative.

[Experiment.expected_runs](Budget.lean) bounds the mean number of complete runs by `1 + 22r`. The 209-step example has three boundaries and `r = 2`, so this upper bound is 45. It counts proof-extraction work. It gives no timing estimate for the honest prover.

[Experiment.polynomial_work](Budget.lean) requires an explicit accounting hypothesis. If each full run and each of the `r + 2` local stages costs at most `a(r + 1)^d`, the expected work is at most `23a(r + 1)^(d + 1)`. This hypothesis must include producing all suffix openings, transcript processing, and the cost of the decoder. A decoder that calls itself on each sibling could violate it.

[Replay.table_limit](Scan.lean) bounds the number of retries across the whole table. [Experiment.bounded_reconstruction](Budget.lean) shows that outside the charged failure event the bounded search returns the same selected challenges. It requires a correct acceptance test and the prescribed sample stream. [Experiment.limited_composition](Budget.lean) charges an additional timeout term of at most `(1 + 22r) / (B + 1)` for `B` total runs. This bound alone gives no negligible timeout guarantee for a fixed polynomial budget.

## What still needs a proof

1. Instantiate `Experiment.run`, `accepts`, and `claim` with the real verifier and its Fiat-Shamir transcript. Bind the registered circuit, setup, receipt, deferred wiring, memory state, and count to the verified statement. The experiment treats registration as a predicate.
2. Construct `Experiment.decode` from allowed observations. Start with the compressed terminal proof. Recover the terminal opening, the tail, and the first 65 steps. The current theorem takes the corresponding checks as obligations.
3. At a later boundary, obtain the opening on each alternate path and the light increments for both paths. A changed coin can change the entire suffix. Reusing the original suffix requires justification. An honest prover's snapshot cannot establish what an arbitrary prover reveals.
4. Derive the ternary bounds, fresh application rows, and predecessor registration from verified relations. Bound the single-run and joint errors and the work for the concrete decoder. A commitment equation alone gives no ternary bound.
5. Check the resulting protocol on real Starstream traces. Compare serialized proofs and light-fold timings at the same statement and setup. This experiment adds no Rust code, proof fields, or circuit rows.

The first useful test for step 3 is a run with boundaries at 65 and 129 and a nonempty tail. Replay one reset coordinate at 129. Require the decoder to recover the preceding opening using only allowed observations. Then repeat at 193 and account for every call needed to produce the alternate openings.

## Verification

From `formal/`, run `lake build --wfail RefreshResearch`. The default workspace build includes this target. [The audit](../CycloRefresh.lean) checks the named theorems. [The examples](Checks.lean) cover a bounded search, a missing alternative, and a 209-step counter with wrong-state and wrong-length cases. The counter tests the application relation. It does not run Starstream or the compressed verifier.
