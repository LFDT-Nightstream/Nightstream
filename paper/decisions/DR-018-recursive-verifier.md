# DR-018: A recursive verifier, HyperNova style, proved in Lean first

Status: **Accepted** 2026-11-01. Replaces DR-002's exclusion of recursion
and DR-014's run package. DR-019 superseded item 4. DR-020 and DR-022
through DR-028 amended the construction or parameters. DR-030 moves
the step to the lane cube.
[The specification](../../SPEC.md) distinguishes clear and compressed proofs.

## Decision

### 1. The construction

Replace replay of every bundle with one final proof. Follow Kothapalli
and Setty's [HyperNova](https://eprint.iacr.org/2023/573), section 6.3,
Construction 2 for one function. Each augmented step `F'` checks the
application transition and, after the base case, the previous fold.

The public input and output are four-word hashes `h_i` and `h_{i+1}`,
where `h_i = H(pp, i, z₀, z_i, acc/digest(U_i))`. The running accumulator
is `U_i` and the previous fresh instance is `u_i`.

- At `i = 0` require `z_i = z₀` and set `U₁` to the empty accumulator.
- Otherwise require the output of `u_i` to equal `h_i`. Verify the fold of `u_i` into `U_i` at index `i − 1` to get `U_{i+1}`.
- In both cases check the application's witness at `z_i` and its transition to `z_{i+1}`.

For a clear proof the caller supplies `n, z₀, z_n`. The verifier checks
the last output hash, folds `u_n` into `U_n`, then checks the resulting
accumulator against its witness. That witness is public. Recursion
does not provide zero knowledge. DR-028 adds compression. The current
split final check omits the last fold (DR-033).

### 2. Bind the statement before the first challenge

Keep DR-007's order. Bind the entire assembled CCS through `pgl/pp`,
including the public columns and application rows. The lane encoding
also binds the layout. Binding only the circuit generator would omit
the concrete statement. See Khovratovich, Rothblum and Soukhanov
(ePrint 2025/118) and Fenzi (ePrint 2026/1838, Theorem 5.5).

Since `pp` hashes the CCS, it cannot be a constant in that CCS.
The circuit takes it as advice in the state hash and fold transcript.
The final verifier recomputes the endpoint hash with its own key.
Reverse extraction must connect that key to the earlier advice or
return a collision on the actual preimages. Keep the iteration below
`q` to avoid wraparound. This does not prove Fiat-Shamir security.

### 3. Lean defines the recursive circuit

Lean emits the recursive rows, column layouts, application interface
and witness program. Rust loads the package and attaches application
rows. This avoids a second implementation of the recursive gadgets.
A wrong witness program can prevent honest proving. The assembled
rows define validity.

For v1 on the lane cube, `LaneFPrimeV1` covers the circuit with the
constant column decoded as one. `V1LaneComplete` covers valid runs
up to the cap, with `8 < 2^ℓz` and a block that fits the circuit and
its spans. See the [audited targets](../../formal/STATUS.md).

### 4. Row choice

**Superseded by DR-019 on 2026-11-10.** [Phase 0](../recursion-costs.md)
chose R1CS to preserve the three-matrix proofs. At `2^19` it left
186,776 application columns. A seventh-power term fit at `2^17` with
only 15,884 columns left. At `2^18` it left 146,432 and raised proof
size from 7,984 to 10,752 bytes. The later SuperNeo timing target
justified changing the row. DR-019 chose a cubic row, DR-026 added
a seventh power, and DR-032 changed the product term.

### 5. The security statement

The local name `IVCLemma17` refers to reverse extraction based on
HyperNova Appendix H.3 **Lemma 18**. HyperNova's Lemma 17 is completeness.

- **Assumption 1 (A1).** Assume knowledge soundness of the actual non-interactive fold with one error `ε` for every admitted adversary, including circuits that compute Poseidon2 and the commitment. This assumes an efficient extractor directly. DR-013's proposed transfer does not establish it.
- **A2.** Assume state-hash collision resistance when ruling out the collision alternative. A collision can arise in the outer hash or the accumulator digest.
- **A3.** Assume Module-SIS hardness at the extracted bound when ruling out the other break.
- **A4.** The extractor must run in expected polynomial time. The generic statement takes admission and efficiency as predicates. The machine results below account for particular operations.

[The generic theorem](../../formal/ProtogaLattice/Claims/IVC/KnowledgeSoundness.lean)
requires A1, circuit soundness, closure under the extraction stages,
an admitted starting stage, a depth bound and a decider extractor
of error `δ`. For claims of at most `n` steps, after `n` stages at
most an `n ε + δ` share of tapes and coins carry an accepted claim
without a valid extraction. An extraction gives a valid history, a
state-hash collision or a break of the relation. Tapes and coins are
finite and nonempty. The split theorem uses `n` stages for claims of
at most `n + 1` steps with both final openings.

For a clear witness the final check implies the running relation,
so `δ = 0` (`deciderSound_clear`). At fixed setup, for a fitting block
on its spans with `8 < 2^ℓz`, `V1LaneKnowledge` uses A1 and `Closed`.
At `2^19` positions it takes the running bound `8192 + (64 − k)·128`
after `k` folds, fresh bound one and Module-SIS bound 16,777,216.
Backward extraction needs the extra allowance for each remaining fold.
There is **no concrete security figure at 64 steps**. See
[TRUST.md](../../TRUST.md) for compression and adaptive setup.

### 6. The cap stays at 64 folds

In item 1's clear proof the base step folds nothing, the next `n − 1`
steps fold once each and the final proof folds once. Reserve that last
fold before running another application step. DR-020 introduced two
slots and refresh on 2026-11-10. DR-027 restored one slot and the
64-step cap on 2026-11-18.

### 7. SuperNeo attribution

The design follows SuperNeo at `9e59fd5` (Apache-2.0), especially
`FormalCircuit`, the Construction 2 model, the reverse-extraction
stages in `HyperNovaVisitedSecurity.lean`, and the separation of the
package from its Rust consumer. The local proof counts finite tapes.
[NOTICE](../../NOTICE) credits the adaptations.

## Generic application interface

These decisions date to 2026-11-08. Earlier packages embedded the
application, which required Lean for each new application.

1. Emit `F'` alone. The application supplies the next state and its own private columns.
2. Treat an application as a [block of rows](../../formal/ProtogaLattice/Implementation/Circuits/Assembly/Block.lean) on the constant, input state, output state and its own columns. The witness supplies the output and private columns. Validity means all block rows hold.
3. The state has four field elements. Larger application states need a commitment in the application rows.
4. Emit a package for each supported size. The original R1CS range was `ℓ₁ = 19` through 23. DR-019 extended it down to 18. Padding affected witness and proof sizes even when proving skipped it.
5. Assemble in Rust. Wire the block to both state vectors and derive `pp` over the resulting CCS. The verifier builds its key from its own assembly and the package's profile. The bare recursive circuit leaves the application's next state free.
6. Keep a Poseidon2 chain in Lean as the golden application. Rust can build other applications without Lean. An application may ignore a state coordinate because the hash still binds it (DR-014, decision 2).

Eight link rows isolate the public cells so the circuit can compute
its own public contribution before the remaining rows exist. The proof
of row compilation does not establish that the exporter fills the same
assignment. The [vector checks](../../vectors/README.md) test that boundary.

For numbered phase citations, see the [original record](README.md#decision-history).

## Recursive extractor machine costs

The fixed-depth argument charges finite control and expected transitions.
Child tapes frame the extractor's private bits before the parent's original
bits. Arbitrary cost-free relabeling can exceed the finite program budget
(`Security.recursive_closure_fixed_wire`).

[The machine reductions](../../formal/ProtogaLattice/Claims/Security/Reductions/RecursiveUpdate.lean)
project the fold and replay a certified extractor on the same child tape.
`recursive_extractor_replay` charges 33 extra units of control and at most
`2X + 4` extra expected steps at length bound `X`. `recursive_successor_inputs` pairs
the framed parent record and answer. `recursive_record_bytes` accepts
exactly canonical record and answer pairs. `recursive_application_tapes` charges
for conditioning on one application's accepted tapes. The inverse
probability factor can be large.

`canonical_recursive_closure` charges a fixed-setup lookup table to
finite control. [RecursiveUpdate](../../formal/ProtogaLattice/Claims/IVC/RecursiveUpdate.lean)
also supplies a table-free update. For a fixed application, `shared_machine`
takes the derived key and `seeded_machine` derives it. `adaptive_runtime`
uses one polynomial bound across requests. `adaptive_expected` and `adaptive_child` charge a
tape-count multiplier for an arbitrary finite producer. Their bounded versions remove it given a deterministic
polynomial output-length bound. Fixed-setup closure alone gives no
extractor chosen before setup.

## Open

The in-circuit hash and efficient extraction at depth remain assumptions.
Related work includes BCLMS on constant-depth PCD (ePrint 2020/1618),
Deo and Tremblay Thibault (ePrint 2026/1127, section 4) and the osROM
(ePrint 2025/1663). The original profile also left serial setup hashing,
build-sensitive kernel timings and duplicate application cell storage
open. The measurements in Phase 9 concern that historical implementation.
