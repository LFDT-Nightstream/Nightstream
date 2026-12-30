# DR-034: Direct-assignment fresh-only compression

**Implemented in Rust and Lean. No acceptance recorded.**
[The codec](../../crates/protogalattice/src/lifecycle/compressed/codec.rs)
emits kind 17 for direct proofs and reads kind 16 as well. The version
byte identifies the lane protocol. Kind 15 retains the general verifier
for existing proofs, including one-step proofs.

## Decision

When every run has one step, the output projection reads only the public
state. The ledger fixes the circuits and endpoints. Direct compression
also requires `LaneSetup::is_direct_fresh()` on every layout, with
`b = 2`, private widths in `{0, 1, 41}` and positive width for every
private column used by a CCS cell.

1. Omit fresh Ajtai commitments. For a satisfying assignment with constant
   one, registered public state, zero unused width-zero entries and ternary
   width-one entries, `DirectFresh.freshOK_of_direct` gives `FreshOK`
   with `w = encodeLaneC z` and commitment `Aw`.
2. Pack private field assignments into aligned chunks of `2^chunk_vars`
   entries in `W`, with `chunk_vars ≤ 15`. No key or lookup table needs
   an opening.
3. Batch equal round counts and degrees by powers of `β`. For a fixed
   table satisfying `BatchedFreshTruth`, outside the bad sets and with
   matching terminal evaluation, `DirectFresh.batchedFreshGame_avoids`
   gives vanishing CCS and uncovered-lane residuals. Boolean rows already
   imply ternary range (`DirectFresh.bool_row_nc`). Width 41 covers the
   field at this prime (`abs_centre_le_balReach41`).
4. Combine the uncovered-lane evaluation when present and the matrix
   evaluations with `(ω, μ)`. The degree-two `DirectFresh.scalarMainGame`
   reduces `Σ_x W(x)G(x)` to a single-group Akita opening of `W`.
5. Kind 16 sends both full polynomials. Kind 17 sends the fresh quotient
   tail and two main coefficients. Restore the polynomials before the
   Fiat-Shamir draw.

For fresh coordinate `a`, factor `p(X) = ((1 − a) + (2a − 1)X) h(X)`.
Given `s = p(0) + p(1)`, recover `h₀ = s − a Σ_{i≥1} hᵢ`. No division
is needed, even at `0`, `1` or `1/2` or after a vanishing equality
factor. In the main round recover `c₁ = s − 2c₀ − c₂`.
`DirectBatch.equalityFactor_dvd_rounds` needs matching prefix lengths.
Over a field with the Boolean-sum identity,
`Compression.Lib.factoredRound_restore` recovers the round and
`Compression.Lib.factoredRound_degree` bounds its degree by the tail length plus one.
See [equality factorization §1.1](https://eprint.iacr.org/2024/1210.pdf#page=3).

## Security

[DR-041](DR-041-ordered-executions.md) uses three ordered lanes for the
native Small create. [DR-056](DR-056-local-proof-replay.md#replay) archives
the following six-lane result for DR-037's separate
step and close lanes. Its measured layout packed 278 chunks of `2^15`
cells into `W` with 24 variables. Three degree-eight batches took
22, 21 and 20 rounds, costing 32, 32 and 29 draws. Rust tests checked
chunk placement and close setups. The step sizes and grouping came
from one live run.

[`WholeRun.registered_ideal_sound`](https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/RunFrame.lean#L265-L280)
bounds ideal failure by `queries × 32 / |Fq²|` with registered endpoints,
supported rows, bounded degree and at most 32 draws per batch.
`WholeRun.registered_checkpoint_bound` adds extraction misses and
returned breaks. The [compact bound](https://github.com/LFDT-Nightstream/Nightstream/blob/72b62bf9d08a4b2915975bc870341a765b5dd119116b8eaee48228dfdd98970e/formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactRegistered.lean#L201-L280)
also requires circuit fit and packed column bounds.
`CompactLane.Direct.smallCreate_checkpoint_bound` specializes it to
the six lanes. Rust's 256-draw ceiling alone does not imply these bounds.

The [opening coupling](../../formal/ProtogaLattice/Implementation/Compression/Game/CheckpointOpening.lean)
must fix the same witness table before the fresh challenges and preserve
the query budget. Establishing it for the shipped verifier and
identifying a returned break as a Module-SIS solution remain separate
obligations.
