# DR-034: Direct-assignment fresh-only compression

The Rust path is implemented for direct-eligible v1 layouts. Concrete opening knowledge for the shipped Akita verifier remains an open obligation.

## Context

The 512-row Small `authorized_amount.create()` has three one-step runs, for the coordinator, UTXO and interleaving. The ledger registers their circuits and binds their public endpoints. They share one witness commitment and one opening. The earlier Medium configuration split the two WASM runs into four pieces.

## Decision

When every run in a joint compressed proof has one step and `LaneSetup::is_direct_fresh()` holds (`b = 2`, private column widths in `{0, 1, 41}`, and every private CCS cell mapped to a column with positive width):

1. **Omit fresh Ajtai commitments on the wire.** Wire kinds 16 and 17 select direct proofs. The version byte identifies the lane protocol. Kind 15 retains the original decoder and verifier, including for one-step proofs already held by the ledger. For a 1-step run, `LaneIVC.scheme` defines the output projection to read only the public state and never the Ajtai commitment. For a direct layout, take a satisfying assignment `z` with constant column one, public columns agreeing with the registered state, zeroes in unused private columns of width zero, and ternary values in private columns of width one. Setting `w = encodeLaneC z` and `u = (A w, state)` satisfies `FreshOK` directly (`DirectFresh.freshOK_of_direct`).
2. **Commit private field assignments directly into chunk-packed `W`.** Each run's private `Fq` entries are packed into contiguous `2^chunk_vars`-aligned chunks (`chunk_vars <= 15`) inside `W` alone (`W = 24`, 16.77M cells for the three Small runs). No key opening, `V` table, or lookup tables are needed.
3. **Batched direct-assignment fresh sum-check with boolean-row exclusion.** Runs sharing `(rounds, degree)` are batched by powers of `β` into one sum-check. For a fixed witness table satisfying the `BatchedFreshTruth` hypotheses, if the path avoids the bad sets and the accepted terminal evaluation agrees with the evaluation computed from that table, the uncovered-lane and CCS residuals vanish on the Boolean cube (`DirectFresh.batchedFreshGame_avoids`). Width-1 columns already constrained by a CCS boolean row `z_c (z_c − 1) = 0` satisfy `z_c (z_c² − 1) = 0` (`DirectFresh.bool_row_nc`) and are excluded from `DirectProfile.isLane`. Width-41 columns cover all of `F_q` for `q = 2^64 − 59` (`abs_centre_le_balReach41`).
4. **Degree-2 scalar main sum-check and single-group Akita opening.** The scalar named values (`z_lane~(ρ_fresh)` when uncovered lane spans exist, plus `(M_l z)~(ρ_fresh)` for each matrix) are batched by `(ω, μ)` and reduced via one degree-2 sum-check `∑_x W(x) G(x) = claimed` (`DirectFresh.scalarMainGame`) to a single-group Akita opening of `W` alone using deterministic schedules (`crates/protogalattice/artifacts/key20_fresh.aks` and `crates/protogalattice/artifacts/key30_fresh.aks`).
5. **Transmit the fresh quotient tail and two main coefficients (kind 17).** At fresh coordinate `a`, write the existing round polynomial as `p(X) = ((1 − a) + (2a − 1)X) h(X)`, with the previously bound equality factors included in `h`. For incoming Boolean sum `s = p(0) + p(1)`, the verifier recovers `h₀ = s − a Σᵢ₌₁ᵈ⁻¹ hᵢ`. Multiplying by the linear factor restores the full degree-at-most-`d` round before the Fiat–Shamir draw. This formula also applies at `a = 0, 1, 1/2` and when a previous equality factor vanishes. In the main sum-check, transmit `c₀, c₂` and recover `c₁ = s − 2c₀ − c₂`. For a direct batch whose equality-point prefix has the same length as the bound challenge prefix, `DirectBatch.equalityFactor_dvd_rounds` proves that the current factor divides the modeled round. Over a field, given the Boolean-sum identity, `Compression.Lib.factoredRound_restore` proves equality with the original polynomial. `Compression.Lib.factoredRound_degree` bounds the degree by the encoded tail length plus one. The original transcript schedule, degree bounds, terminal checks and Akita opening apply to the reconstructed polynomials. Kind 16 carries the full polynomials for both sum-checks. [Equality factorization, Section 1.1](https://eprint.iacr.org/2024/1210.pdf#page=3)

## Create transaction

The [create verifier](../../formal/akita296/W24CreateVerifier.lean) takes
a trusted statement per registry entry. It specializes
[the Rust transaction checks](../../crates/pgl-starstream/src/transaction.rs) to
the no-input transaction with one output, packed UTXO 1 and packed
coordinator 2. The public endpoints use the pinned Small or Medium WASM
column order and the interleaving column order. The verifier reads all
three roots from those states. It recomputes the commitment from the two
WASM roots and the statement and compares it with the interleaving IO.

[`create_small_ten` and `create_linked_ten`](../../formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
require both the application check and the original kind-17 verifier.
For the [same primitive bounds and ideal oracles](../../TRUST.md#starstream-create),
the probability of accepting without recovering the create from the original
Akita opening is below 2⁻¹⁰. The application check changes no proof bytes.

## Security

### Original three-run W24 registration

The [Milestone 1 theorems](../../formal/akita296/README.md#milestone-1) cover
the W24 opening and one registered Small or Medium create in the classical
random oracle model. Each single submission has a 65,535-charge producer
ledger. The old 1,023-query ceiling fell below the work-price sum of 6,856
for the 493 nonce searches. [The query check](../../formal/akita296/W24OracleExtension.lean)
allows nine times that sum, 75 application draws and two digests. This
changes the experiment and its reduction bounds. The wire format stays
the same.

The ideal challenge key binds each work nonce together with the prefix and
the concrete state before each squeeze. The two terminal digest inputs use
an independent oracle. The [registration and primitive hypotheses](../../TRUST.md#registered-w24-create)
give a joint probability below 2⁻¹⁰ of acceptance and failed extraction
for the same submission. This bound includes the finite retry, timeout,
sampling and digest losses.

The registered Small model has two batches. The two WASM runs share 22 rounds of degree 8. Interleaving takes 21 rounds of degree 8. All three runs supply five named values. The 512-row WASM registration uses a common witness with 24 variables. `ThreeRunCreate.registered_ideal_sound` bounds the restored ideal failure probability by `queries × 32 / |Fq²|` for a registered layout, supported rows, bounded degree and aligned public endpoints.

`ThreeRunCreate.registered_checkpoint_bound` adds the probabilities of an accepted extraction miss and of a returned break. It requires a coupling to the real prover that fixes the same witness table before the fresh challenges and preserves the original query budget. Instantiating the returned break as a Module-SIS solution and establishing this coupling for the native verifier are separate obligations. The earlier five-piece Medium calculation is the per-draw bound in `DirectFresh.directV1_density_lt`.

`CompactLane.Direct.ThreeRun.registered_checkpoint_bound` gives the same bound for three registered runs of the compact circuit. Its hypotheses include the compact circuit fit, packed column bounds, row support, degree bound and the real-prover checkpoint coupling. It retains the `queries × 32 / |Fq²|` term. [Compact registered profile](../../formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactRegistered.lean)

[AkitaSmall.short_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean) uses the original kind-17 Small proof. The verifier constructs its challenge addresses from the bytes and earlier replies. [The recording proof](../../formal/akita296/W24ShortReads.lean) uses a separate ideal terminal digest oracle to find the two inputs needed by the extractor. The [trust boundary](../../TRUST.md#w24-direct-assignment-compression) lists the conditional loss and fixed-setup assumptions.

[AkitaSmall.ideal_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean) instantiates the Small application and extraction for an independent full-prefix oracle. It uses the pinned W24 setup and a ledger below 1,024 work units. The [primitive hypotheses](../../TRUST.md#w24-direct-assignment-compression) bound acceptance with missed recovery by 189/2¹⁸.

[AkitaSmall.linked_packet_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean) covers the original five-piece proof bytes under the same assumptions for the linked reductions. [The verifier](../../formal/akita296/W24LinkedVerifier.lean) checks the registered inputs and replays the application and Akita queries together. Recovery must open the original commitment and supply witnesses for all five pieces.

[AkitaSmall.linked_ten](../../formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean) covers a typed five-piece statement. The first batch has 23 rounds. Grouping its consecutive γ and β draws keeps the prefix at 75 challenge addresses. [The paired draw proof](../../formal/akita296/W24BatchPair.lean) counts bad β choices separately for each γ. The [linked profile](../../formal/akita296/W24PieceProfileFixture.lean) fits four Medium WASM pieces and one interleaving piece in the 512 chunks of a single W24 opening.

[Three-run bound](../../formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/Rows.lean) · [Opening assumption](../../formal/ProtogaLattice/Implementation/Compression/Game/CheckpointOpening.lean)

### Six-lane whole-run registration

The DR-037 Small fixture compresses six one-step lanes. Each memory run, for the coordinator, UTXO and interleaving, has a step lane and a close lane. On the compact circuit Rust groups the lanes into three batches by rounds and degree. The two WASM step lanes share 22 rounds. The two WASM close lanes and the interleaving step lane share 21 rounds. The interleaving close lane takes 20 rounds. Every batch has degree 8, so the batches cost 32, 32 and 29 draws. The step lanes supply five named values and the close lanes four. The six lanes' direct columns fill 278 chunks of `2^15` cells in a common witness with 24 variables.

`CompactLane.Direct.smallCreate` records this layout. Lean checks that each batch costs at most 32 draws and that each lane's chunks end within the table. `crates/protogalattice/src/tests/compress.rs` checks Rust's chunk placement and the three close lanes' setups against it. The step lanes' numbers and the grouping of all six lanes were measured on one live Small create. No committed test reads them. The step circuits need Starstream's WASM and interleaving circuits, and Rust's layout is private to `protogalattice`.

`WholeRun.registered_ideal_sound` bounds the restored ideal failure probability by `queries × 32 / |Fq²|`. It holds for a registered layout of at most 32 draws a batch, supported rows, bounded degree and aligned public endpoints. `WholeRun.registered_checkpoint_bound` adds the probabilities of an accepted extraction miss and of a returned break. It requires a coupling to the real prover that fixes the same witness table before the fresh challenges and preserves the original query budget. Instantiating the returned break as a Module-SIS solution and establishing this coupling for the native verifier are separate obligations. The earlier five-piece Medium calculation is the per-draw bound in `DirectFresh.directV1_density_lt`.

`CompactLane.Direct.registered_checkpoint_bound` gives the same bound for the six registered lanes of the compact circuit. Its hypotheses include the compact circuit fit, packed column bounds, row support, degree bound and the real-prover checkpoint coupling. It retains the `queries × 32 / |Fq²|` term. `CompactLane.Direct.smallCreate_checkpoint_bound` gives it at the Small create's layout. Rust's own check, `layout::batched_fresh_bits` against `2^−120`, accepts a batch of up to 256 draws. A layout of another create can therefore exceed 32 draws and fall outside both bounds. [Compact registered profile](../../formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactRegistered.lean)

[Six-lane bound](../../formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/RunFrame.lean) · [Opening assumption](../../formal/ProtogaLattice/Implementation/Compression/Game/CheckpointOpening.lean)
