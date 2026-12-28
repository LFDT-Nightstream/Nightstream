# DR-047. Derive the Whiteout setup and stage weights for registered create

**Proposed on 2026-12-27. Experimental Lean result.** This amends [DR-046](DR-046-whiteout-binding.md) for Starstream create with the direct dense 256 profile, cut 2 and local scans. The source reference is Akita `5658dae258a29b1d407a54559b15ae7ae068dc04` with the experiment's `dense-2-256.json`.

## Decision

Derive the maps and all twelve weights from a single setup and the public execution. Keep the response bounds and the PCS contract explicit. The earlier [Profile](../../formal/tests/Whiteout/BindingPrefix.lean#L66) could supply its own weights and required [SharedKey](../../formal/tests/Whiteout/BindingPrefix.lean#L193). The specialized [verify](../../formal/tests/Whiteout/SetupExecution.lean#L90) takes a page budget, bounds policy, PCS, registered execution, create shape and packet bytes. It fails if setup loading fails.

[registered_packet](../../formal/tests/Whiteout/SetupExecution.lean#L101) starts from acceptance by that verifier. It gives a successful load, the actual channel replay, the bound public prefix, all three stage equations and both linear map identities. The five opening claims still require [Reliable](../../formal/tests/Whiteout/BindingPCS.lean#L356) at the resulting point and tag. No premise supplies a matrix, stage weight or proof of shared setup.

## One table

The coefficient count is 5 × 1,281 × 256. Each rectangle starts at its specified offset in the same field stream, even when the ring dimension changes. Concatenating separate streams per role would change the verifier.

- [seed_eq](../../formal/tests/Whiteout/SetupPages.lean#L138), [masked_seed](../../formal/tests/Whiteout/SetupPages.lean#L184) and [sigma_seed](../../formal/tests/Whiteout/SetupPages.lean#L204) identify the fixed seed with the seed in the descriptor digest and sigma transcript. [input_eq](../../formal/tests/Whiteout/SetupPages.lean#L142) fixes the six framed fields for each of 401 pages. [candidate_byte](../../formal/tests/Whiteout/SetupPages.lean#L158) identifies each byte of the little-endian candidate with the corresponding SHAKE256 output byte in the Lean model.
- [load_get](../../formal/tests/Whiteout/SetupPages.lean#L126) gives every address of a successful load. Each page accepts words below the field modulus in order. The last page contributes 1,280 words. [load_none_iff](../../formal/tests/Whiteout/SetupPages.lean#L68) characterizes budget exhaustion. [load_mono](../../formal/tests/Whiteout/SetupPages.lean#L90) and [unique_table](../../formal/tests/Whiteout/SetupProfile.lean#L71) show that more budget preserves success and every successful table is identical. [stream_get](../../formal/tests/Whiteout/SetupProfile.lean#L78) identifies the canonical residue at each live address.
- [z_eq](../../formal/tests/Whiteout/SetupZ.lean#L288) proves the response and blind contribution for every input when the matrix and blind maps are the stated maps. It includes negacyclic carries, the outer gadget cancellation and the two blind rows. [realizes_aux](../../formal/tests/Whiteout/SetupAux.lean#L187) does the same for arbitrary auxiliary values with the specified commitment and six compression maps.
- [concrete](../../formal/tests/Whiteout/SetupProfile.lean#L91) installs those maps. [realizes](../../formal/tests/Whiteout/SetupProfile.lean#L95) and [shared](../../formal/tests/Whiteout/SetupProfile.lean#L102) discharge both fields of the earlier setup condition for every loaded table, policy and started replay.

The setup algorithm follows Akita `akita-types/src/proof/setup.rs` and `setup/range.rs`. The map layouts follow `akita-zk-common/src/completion/matrix.rs`, `sigma/residual.rs`, `sigma/first_message.rs` and `pad_commit/compression.rs`.

## Stage inputs and weights

| Layer | Incoming commitment and point | Ambient and subring dimensions | Blocks | Scalar row | Current point length |
| --- | --- | --- | ---: | ---: | ---: |
| Root | Registered witness group and 22 application coordinates | 1,024 and 128 | 64 | 11 | 23 |
| Middle | Root child and root evaluation point | 1,024 and 128 | 20 | 9 | 21 |
| Cut | Middle child and middle evaluation point | 128 and 64 | 26 | 14 | 20 |

[geometry](../../formal/tests/Whiteout/SetupLayout.lean#L77) and [packing_size](../../formal/tests/Whiteout/SetupPacking.lean#L25) check the pinned dimensions, row indices, point lengths and matrix spans. [shells](../../formal/tests/Whiteout/SetupLayout.lean#L112) and [supports_iff](../../formal/tests/Whiteout/SetupLayout.lean#L103) specify the exact tape length and signed sparse candidate at each lane. The middle layer uses 20 candidates of 129 bits in 328 bytes. The last 44 bits lie outside the candidates. The cut uses magnitude-two positions in the complement of the unit positions. Only the ambient relation scales positions by the embedding stride.

Write $e_j$ for the low-bit-first equality selector at row $j$ on the four relation challenges, $s$ for the scalar row, and $x,y$ for the range and evaluation points. The four fields of [physical](../../formal/tests/Whiteout/SetupWeights.lean#L75) are the following.

| Field | Definition |
| --- | --- |
| Parent | $e_s$ |
| Packed | $e_{s-2} P(\alpha) + e_{s-1} O(\alpha)$, with incoming and opening coefficients in ascending order. [atAlpha_eq](../../formal/tests/Whiteout/SetupWeights.lean#L62) proves the Horner identity. |
| Binary | The batch draw times the full equality evaluation plus the binary draw times the sum of $eq(x,i)eq(y,i)$ over the two compression intervals. |
| Linear | The multilinear extension at $y$ of the sum of the direct relation, coefficient packing and compression tables. This profile has no trace or physical L2 term. |

[direct_eq](../../formal/tests/Whiteout/SetupRelation.lean#L79), [packing_eq](../../formal/tests/Whiteout/SetupPacking.lean#L75) and [compression_eq](../../formal/tests/Whiteout/SetupPacking.lean#L98) prove the factored calculations equal those table evaluations when the low coordinates fit. [evaluate_eq](../../formal/tests/Whiteout/SetupWeights.lean#L88) proves the four-field equality for arbitrary layer inputs of the registered arity. [derive_iff](../../formal/tests/Whiteout/SetupChain.lean#L42) covers both directions of the three-stage computation. [lowered](../../formal/tests/Whiteout/SetupProfile.lean#L112) identifies the resulting stages in the actual bound prefix.

The stage formulas follow `akita-challenges/src/sampler/stream.rs`, `akita-params/src/witness.rs`, `akita-verifier/src/stages/stage2.rs`, `relation/evaluation.rs`, `coefficient_packing_relation/compact.rs` and the setup contribution plans under `akita-types/src/setup_contribution/plan`.

## What remains conditional

[registered_three](../../formal/tests/Whiteout/SetupExecution.lean#L135) uses three checked responses for one addressed prefix. It proves the setups agree and specializes the previous recovery result. It requires [Admissible](../../formal/tests/Whiteout/SetupExecution.lean#L122) for the response norm and radius, [GoodRun](../../formal/tests/Whiteout/BindingResponse.lean#L87) on each branch, private lanes, no binding conflict and the existing recovery conditions. It does not produce three responses from a single packet. The earlier probabilistic forking result has its own hypotheses.

The kernel checks equations about a manual translation of the pinned algorithms. The correspondence of that translation to Rust source, the implementations of the primitives, native execution and compilation remain outside the kernel. The result does not cover other profiles or prove whole-packet privacy, unconditional soundness or prover completeness. No production verifier, wire format or public API changes.

## Checks

The public verifier replay used 16 saved creates. The Lean page loader matched all 1,639,680 native words at a budget of 4,096 candidates per page. Zero budget failed and the comparison detected an altered last word. The positive budget result is executable evidence. The kernel theorem quantifies over successful loads.

Lean computed the 192 weights across 48 layers and compared them with Rust observations, then checked the masked claims and reconstructed 241-field records. A separate check compared 30 intermediate results on one create. The independent Python checker replayed the transcript and sparse rows and detected 868 deliberate changes. For the linear term that checker sums native partials. Lean evaluates the summands. These checks use saved transactions and measure no prover performance.
