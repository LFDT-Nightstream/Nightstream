# Protocol decisions

Use [SPEC.md](../../SPEC.md) for the current protocol and [TRUST.md](../../TRUST.md) for its assumptions. These records explain why the design changed. "Implemented" identifies work without a recorded acceptance. A replacement can apply to only part of a record.

Find a decision on [folding](#folding-and-recursion), [parameters](#parameters-setup-and-transcript), [integration](#proofs-and-integration) or [earlier designs](#earlier-designs-and-deferred-alternatives).

## Research background

| Paper | What Nightstream uses |
| --- | --- |
| [ProtogaLattice](https://eprint.iacr.org/2026/1317), Balbás, Nitulescu and Plançon | The folding scheme: one sum-check per step, then an algebraic fold |
| [Cyclo](https://eprint.iacr.org/2026/359), Garreta, Lipmaa, Luhaäär and Osadnik | The encoding of field constraints in the ring, the CCS linearization, and the fold's challenge |
| [HyperNova](https://eprint.iacr.org/2023/573), Kothapalli and Setty | CCS and the IVC construction around the fold |
| [Nebula](https://eprint.iacr.org/2024/1605), Arun and Setty | The memory access model adapted in [DR-038](DR-038-incremental-memory.md) |
| [Akita](https://eprint.iacr.org/2026/1983), Dao et al. | The polynomial commitment scheme behind the compressed final proof |

The security proofs also use Attema, Fehr and Klooß's knowledge soundness from special soundness, Cramer and Kohl's [compressed Σ-protocols for lattices](https://eprint.iacr.org/2021/307), and Chiesa and Orrù's [Fiat-Shamir transformation from duplex sponges](https://eprint.iacr.org/2025/536).

[Paper errata](../errata.md) document discrepancies in ProtogaLattice. [Rust design decisions](../../crates/DESIGN.md) cover the implementation.

## Decision history

Dates and measurements refer to the configuration at the time. Some sources cite old phases, unit numbers or measurements. In a checkout with history, substitute the relevant filename in `git show 0dcf2d5c:paper/decisions/<filename>`. For example, to follow a citation to DR-018 phase 4c-iii, run `git show 0dcf2d5c:paper/decisions/DR-018-recursive-verifier.md`.

### Folding and recursion

| Record | Subject | Status | Scope |
|---|---|---|---|
| [DR-001](DR-001-homogenized-fold.md) | The fold uses a homogenizing slack instead of fixing y_0 to 1 | Accepted |  |
| [DR-002](DR-002-v1-scope.md) | What v1 implements, and what Lean proves before Rust | Accepted | DR-027 restored the 64-step cap. |
| [DR-003](DR-003-range-proof-embedding.md) | Π_NC's output as an R_q constraint, through the Neo embedding | Accepted |  |
| [DR-006](DR-006-range-proof-ttrp.md) | v1 keeps Π_NC and does not adopt TTRP | Accepted | DR-015 adopts option C. Option B stays deferred. |
| [DR-010](DR-010-field-circuits-ccs-linearization.md) | F_q circuits through Cyclo's linearization (Π_CCS) | Accepted | See DR-015 and DR-030. |
| [DR-014](DR-014-public-state-linked-runs.md) | Public state, linked runs and a run verifier | Accepted | DR-018 removes the run package and verifier. |
| [DR-015](DR-015-merged-sumcheck.md) | One sum-check for Π_CCS, Π_NC and the accumulator's claims | Accepted |  |
| [DR-018](DR-018-recursive-verifier.md) | A recursive verifier, HyperNova style, proved in Lean first | Accepted | See DR-032 for the current row. |
| [DR-027](DR-027-stacked-claims.md) | Stacked claims, one claim per instance after the merged sum-check | Implemented | DR-030 moves the step to the lane cube. |
| [DR-030](DR-030-hybrid-encoding.md) | The hybrid witness encoding, one CCS row a lane | Accepted | DR-033 sets the layout and size. |
| [DR-035](DR-035-compact-lane.md) | Compact lane accumulator, version 2 of the lane protocol | Implemented | Alongside version 1. |

### Parameters, setup and transcript

| Record | Subject | Status | Scope |
|---|---|---|---|
| [DR-011](DR-011-setup-key-derivation.md) | The commitment key from a seed, and the public-parameter digest | Accepted |  |
| [DR-013](DR-013-fiat-shamir-assumption.md) | The Fiat–Shamir assumption for v1's non-interactive step | Accepted |  |
| [DR-022](DR-022-field-ring.md) | The field 2^64 − 59 and the ring X^64 + 1 | Accepted | DR-030 sets the rank. |
| [DR-023](DR-023-challenge-decoder.md) | SuperNeo's challenge decoder | Accepted |  |
| [DR-025](DR-025-shared-poseidon2.md) | The Poseidon2 rule shared with SuperNeo | Accepted | DR-026 replaces the cubic instance. |
| [DR-026](DR-026-poseidon2-x7.md) | SuperNeo's Poseidon2 instance, `x^7` at 8 + 22 | Accepted |  |
| [DR-032](DR-032-superneo-gate.md) | SuperNeo's row `a·b − c + s⁷` | Accepted |  |
| [DR-033](DR-033-superneo-configuration.md) | v1's configuration against SuperNeo's | Accepted |  |

### Proofs and integration

| Record | Subject | Status | Scope |
|---|---|---|---|
| [DR-017](DR-017-wire-formats.md) | The wire formats | Proposed | Omits kinds 11 through 17. |
| [DR-028](DR-028-akita-compression.md) | Compressing the final proof with Akita | Accepted | See DR-034 for one-step runs. |
| [DR-029](DR-029-starstream-prover.md) | Starstream on ProtogaLattice's prover | Proposed | DR-037 replaces segmented memory. |
| [DR-034](DR-034-direct-fresh-compression.md) | Direct-assignment compression when every run has one step | Implemented |  |
| [DR-038](DR-038-incremental-memory.md) | Fold computation and memory together | Decided | DR-041 retains the memory check with committed boundaries. |
| [DR-039](DR-039-starstream-change.md) | Spend Starstream change in three consecutive IVC steps | Retired | DR-041 replaces the transaction-specific history. |
| [DR-040](DR-040-committed-boundary.md) | Open a DR-038 boundary without sending RAM | Implemented | DR-041 uses the committed boundary internally. |
| [DR-041](DR-041-ordered-executions.md) | Prove ordered executions of one or more circuits | Implemented | Whole and segmented executions share the public lifecycle. |
| [DR-056](DR-056-local-proof-replay.md) | Build W24 locally and retire DR-037 | Implemented | DR-041 remains active. A pinned Nightstream revision preserves the historical proofs. |

### Earlier designs and deferred alternatives

| Record | Subject | Status | Scope |
|---|---|---|---|
| [DR-004](DR-004-boot-composition.md) | A range proof on PGL-Boot's digits, so that extraction composes across boots | Superseded | No boot in v1. |
| [DR-005](DR-005-boot-basis-messages.md) | PGL-Boot's quotient part sent in a basis | Deferred | Only if the boot returns. |
| [DR-007](DR-007-fiat-shamir-transcript.md) | v1's Fiat–Shamir transcript | Partly superseded | See DR-008 for framing and sampling. |
| [DR-008](DR-008-recursion-transcript.md) | A transcript for the recursive verifier, Poseidon2 over F_q | Accepted | See DR-026 for the hash and DR-023 for the decoder. |
| [DR-009](DR-009-field-circuits-golden-vector.md) | F_q circuits in v1, and a Poseidon2 golden vector from Lean | Proposed. Golden vector implemented. | DR-010 replaces the encoding. |
| [DR-012](DR-012-goldilocks-ring.md) | Goldilocks with the ring F_q[X]/(Φ_43) | Superseded | DR-022 replaces the field and ring. |
| [DR-019](DR-019-cubic-rows.md) | The row `a·b·b = c` replaces R1CS | Accepted | DR-032 replaces the row. |
| [DR-020](DR-020-refresh.md) | A refresh fold lifts the 64-fold cap | Superseded | DR-027 removes refresh. |
| [DR-024](DR-024-refresh-children.md) | 14 refresh children, shared with SuperNeo | Superseded | DR-027 removes refresh. |
| [DR-031](DR-031-kappa-16.md) | Module-SIS rank κ = 16 | Accepted | DR-030 replaces the rank. |
| [DR-037](DR-037-whole-run-memory.md) | Whole-run memory check without segments | Superseded | DR-038 replaced the Rust code. DR-056 preserves the Lean results in a frozen replay. |

DR-016, DR-021 and DR-036 refer to unmerged proposals for Rust extraction, WHIR compression and RV64 memory. Their numbers remain reserved.
