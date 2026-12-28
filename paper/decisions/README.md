# Decision records

Each record states one protocol decision and its reasons. A record is dated: its numbers and names are those of its date unless a later amendment in it says otherwise. When you add or amend a record, update its row here. For v1 as it is now, read [SPEC.md](../../SPEC.md). Rust implementation decisions are in [crates/DESIGN.md](../../crates/DESIGN.md).

The status column gives what each record states. "No acceptance recorded" means that the code implements the record and that no word of the owner's on it is written there. The last column names the records that supersede or amend it.

| Record | Subject | Status | Superseded or amended by |
|---|---|---|---|
| [DR-001](DR-001-homogenized-fold.md) | The fold uses a homogenizing slack instead of fixing y_0 to 1 | Accepted 2026-10-21 | Amended by DR-015 |
| [DR-002](DR-002-v1-scope.md) | What v1 implements, and what Lean proves before Rust | Accepted 2026-10-21 | Amended by DR-014, 015, 018, 020, 022, 024, 026 and 027. DR-027 reverses DR-020's lift of the 64-step cap |
| [DR-003](DR-003-range-proof-embedding.md) | Π_NC's output as an R_q constraint, through the Neo embedding | Accepted 2026-10-21 | Amended by DR-012, 015 and 022 |
| [DR-004](DR-004-boot-composition.md) | A range proof on PGL-Boot's digits, so that extraction composes across boots | Superseded | DR-020 supersedes it. v1 has no boot |
| [DR-005](DR-005-boot-basis-messages.md) | PGL-Boot's quotient part sent in a basis | Deferred 2026-10-21 | Amended by DR-022 and 026. Applies only if the boot returns |
| [DR-006](DR-006-range-proof-ttrp.md) | v1 keeps Π_NC and does not adopt TTRP | Accepted 2026-10-21 | DR-015 adopts its option (C) in merged form. Option (B) stays deferred. Amended by DR-015, 022, 023 and 026 |
| [DR-007](DR-007-fiat-shamir-transcript.md) | v1's Fiat–Shamir transcript | Accepted 2026-10-21, superseded in part | DR-008 replaces its hash, framing and samplers. Amended by DR-010, 012, 014, 015, 018, 022, 026 and 027 |
| [DR-008](DR-008-recursion-transcript.md) | A transcript for the recursive verifier, Poseidon2 over F_q | Accepted 2026-10-21 | Amended by DR-010, 012, 014, 015, 018, 020 and 022 to 027. DR-026 sets the current Poseidon2 instance, DR-023 the challenge decoder |
| [DR-009](DR-009-field-circuits-golden-vector.md) | F_q circuits in v1, and a Poseidon2 golden vector from Lean | Proposed 2026-10-21. The golden vector is implemented | DR-010 supersedes its encoding, items 1 to 3. Amended by DR-012, 014, 015, 022, 025 and 026 |
| [DR-010](DR-010-field-circuits-ccs-linearization.md) | F_q circuits through Cyclo's linearization (Π_CCS) | Accepted 2026-10-21 | DR-015 replaces items 3 to 5 and DR-030 replaces item 2. Amended by DR-012, 014, 015, 022, 023, 026 and 030 |
| [DR-011](DR-011-setup-key-derivation.md) | The commitment key from a seed, and the public-parameter digest | Accepted 2026-10-24 | Amended by DR-012, 014, 022 and 026 |
| [DR-012](DR-012-goldilocks-ring.md) | Goldilocks with the ring F_q[X]/(Φ_43) | Superseded | DR-022 supersedes the field and the ring. The 120-bit target and the Module-SIS convention stay |
| [DR-013](DR-013-fiat-shamir-assumption.md) | The Fiat–Shamir assumption for v1's non-interactive step | Accepted 2026-10-24 | Amended by DR-015, 018, 022, 023 and 026 |
| [DR-014](DR-014-public-state-linked-runs.md) | Public state, linked runs and a run verifier | Accepted 2026-10-27 | DR-018 deletes the run package and the run verifier. Amended by DR-015, 018, 022, 025 and 026 |
| [DR-015](DR-015-merged-sumcheck.md) | One sum-check for Π_CCS, Π_NC and the accumulator's claims | Accepted 2026-10-28 | Amended by DR-022, 023, 026, 027 and 030 |
| [DR-017](DR-017-wire-formats.md) | The wire formats | Proposed 2026-10-31, not accepted | Amended by DR-018, 020 and 022 to 028. It does not cover wire kinds 11 to 17 |
| [DR-018](DR-018-recursive-verifier.md) | A recursive verifier, HyperNova style, proved in Lean first | Accepted 2026-11-01 | DR-019 supersedes item 4, the R1CS row. Amended by DR-020 and 022 to 028 |
| [DR-019](DR-019-cubic-rows.md) | The row `a·b·b = c` replaces R1CS | Accepted 2026-11-10 | DR-032 supersedes decision 1, the row. Amended by DR-022, 025, 026 and 032 |
| [DR-020](DR-020-refresh.md) | A refresh fold lifts the 64-fold cap | Superseded | DR-027 supersedes it for v1, which has no refresh |
| [DR-022](DR-022-field-ring.md) | The field 2^64 − 59 and the ring X^64 + 1 | Accepted 2026-11-13 | DR-030 sets the current rank κ = 17. Amended by DR-024 to 028 and 031 |
| [DR-023](DR-023-challenge-decoder.md) | SuperNeo's challenge decoder | Accepted 2026-11-13 | Amended by DR-024, 025 and 026 |
| [DR-024](DR-024-refresh-children.md) | 14 refresh children, shared with SuperNeo | Superseded | DR-027 supersedes it for v1, which has no refresh |
| [DR-025](DR-025-shared-poseidon2.md) | The Poseidon2 rule shared with SuperNeo | Accepted 2026-11-14 | DR-026 replaces its `x^3` instance |
| [DR-026](DR-026-poseidon2-x7.md) | SuperNeo's Poseidon2 instance, `x^7` at 8 + 22 | Accepted 2026-11-14 | Amended by DR-027, 028 and 032 |
| [DR-027](DR-027-stacked-claims.md) | Stacked claims, one claim per instance after the merged sum-check | Proposed 2026-11-17, implemented 2026-11-18 | Amended by DR-028, 030 and 031. DR-030 moves its step to the lane cube |
| [DR-028](DR-028-akita-compression.md) | Compressing the final proof with Akita | Accepted 2026-11-18 | Amended by DR-030, 031 and 033. DR-034 adds a direct proof for one-step runs |
| [DR-029](DR-029-starstream-prover.md) | Starstream on ProtogaLattice's prover | Proposed 2026-11-19 | Amended by DR-030 and 033. DR-037 replaces its segmented memory check |
| [DR-030](DR-030-hybrid-encoding.md) | The hybrid witness encoding, one CCS row a lane | Accepted 2026-11-21 | DR-033 changes the layout of field values and sets v1's size to 2^19 ring elements |
| [DR-031](DR-031-kappa-16.md) | Module-SIS rank κ = 16 | Accepted 2026-11-20 | DR-030 replaces the rank with κ = 17. Amended by DR-030 and 033 |
| [DR-032](DR-032-superneo-gate.md) | SuperNeo's row `a·b − c + s⁷` | Accepted 2026-11-23 |  |
| [DR-033](DR-033-superneo-configuration.md) | v1's configuration against SuperNeo's | Accepted 2026-11-23 | DR-037 keeps item 2's three challenge copies in its whole-run check |
| [DR-034](DR-034-direct-fresh-compression.md) | Direct-assignment compression when every run has one step | Implemented. No acceptance recorded |  |
| [DR-035](DR-035-compact-lane.md) | Compact lane accumulator, version 2 of the lane protocol | Implemented beside version 1. No acceptance recorded |  |
| [DR-037](DR-037-whole-run-memory.md) | Whole-run memory check without segments | Accepted 2026-12-06 | DR-038 replaces it in Rust. The Lean theorems stay |
| [DR-038](DR-038-incremental-memory.md) | Fold computation and memory together | Decided 2026-12-11 | DR-040 changes the boundary digest for independent runs |
| [DR-039](DR-039-starstream-change.md) | Spend Starstream change in three consecutive IVC steps | Implemented 2026-12-13. No acceptance recorded |  |
| [DR-040](DR-040-committed-boundary.md) | Open a DR-038 boundary without sending RAM | Implemented 2026-12-14. No acceptance recorded |  |
| [DR-041](DR-041-whiteout-create.md) | Check Whiteout on one Starstream create | Proposed 2026-12-27. Internal experiment only. | Amended by DR-042 |
| [DR-042](DR-042-whiteout-fork.md) | Obtain three Whiteout responses from a prover that emits one packet | Proposed 2026-12-27. Experimental Lean result. | Amended by DR-043 |
| [DR-043](DR-043-whiteout-native.md) | Relate the native Whiteout response to a registered create | Proposed 2026-12-27. Conditional Lean result. | Amended by DR-044 |
| [DR-044](DR-044-whiteout-auth.md) | Derive the Whiteout response equations from the verifier rows | Proposed 2026-12-27. Conditional Lean result. | Amended by DR-045 |
| [DR-045](DR-045-whiteout-linear.md) | Check both Akita linear evaluations for create | Proposed 2026-12-27. Experimental Lean result. | Amended by DR-046 |
| [DR-046](DR-046-whiteout-binding.md) | Bind the Whiteout create transcript to the registered execution | Proposed 2026-12-27. Conditional Lean result. | Amended by DR-047 |
| [DR-047](DR-047-whiteout-setup.md) | Derive the Whiteout setup and stage weights for registered create | Proposed 2026-12-27. Experimental Lean result. | Amended by DR-048 |
| [DR-048](DR-048-whiteout-reliability.md) | Bound Whiteout responses and separate the two PCS claims | Proposed 2026-12-27. Experimental Lean result. | Amended by DR-049 |
| [DR-049](DR-049-whiteout-recursive.md) | Extract the weighted Whiteout opening from the recursive Akita verifier | Proposed 2026-12-28. Experimental Lean result. | |
| [DR-050](DR-050-whiteout-packet-privacy.md) | Simulate the inputs to Whiteout completion for direct create | Proposed 2026-12-28. Experimental Lean result. | |
| [DR-051](DR-051-whiteout-joint-laws.md) | Bound the joint salt images and selected Whiteout response | Proposed 2026-12-28. Experimental Lean result. | |
| [DR-052](DR-052-whiteout-coins.md) | Bound finite-word sampling and shared oracle searches in Whiteout | Proposed 2026-12-28. Experimental Lean result. | |
| [DR-053](DR-053-whiteout-stages.md) | Match Whiteout transport and the selected create query to Akita | Proposed 2026-12-28. Experimental Lean result. | |
| [DR-054](DR-054-whiteout-salted.md) | Derive the pad and quadratic corrections for every Whiteout create salt | Proposed 2026-12-28. Experimental Lean result. | |
| [DR-055](DR-055-whiteout-honest.md) | Derive all four reference conditions for successful Whiteout creates | Proposed 2026-12-28. Experimental Lean result. | |

Three numbers have no file here:

- DR-016 was proposed in pull request 8 of the former repository, for an Aeneas extraction of `pgl-arith` ([AUDIT.md](../../AUDIT.md), decision 6).
- DR-021 compressed the final proof with WHIR on a branch that was never merged. [DR-022](DR-022-field-ring.md) removed WHIR, and [DR-028](DR-028-akita-compression.md) replaces it.
- DR-036 is the number of two unmerged drafts on RV64 memory ([DR-038](DR-038-incremental-memory.md), at its end).
