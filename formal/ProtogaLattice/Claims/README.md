# Public protocol claims and their assumptions

| Claim family | Where to start |
| --- | --- |
| Fold | [Paper construction](Fold/Paper.lean) and [repaired fold](Fold/Repaired.lean) |
| Augmented step F′ | [General transition](FPrime/Transition.lean) and [v1 specialization](FPrime/V1.lean) |
| Recursive verifier | [Knowledge soundness](IVC/KnowledgeSoundness.lean) and [v1 completeness](IVC/Completeness.lean) |
| History extraction | [Terminal recovery](History/TerminalRecovery.lean), [checkpoint lookup](History/CheckpointLookup.lean) and [replay](History/Replay.lean) |
| Constraint system | [Encoding](CCS/Encoding.lean) and [linearization](CCS/Linearization.lean) |
| Nebula memory | [Memory argument](Nebula/Memory.lean) and [event binding](Nebula/EventBinding.lean) |
| Compiler and costs | [Compiler compatibility](Compiler/Compatibility.lean) and [resource bounds](Cost/Bounds.lean) |
| Compression | [Compressed history](Compression/History.lean) and [terminal cubic](Compression/TerminalCubic.lean) |
| Two-accumulator refresh, outside v1 | [Schedule](TwoAccumulator/Schedule.lean), [reader](TwoAccumulator/Reader.lean), [honest run](TwoAccumulator/LaneRun.lean), [reverse walk](TwoAccumulator/ReverseWalk.lean) and [coverage](TwoAccumulator/Coverage.lean) |
| Security | [Deployed verifier](Security/Deployed/Verifier.lean), [reductions](Security/Reductions/) and [open obligations](Security/Open/) |

## Kind-14 history extraction

Start with `HistoryExtraction.adaptive_ivc_from_submissions` in
[History/Extraction/Submission.lean](History/Extraction/Submission.lean). It takes the attacker's submitted
bytes and assumes a budgeted one-stage opening for each admitted attacker. It also
requires bounds on state-hash collisions, the reached accumulator event and seeded
Module-SIS. Establishing the one-stage opening for deployed v1 remains open.

For the equal-witness branch, read `ClearFile.equal_witness_full_replay` in
[History/ClearFile.lean](History/ClearFile.lean). Two fully checked files must share the key,
public statement and saved witness, with distinct decoded final challenges. Under those
hypotheses the witness opens the original running accumulator exactly when its weighted
row equals its carried target. A full fold opening also requires a satisfying fresh witness.

For the finite retry bound, see
`CheckpointScanComparison.finite_equal_witness_scan_rate`.
For a fixed key and producer under a uniform permutation, it bounds the joint probability
that the original run opens a zero-fresh packet below depth 64 and the scan returns no
binding report. The producer query bound plus the verification allowance must be below q⁵.
The retry counts and sampler slack are parameters. The transfer to deployed Poseidon2
and the full machine cost remain open.

`ClearFile.seeded_prefix_descent` lifts the remaining prefix loss through the reached
stages at a sampled seed. `ClearFile.seeded_verifier_target` identifies the replay and
primitive-report terms in the deployed false-file game. `HistoryExtraction.from_stage_openings`
and `HistoryExtraction.from_selected_chain` state the budgeted composition once the
one-stage contract holds.

## Extraction cost

`HistoryExtraction.fixed_root_mean` exposes the cost of passing from mean transitions on
all tapes to mean transitions for one input. For a positive cutoff T,
`HistoryExtraction.fixed_root_mean_tail` bounds the fraction of inputs with conditional mean
above T by the joint time budget divided by T. The concrete 100-bit target remains open.

`HistoryExtraction.terminal_report_loss` bounds failure to reach a valid terminal report for the
original accepted claim by the sum of the chain’s first-opening failure probabilities.
`RecursiveUpdate.from_clear_claim` charges the initial check and the subsequent updates
given a canonical input producer and admitted opening machines. The initial check uses a
finite lookup on up to 244888 bits. Its control cost matters for any concrete estimate.
`RecursiveUpdate.pending_fold` physically projects the selected setup and next fold on the original tape.

## Computational claims for v1

For the v1 computational claims, start with the table-free `RecursiveUpdate` theorems
(`RecursiveUpdate.adaptive_runtime`, `RecursiveUpdate.adaptive_expected_bounded`,
`RecursiveUpdate.adaptive_child_bounded`, `RecursiveUpdate.compact_adaptive_chain`,
`RecursiveUpdate.closure`), `Retry.interactive_fold_compact` for table-free public-coin
fold extraction drivers, `PrimitiveSecurity.compact_split_keyed_history` for split compact
extractor profiles, and `TerminalCubic.kind15_registered_fixed_transfer` for the registered
six-row verifier at the pinned v1 seed (`OpenSecurity.compressed_opening_transfer`).
The older table-based wrappers remain for reference with explicit limits.
`Security.canonical_forwarded_closure` charges at least 2^2,147,738,885 finite control.
`Security.adaptive_history_from_keyed_primitives` uses a 3^256 reporter table whose primitive
advantage floors are at least one (`PrimitiveSecurity.framed_history_budget_limit`).
`Security.kind15_history_transfer` takes an existential `PathEvidence` predicate and constructs a
fixed-seed strategy that ignores the ideal game and query budget. The one-step, Akita, query,
sponge, output-cutoff and deterministic transfer bounds likewise do not establish stage
admission. `CompressedHistory.compressed_history_of_admitted_transfer` requires the stage of the same
selected strategy to satisfy the fold-extraction hypothesis and the model to cover the
reference verifier’s accepted statements. The corresponding open targets are
`OpenSecurity.admitted_compressed_opening_transfer` and
`OpenSecurity.seeded_admitted_compressed_opening_transfer`.
`Security.interactive_fold` charges an exponential input-tape table to control.
`Security.recursive_span_update` restricts the fresh-witness lookup to the ring elements
occupied by the application’s DR-033 spans. The reference block’s key has 256,840,965 bits
(`Security.recursive_reference_key`). Finite control is still exponential.
`Security.recursive_coefficient_time` bounds a direct read of one fresh coefficient.
`Security.recursive_column_time` collects up to 41 digits of one column in one scan.
`Security.recursive_column_relation` proves that the decoded columns give the same relation inputs.
`Security.recursive_decoded_column_time` bounds the byte machine that reads the opening
and computes the selected column value modulo the v1 field.
`Security.recursive_decoded_column_bits` charges conversion from the successful opening’s bit tape and returns 64 field bits.
`Security.recursive_assignment_bits` reads all columns and identifies the emitted assignment with the one used by the v1 relation.
`Security.recursive_history_fields` computes the current state and application witness in their canonical stage encodings.
`Security.recursive_prior_fields` computes the bits of the encoded predecessor proof from 3,818 field words and the inherited decider witness.
`Security.recursive_counters` computes the three iteration encodings and the base-case bit from the same opening.
`Security.recursive_next_hash_input` computes the canonical input to the successor hash, including the new running accumulator.
`RecursiveUpdate.runtime` computes the complete next record on every canonical stage and opening.
`RecursiveUpdate.cost_by_width` identifies its common profile across setups of equal witness width.
`RecursiveUpdate.shared_machine` fixes the application before setup and takes its derived key as input.
`RecursiveUpdate.seeded_machine` derives that key from the setup seed within the machine budget.
`RecursiveUpdate.adaptive_key` reads the setup request for any fitting application.
`RecursiveUpdate.adaptive_hash_input` and `RecursiveUpdate.adaptive_predecessor` use the same readers across applications and seeds.
`RecursiveUpdate.adaptive_witness` and `RecursiveUpdate.adaptive_witness_fits` identify the witness bytes and bound their read extent.
`RecursiveUpdate.adaptive_span` bounds the machine time to decode one tagged slice.
`RecursiveUpdate.adaptive_runtime` computes the whole update from the setup request, stage and opening with one polynomial time bound.
`RecursiveUpdate.adaptive_expected` and `RecursiveUpdate.adaptive_child` charge that update using a
finite tape-count factor (`Fintype.card`). `RecursiveUpdate.adaptive_expected_bounded` and
`RecursiveUpdate.adaptive_child_bounded` replace that factor with a deterministic polynomial input-length bound.
`RecursiveUpdate.compact_adaptive_chain` iterates `RecursiveUpdate.adaptive_child_bounded` across `n`
recursive extraction stages without `Fintype.card` or `2^k` multipliers while preserving a deterministic
polynomial output-width bound. `RecursiveUpdate.compact_adaptive_chain_control` and
`RecursiveUpdate.compact_split_chain_reporter_control` give the exact finite control of that `n`-step
chain and of its primitive reporter inside `PrimitiveSecurity.compact_split_keyed_history`.
`Retry.interactive_fold_compact` eliminates the exponential lookup-table finite control from
`OpenSecurity.interactive_fold` for any compact TM2 driver family executing the sequential fold scan over
an admitted prover's replay machine, and achieves the proved 29,772-call experiment-averaged expected
runtime over public paths and extractor coins with extraction loss below `2^-119`.
`RecursiveUpdate.adaptive_record` assembles the successor given those bytes and the derived key.
`RecursiveUpdate.closure` uses that update in fixed-setup recursive extraction.
`PrimitiveSecurity.framed_history_recovery` charges the two reporter machines separately. Its
Poseidon2 assumption lets the primitive checker derive the tagged messages from two canonical
field records. On the existing finite-table reporter profile, the unkeyed assumption can only
give δ ≥ 1 (`PrimitiveSecurity.framed_hash_joint_floor`). `PrimitiveSecurity.framed_keyed_hash`
states the reduction when the first record must carry a key derived under the sampled seed.
`PrimitiveSecurity.keyed_hash_constant_reports` characterizes fixed-report success by the
fraction of seeds at which some fitting application derives the selected key.
`KeyOracle.deployed` interprets adaptive VCVio entry queries on the seed-derived DR-011 key.
`KeyOracle.msis_oracle_bits` counts the random bits in one oracle response for any fixed matrix.
`KeyOracle.msis_paper2` bounds the success of the oracle used by Paper 2, Theorem 10.2.
`KeyOracle.ideal` bounds the change in success probability between two lazy ideal oracles.
`PrimitiveSecurity.msis_coefficient_report` converts a winning seeded rank-17 report into a
nonzero integer coefficient vector with squared Euclidean norm at most 2⁷³.
`PrimitiveSecurity.msis_reduction_modulus` checks the modulus condition for C = 256. The uniform-matrix
oracle of Paper 2, Theorem 10.2, has a different input distribution.
`PrimitiveSecurity.keyed_framed_history_recovery` bounds missing clear histories by the sum
of the keyed Poseidon2 and seeded rank-17 Module-SIS advantages at the stated reporter budget.
`PrimitiveSecurity.framed_history_budget_limit` proves that each advantage bound at this budget
is at least one because all 256-bit seeds fit in the reporter’s finite table.
`PrimitiveSecurity.compact_keyed_history` instead charges a supplied extractor its actual control,
tape and transition bounds and adds its probability of missing a valid terminal report.
Because `laneAccDigest` is unkeyed across seeds, `PrimitiveSecurity.keyed_structured_polytime_limit`
and `PrimitiveSecurity.keyed_hash_polytime_limit` exhibit an affine-time non-uniform TM2 that wins
even the keyed structured state-hash game with probability one across all 256-bit seeds without a
per-seed table; `PrimitiveSecurity.keyed_structured_branch_split` separates the keyed state branch
from the unkeyed accumulator branch, `PrimitiveSecurity.keyed_break_zero_on_state_branch` proves
that the polytime accumulator bypass has probability zero on the keyed state branch, and
`PrimitiveSecurity.compact_split_keyed_history` recovers clear histories using a non-uniform TM2
bound on the keyed state branch. For each attacker the same admitted extractor must bound both
missing reports and valid accumulator collisions it reports from the accepted claim.
`PrimitiveSecurity.tagged_hash_time` gives byte-machine costs for both fixed DR-008 tags.

## Terminal compression

`TerminalCubic.grinding_trace` checks the complete operation order against the registered
Akita grinding-plan digest. The caller supplies the trace. `TerminalCubic.registered_file_norm`
traces the reported integer norm through all six registered file routes.
`TerminalCubic.terminal_reference_loss` gives the uniform-grid bound against five checked
reference pairs. `TerminalCubic.terminal_six_replies` proves that a checked center and one checked
neighbor in each coordinate supply all five sibling pairs. `TerminalCubic.terminal_integer_loss`
and `TerminalCubic.terminal_unit_norm`
give soundness and a nonzero honest example in the fixed-table, fresh-challenge game.
`TerminalCubic.kind15_akita_msis_instances` pins the 75 unique Akita key30 commitment-matrix
Module-SIS instances and their 24 pairwise-incomparable Pareto-dominating frontier instances,
covering the Lean-proved terminal comparison radius `61,877,599,001,600`.
`TerminalCubic.kind15_akita_break_pareto` compares the terminal witness parameters with
the catalog. Each reported Module-SIS break carries a short nonzero kernel vector for the
loaded terminal matrix. Catalog comparisons alone give no reduction between matrix keys.
`TerminalCubic.kind15_registered_runs_verified` proves that acceptance pins the setup seed
and replays the seven Akita levels. Given a checkpoint coupling and four event bounds,
`TerminalCubic.kind15_registered_fixed_transfer` bounds transfer for that verifier at
the supplied machine and query budgets. `TerminalCubic.kind15_terminal_comparison_akita_break`
and `TerminalCubic.kind15_terminal_recovery_akita_break` classify terminal failures.
`TerminalCubic.kind15_akita_knowledge_of_checkpoint` and
`TerminalCubic.kind15_v1_compressed_knowledge_of_checkpoint` use the coupling's ideal strategy.
`TerminalCubic.kind15_seeded_transfer_of_checkpoint` applies to a hypothetical verifier family
with an accepting input at every seed. Constructing the concrete compact driver TM2 for `Retry.interactive_fold_compact` and the
concrete middle-level (root through level 6) checkpoint extractor remain open.

## Protocol and verifier declarations

* `Fold` gives completeness and opening extraction for Figure 2. DR-001 also recovers satisfying witnesses.
* `FPrime` gives soundness and completeness of the augmented lane circuit.
* `IVC` gives the single-function HyperNova extraction bound and v1 lane completeness.
* `Nebula` covers the memory check from *Nebula: Proving machine executions via folding schemes*
  (ePrint 2024/1605), including the conditions for a valid execution.
* `CCS` covers field-to-ring encoding and CCS linearization as used in
  *Cyclo: Lightweight Lattice-based Folding via Partial Range Checks* (ePrint 2026/359).
* `Deployed` states executable correspondence, interactive security and compressed final verification.
  `kind15_file` identifies the registered run statements and typed aggregate argument in accepted
  bytes. `kind15_schedule_capacity` gives the exact batch limits for the pinned key30 rows.
  `kind15_fixed_file` derives witnesses from the registered transcript, its three opening
  evaluations, and the conditions on its draws. `kind15_akita_root` checks the ordered root groups
  and the first Akita message. `kind15_akita_weights` derives the root batching weights
  from the registered descriptor and the proof nonce. `kind15_akita_fold_challenges`,
  `kind15_akita_fold_cursor` and `kind15_akita_sparse_challenge` cover the next two nonces,
  transcript position and signed sparse polynomials. `kind15_akita_successor` derives the first
  ring-switch challenge, and `kind15_akita_successor_openings` lists the remaining extraction assumptions. `kind15_packed_file` gives the packing assumptions.
  `kind15_akita_ring_switch` replays both row and witness points. `kind15_akita_relation_scalar`
  and `kind15_uniform_relation` give the scalar formula and its collision bound under uniform draws.
  `kind15_akita_stage_one` checks the root digit rounds. `kind15_akita_balanced_digit` states the
  exact digit range. `kind15_akita_digit_trace` classifies failures on the actual transcript,
  and `kind15_uniform_digit_check` bounds the loss for uniform draws and a true terminal opening.
  `kind15_akita_stage_two_input` gives the public mixture, and `kind15_akita_stage_two` checks
  the terminal cubic equation using the resolved weights. `kind15_akita_registered_weights` derives the binary
  and packing contributions from the registered layouts and the compression-linear contribution from
  the fixed public matrix. On the ordinary root, `kind15_akita_ordinary_matrix` computes the remaining term
  from the Stage 3 claim. `kind15_akita_setup_product` classifies false claims on the replayed transcript.
  `kind15_uniform_setup_product` bounds their success in the uniform experiment with true terminal evaluations.
  `kind15_registered_setup_binding` derives the entire setup query from the registered layout and
  prior transcript. `kind15_public_setup_binding` identifies the unique opening value obtained from the full SHAKE prefix.
  `kind15_akita_child_openings` identifies the two commitments and their batched opening in the first recursive child.
  `kind15_akita_child_response` follows the signed fold challenges drawn from that child batch.
  `kind15_akita_child_switch` continues from its response to the successor commitment and both evaluation points.
  `kind15_akita_child_cubic_input` checks the child range image and starts the cubic sumcheck.
  `kind15_akita_child_initial_value` identifies its public terms. `kind15_akita_child_interstage_loss` bounds the uniform batching loss.
  `kind15_akita_child_cubic` checks the terminal equation at a supplied linear weight.
  `kind15_akita_child_compression` derives its quotient-lift component from the fixed setup matrix.
  `kind15_akita_child_packing` derives the packing term from the child’s two signed groups. `kind15_akita_child_linear` shows the remaining relation-matrix premise.
  `kind15_akita_second_response` follows the singleton coefficient-packing child through its signed response.
  `kind15_akita_extension_handoff` covers the 23-round extension reduction on row (30,30).
  `kind15_akita_dispatched_file` traces an accepted file through the handoff selected by its registered row.
  `kind15_akita_second_switch_file` continues both branches through the level-two payload and challenge checks.
  `kind15_akita_second_cubic_file` reaches the level-two cubic from the submitted bytes.
  At level seven, `kind15_akita_terminal_suffix` starts from a supplied predecessor.
  `kind15_akita_terminal_incoming_opening` recovers its incoming value from two checked scalar
  trees under a common terminal commitment, or identifies a tagged digest collision or a short
  vector in the registered eight-row matrix kernel. The tree and its production cost remain
  obligations for the deployed `OpenSecurity.compressed_opening_transfer`. For fixed source blocks and
  independent uniform row and scalar draws, `kind15_uniform_terminal_opening` bounds the fraction
  of challenge tuples accepting a fixed false opening by 33 divided by the challenge set size.
  `kind15_uniform_terminal_extraction` selects the terminal tree from a fixed reply function
  above density 33 / |S| + 1 / |C|, with independently uniform scalars in S and ring challenges in C.
  `kind15_terminal_full_certificate_size` counts at least 516,560,652 distinct checked
  challenge tuples across the two scalar trees and five coordinate forks per leaf. `kind15_terminal_nonce_support` bounds the tuples reachable at a fixed
  cursor. `kind15_terminal_pool_conditioning` and `kind15_terminal_pool_cost` give the exact law
  and capped mean draw count when the whole terminal pool message is sampled uniformly.
  `kind15_terminal_pool_window` identifies its 38 native Keccak outputs.
  `kind15_terminal_pool_permutations` gives the group law and the loss for reusing a capacity
  at a fresh query of a uniform ideal permutation, with the earlier query history held fixed.
  `kind15_terminal_nonce_grinding` bounds selection among nonce pairs at fresh inputs when
  the cursor has room to absorb both nonces and the target set is fixed before their outputs.
  `kind15_terminal_nonce_reader` identifies the same reader in the deployed nonce sampler and
  the ideal-permutation experiment. `kind15_fixed_keccak_probe` distinguishes the raw fixed Keccak
  permutation oracle from a uniform permutation oracle at the public zero state in one query.
  `kind15_adaptive_nonce_grinding` allows a bounded two-way query prefix to choose the menu
  and target set, and charges wins at previously answered inputs separately.
  `kind15_terminal_world_conditioning` preserves event counts on full permutation completions.
  `kind15_terminal_continuation_queries` simulates a continuation with 38 extra calls.
  `kind15_terminal_coordinate_values`, `kind15_terminal_sparse_forks`, `kind15_terminal_fork_retries`
  and `kind15_terminal_coordinate_reader` give the single-coordinate fork, sparse-bin loss,
  capped raw-word retry bound and ring values returned by the verifier reader.
  `kind15_terminal_observed_fork` runs the capped search using only the observed permutation
  and bounds its mean query count, failed tapes and returned challenges.
  `kind15_terminal_group_fork_failure` counts accepted worlds where at least one of the five
  coordinate searches fails on the shared retry tape. From a supplied level-seven entrance,
  `kind15_terminal_file_search_loss` covers an adaptive suffix prover and locates its accepted terminal input.
  `kind15_terminal_inverse_query_loss` charges first discovery through an inverse query.
  `kind15_terminal_file_matrix_openings` gives a matrix preimage for each T column or a tagged digest collision.
  `kind15_terminal_file_opening_loss` also recovers the E evaluation for each source vector, up to collisions
  on the actual terminal absorption traces or on the tagged T or E encodings.
  `kind15_terminal_evidence_loss` bounds failure of the executable recovery whose verified result contains all six raw suffixes, their receipts
  and five concrete findings. `kind15_terminal_five_opening_loss` charges the two parameterized collision risks.
  `kind15_terminal_recovered_comparison` clears the denominators of unequal openings
  recovered on two paths with matching T fields and bounds the resulting kernel vector.
  `kind15_level_six_terminal_comparison` obtains those fields from two level-six ring-switch
  reads with matching output capacities after tau1, or returns a traced capacity collision.
  `kind15_terminal_cubic_handoff` replays the last cubic into the terminal entrance given its
  input claim, expected-output evaluator and grinding context on the path without an inherited setup draw.
  `kind15_terminal_physical_range` derives the cubic cursor, range image and physical L2 batch
  from the registered level-six ring-switch exit.
  `TerminalCubic.fifth_fold` derives the level-five signed fold and cubic result from the preceding checkpoints.
  `TerminalCubic.middle_fold_file` derives those checkpoints from the checked file on rows (26,27) and (27,28).
  `TerminalCubic.fixed_matrix` derives the reduced matrix weight from the 32 fixed setup pages.
  `kind15_terminal_cubic_output` checks the raw terminal equation given the reduced matrix weight.
  `kind15_terminal_raw_handoff` derives both incoming scalars from the preceding commitment,
  opening payload and extension reduction. `kind15_terminal_raw_prefix_loss` bounds collisions
  of two fixed prefixes under fresh uniform challenges.
  `kind15_akita_digit_binding_trace`
  follows both checks on the actual challenges. `kind15_uniform_digit_binding` bounds their
  combined loss in the uniform game with the same fixed witness at the terminal opening.
* `PrimitiveSecurity.msis_seed_prefix_floor` gives the seeded Module-SIS advantage required at each prefix-table budget.
* `Compiler` gives the arithmetic-gate compiler, CCS readback, the default running instance, fixed
  clear-proof size, polynomial-time proofs for both forward encoders and decoders, and extension of any accepted clear prefix on valid advice below the cap.
* `Retry` bounds the queries needed to rewind a public-coin fold.

## Extraction and primitive security

* `Security.interactive_fold` proves public-coin extraction with loss below 2⁻¹¹⁹ at the
  stated machine budget. `adaptive_fold_iff_unopenable` characterizes the fixed-hash fold.
  `fixed_stage_evidence` and `adaptive_fold_evidence` prove zero loss for the evidence alternative at
  fixed-setup and pre-setup budgets respectively. `adaptive_evidence_any_depth` covers every
  declared depth because the clear verifier accepts at most 64 steps. `adaptive_history_any_depth`
  charges witness loss to the two primitive advantages at the capped reporter budget. `adaptive_history_iff_unattainable` identifies the exact loss for actual witnesses at
  the history-selection table budget. `deterministic_history_failure` relates it to the endpoint of the application.
  `block_history_search` finds a row-valid history or proves that none reaches the decoded endpoint at the required depth.
  `adaptive_extractor_call_time` bounds the mean total transitions of the fold-extractor calls on a decoded chain.
  `adaptive_extractor_call_deadline` charges missed histories and calls exceeding a transition limit on those same tapes.
  `compressed_transfer_of_coverage` transfers a bound to a reference verifier only with coverage of its accepted bytes and public endpoints.
  `compressed_false_tape_count` counts accepted compressed submissions with no valid history over a fixed attacker’s tapes.
  `compressed_history_certificate` gives zero loss when exhaustive search succeeds at the attacker’s output width.
  `kind15_deterministic_transfer_iff` relates subunit transfer to the registered deterministic endpoint when an accepted file fits the budget below the query floor.
  `compiled_history_failure` characterizes failure when no sequence of private source advice reaches the endpoint.
  `clear_history_output_cutoff` and `clear_history_output_budget` bound positive-step submissions on
  a framed statement containing the tagged clear proof. `finite_chain_profile` charges the exact stage and tape widths of a supplied chain.
  `fixed_setup_physical_fold_evidence` exhibits a zero-coin extractor that always reports a fixed-setup commitment break.
  `bounded_recursive_history` constructs the indexed chain at a budget fixed by the initial records,
  root tape bound and depth. `indexed_chain_machines` charges all stage and extractor maps.
  `normalized_chain_machines` covers other tape codecs by reindexing their uniform tapes.
  `supported_recursive_closure` covers arbitrarily many deterministic rounds on the reachable record set.
  `clear_history` composes physical machines on inherited framed tapes. `recursive_fold_projection` implements the fold projection.
  `recursive_successor_inputs` computes the parent record and extractor answer on one tape.
  `recursive_record_bytes` specifies the executable update on their canonical encoding.
  `recursive_update_time` certifies an affine-time update with finite-table control at fixed setup.
  `canonical_recursive_closure` composes that update with fold projection and child replay on the canonical wire.
  In the earlier typed-coin model, `recursive_closure_coin_partitions` counts the labeled child-tape behaviors required by the free choice of coin equivalence.
  `recursive_closure_fails` and `recursive_closure_fixed_stage` exhibit machine budgets that refute unrestricted closure.
  `recursive_closure_fixed_wire` constructs incompatible budgets on any chosen v1 stage wire.
  `physical_fold_knowledge` preserves fold error using actual machine coins. `adaptive_physical_chain`
  certifies those coins on every edge counted in the adaptive witness bound.
  `deterministic_chain_budget` admits every depth on indexed tapes from a charged root and zero private bits.
  `adaptive_history_fitting_output` gives the exact loss at a fixed witness length limit. `adaptive_history_output_floor`
  relates the same event to any extractor's charged output capacity.
  `recursive_closure_output_floor` gives the empty-input output budget required to cover all typed break reports.
  `fixed_clear_chain` supplies stage machines for every fixed-setup typed prover. `decoded_recursive_history`
  covers the original machine tapes accepted for one application and seed at a pre-setup fold budget.
  `adaptive_history_from_decoded_chains` uses the decoded chains to bound one pre-setup witness
  selector's loss, weighting terminal evidence by the original seed and tape distribution.
  `adaptive_history_from_stages` gives conditional history recovery through 64 steps.
  `history_reporter_hash_limit` gives the state-hash limit for its finite-table evidence reporter.
  `compressed_query_floor_transfer` characterizes transfer below the ideal verifier’s 27k+9 draw threshold.
  `compressed_file_history` gives its consequence for the selected run of any file within the stated budget.
  `compressed_all_budgets_iff` characterizes subunit transfer when every machine budget and query count is allowed.
  `kind15_file_length` gives the registered file length outside the final opening. `kind15_output_cutoff`
  and `kind15_output_budget` bound submissions using the attacker's output capacity.
  `kind15_one_step_loss` identifies three events on the same checked compressed file.
  `kind15_one_step_transfer` gives the transfer guarantee from their probability bounds.
  `kind15_akita_transfer` separates failure to extract packed partials from cancellation
  under the fixed Akita root weights. `kind15_akita_history_loss` gives the four loss terms
  through 64 steps.
  `kind15_pool_distribution` and `kind15_pool_rejection` describe the eight-word decoder on
  uniform input. `kind15_uniform_queries` bounds adaptive cancellation in the memoized uniform
  experiment. `kind15_query_transfer` states the coupling and event bounds needed for one real step.
  `kind15_query_match_limit` bounds the share of deployed replies that a uniform log can match.
  `kind15_sponge_transfer` bounds one real step using the cancellation test on deployed and ideal sponge replies.
  `kind15_history_loss` covers longer runs under fixed-setup fold extraction.
  `kind15_transfer_from_recovery` gives a sufficient ideal opening estimate for compressed verification.
* `PrimitiveSecurity` projects collision and Module-SIS outputs to the deployed primitive games.
  `state_hash_ideal_queries` bounds a pair chosen after adaptive ideal queries. `state_hash_uniform_table` identifies its
  probability with sampling a whole function table before the first query. `state_hash_fixed_pair`
  gives a deployed state-message collision and the exact ideal probability for the same fixed pair.
  `framed_state_hash_seed` and `state_hash_constant_threshold` give the seed law and constant-output
  threshold for the framed A2 evidence game.
  `msis_seed_coverage` bounds success by the fraction of covered DR-011 seeds. `msis_uniform_family`
  and `msis_seed_comparison` state the ideal rank-17 bound and the excess probability for seed-derived keys.
  `msis_uniform_ring_family` uses the two degree-32 factors, and `msis_uniform_short_vector` gives the
  exact full-matrix probability at the chain norm bound. `msis_short_seed_comparison` uses that probability
  on the eligible family. `msis_single_seed_floor` charges one fixed framed output, and
  `msis_seed_family_separation` exhibits a family covering every seed.
  `msis_table_limit` and `history_reporter_msis_limit` give the finite-table limits on seeded Module-SIS hardness.

## Two-accumulator refresh

This family is outside deployed v1. DR-027 still governs v1: one slot, light folds only, at most 64 steps. Neither the compressed final proof nor `LaneFinalProof` carries a two-slot stream, and no deployed verifier checks one. The claims below describe a schedule, an honest run, a reader that recovers openings from a private trace, and a conditional reverse walk. Extracting that trace from a prover that only submits an accepted proof is open.

### Schedule

[TwoAccumulator/Schedule.lean](TwoAccumulator/Schedule.lean) restates the schedule of Algorithms 3 and 5 of the [SuperNeo specification](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/SPEC.md#L418-L425). The previous circuit selects the slot to update. The depth of that slot selects the light or the refresh circuit. A light fold increments the selected depth. A refresh resets it to zero. The circuit that just ran selects the next slot.

The base application step initializes both slots and counts as zero folds, so n folds here is SuperNeo's step n + 1. Sixty-four folds is SuperNeo's 65-step light limit, and the first refresh is step 66. With a cap of 64, `tests/V1/TwoSlotSchedule.lean` checks these boundaries.

| Completed folds | Light depth | Refresh depth | Next slot |
| ---: | ---: | ---: | --- |
| 64 | 64 | 0 | Light |
| 65 | 0 | 0 | Refresh |
| 512 | 50 | 7 | Light |
| 4,289 | 0 | 64 | Refresh |
| 4,290 | 0 | 0 | Refresh |
| 4,291 | 0 | 1 | Light |

`TwoAccumulator.all_depths_bounded` holds for any cap and fold count from the base state. `TwoAccumulator.self_refresh` resets a selected, full refresh slot and keeps the light depth. Both concern the scheduler. Neither says anything about an opening.

The schedule is deterministic. SuperNeo's verified relation is weaker: only its light circuit has a depth guard, so its prover may run the refresh circuit at any depth ([SPEC.md Algorithm 3](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/SPEC.md#L418-L425), SECURITY_MODEL.md trust item 4). The reader below rejects an early refresh. `OpenSecurity.two_slot_schedule_enforced` names the missing property of a verifier.

### Honest run on the lane step

`TwoAccumulator.lane_run_decides` in [TwoAccumulator/LaneRun.lean](TwoAccumulator/LaneRun.lean) runs both slots over the executable lane step. A light fold applies `laneHonestStep` to the selected slot. A refresh first resets that slot with `TwoAccumulator.rebase_decides`, then applies the same step. For a cap of at most 64 and any number of valid inputs, the lane decision accepts each slot at bound 1,408 + 128 · depth, and both depths stay within the cap. An input is valid when its fresh witness is ternary and satisfies the CCS on its public state, and its ten reset coins are short.

The theorem also places one further input, not yet folded, in the fresh lane relation at bound one. This is the pending claim that SuperNeo's terminal carries for the last step. Here both circuit kinds use one CCS, the reset coins are inputs and not transcript outputs, and the reader's `Terminal` holds only the schedule and the two slot commitments. A terminal statement that binds the pending claim to the circuit that just ran is not modelled.

The reset uses ten balanced ternary digits mixed by ten short challenges, followed by one fold challenge. This reset has no SuperNeo source, and no tree bound or binding-route count exists for its eleven challenges. DR-027 records the limits that the deleted v1 refresh set. They do not carry over.

### Reader

`extract` in [the reader](../Implementation/Folding/TwoSlot/History.lean) takes a fixed commitment key, a depth cap, an expected terminal state, an ordered list of frames and a separate private stream. Each frame names the selected slot, the fold kind, the challenge, the fresh commitment and the resulting commitment. A refresh also carries the ten mixing challenges. The stream supplies the updated slot's mixed opening after each fold.

For each frame the reader computes the scheduled slot and fold kind. It uses the prior opening directly on a light fold and the rebased opening on a refresh. Call that vector `seed`. The equation is `out = seed + c · fresh`. The reader solves for `fresh`, checks that its norm is at most one, checks both commitments and updates the selected slot.

- `TwoAccumulator.reciprocal_mul` proves the executable inverse correct for every nonzero v1 challenge. The reader rejects a zero or out-of-range challenge, so a success bound for an adversary must account for the zero case.
- `TwoAccumulator.extract_iff` characterizes success for arbitrary frames and observations: matching lengths, the scheduled slot and mode, checked norms and commitments, the opening equations and both terminal slots. It does not check application constraints or derive challenges from proof bytes.
- `TwoAccumulator.accepted_depths` gives the terminal schedule and its depth bound on acceptance.
- `TwoAccumulator.roundtrip` proves exact recovery from the honest recorder for any number of folds at a cap of at most 64.
- `TwoAccumulator.recover_lane_step` recovers the fresh witness from the honest lane step's input and output openings when its challenge is short and nonzero.
- `TwoAccumulator.mixed_of_extracted` regenerates the observations from any extracted history at fixed frames. With `TwoAccumulator.extract_iff` this makes the observations witness-equivalent on accepted inputs. Treat the whole capture as private. Keep it out of the public proof and logs.

The reader's 29,524 check on the parent and the output is an honest-run bound. No claim states at what norm an extracted predecessor opens, or what Module-SIS norm binding needs for a two-slot chain. In SuperNeo the light predecessor opens at the successor bound plus 128, the refresh recovers below B, and the chain norm is 25,165,824. The corresponding statement for this reader is open and has no Lean proposition yet.

### Work

- `TwoAccumulator.recovered_history` gives exactly 2n + 1 control units for an honest recorded run of n folds.
- `TwoAccumulator.extraction_linear` bounds accepted and rejected runs by n(C + 2) + C + 1 for a constant C that depends on the dimensions, cap and prices.
- `TwoAccumulator.ring_budget` charges ring products at width m and rank κ: at most n(2κm + 11m + 4098) + 2κm + 1. This is an operation count. It does not measure processor time.
- `TwoAccumulator.record_and_extract_linear` includes recording from the honest prover's inputs.

These claims price the reader given the trace. They do not price acquiring the trace from a prover.

### Reverse walk

[TwoAccumulator/ReverseWalk.lean](TwoAccumulator/ReverseWalk.lean) keeps six conditional results adapted from SuperNeo's [reverse stages](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/NightstreamFPrime/Spec/HyperNova/ReverseStages.lean).

| Claim | What it establishes |
| --- | --- |
| `TwoAccumulator.time` | If each reached read reports cost at most c, n reads report at most n × c. |
| `TwoAccumulator.loss` | If every bad history outside a global exception has a collision or a failed stage, bounds on reached stages add to the exception's probability. |
| `TwoAccumulator.closure_by_comparison` | With valid answers that open and references that keep the tape law, each stage costs at most four probabilities: collision, missing local opening, failed reference and disagreeing openings. |
| `TwoAccumulator.reference_from_a1` | The library's HyperNova Assumption 1 supplies an efficient reference with error ε for the projected one-fold adversary over a uniform finite tape, if that adversary is admitted. |
| `TwoAccumulator.light_predecessor` | Given a linear commitment, the output equation and a fresh opening, subtraction yields a parent opening. |
| `TwoAccumulator.weighted_predecessor` | Given every child opening and the weighted commitment equation, recomposition yields a parent opening, for any digit count. |

`TwoAccumulator.refresh_predecessor` is the 14-digit instance, SuperNeo's binary split. The reader here uses the ten-digit balanced ternary reset. Both predecessor results give a commitment opening only. Neither bounds a norm.

### What remains open

Two propositions in [Security/Open/Security.lean](Security/Open/Security.lean) register the obligations. Both take the verifier of frames and terminal states as a parameter, because v1 has none.

- `OpenSecurity.two_slot_trace_coverage`: every prover within a machine profile has an extractor within a second profile whose stream the reader accepts, except with probability ε over the seed, the prover's tape and the extractor's coins. It counts claims of at most a stated depth that the verifier accepts on the deterministic schedule.
- `OpenSecurity.two_slot_schedule_enforced`: the verifier accepts no claim off the deterministic schedule.

`TwoAccumulator.coverage_needs_verifier` shows that coverage fails for a verifier that accepts everything, and `TwoAccumulator.empty_run_covered` that it holds with no loss for a verifier that accepts only the empty run. `TwoAccumulator.walk_loss_from_coverage` is the conditional bridge: under coverage with error ε, a reverse walk that meets the hypotheses of `TwoAccumulator.closure_by_comparison` outside the missed draws returns a bad history with probability at most ε plus the stage comparisons.

Coverage has to overcome two obstacles that SuperNeo records ([SECURITY_MODEL.md](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/SECURITY_MODEL.md#L1065-L1080), trust item 3 and adversary 3). Stage j + 1 runs the extractor of stage j, which may rerun stage j. Cost therefore grows with depth, and no random-oracle closure premise exists because a stage's query bound grows with its depth. The step circuits evaluate the fixed Poseidon2 permutation, so a random-oracle result for one fold bounds no deployed recursive check. SuperNeo's [IvcWalk.covered](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/IvcWalk.lean#L598) uses its own terminal relation and depth bound and leaves the cost of composing extractors to the caller.

Statement binding is also missing. SuperNeo binds the running claim to each fold only through the prior state digest in the fresh public input (PriorLink, SuperNeo PR #155), with a state-collision term, and binds the inactive slot through its prior digest word. A `Frame` here has no prior-state link. A soundness statement needs that link, its collision term, and a binding of the application transitions to the verified statement.

`tests/Exec/ExecTwoSlotReader.lean` exercises the first self-refresh at a small cap, a polynomial challenge, and malformed frames and openings on a one-row key. To cross the first self-refresh at depth 64 with the same fixture, run this from `formal/` after the build.

```sh
lake env lean --stdin <<'LEAN'
import tests.Exec.ExecTwoSlotReader
#guard ProtogaLattice.Tests.ExecTwoSlotReader.agrees 64 4291
LEAN
```

## Cost and open obligations

* `Cost` proves polynomial-time preparation of the complete serialized key under the Rust v1
  column cap and refutes the same bound for unbounded column exponents. It gives separate
  costs for the commitment matrix, layout words, Keccak-f[1600] and the Poseidon2 permutation.
  Its succinct-fold theorem uses a 32-byte verification key and a finite prefix table with
  at least 2²⁴⁸³⁸⁴ control units. It also proves polynomial-time production of the full honest
  fold output and affine-time production of the complete clear prefix update. Both charge the finite tables to control.
  `Cost.registered_driver_cost` builds the intermediate proofs from one accepted initial request
  and a list of valid advice vectors, and returns a final proof accepted by the registered verifier.
* `OpenCost` and `OpenCompiler` index the cost and compiler predicates. `OpenSecurity` defines the outstanding propositions. Their names
  are checked against `artifacts/open-claims.txt`. The proof census covers the other claim modules.

HyperNova (ePrint 2023/573), Definitions 7–12 and 29 and Appendix H.3, Lemmas 17–18, supplies
the comparison for one application function under the v1 cap. Non-uniform dispatch, zero knowledge, CycleFold and nlookup require
additional constructions outside this profile.
