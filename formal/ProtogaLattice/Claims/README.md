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
| Two-accumulator refresh, outside v1 | [Refresh step](TwoAccumulator/Refresh.lean), [run](TwoAccumulator/Chain.lean), [scheme](TwoAccumulator/Scheme.lean), [instance](TwoAccumulator/Instance.lean), [one fold](TwoAccumulator/FoldKnowledge.lean), [long runs](TwoAccumulator/LongRun.lean), the [accumulation step](TwoAccumulator/AccumulationStep.lean) and [certificate log](TwoAccumulator/Certificate.lean) of variant L, [variant R](TwoAccumulator/VariantR.lean), [step circuits](TwoAccumulator/StepCircuit.lean), [parameters](TwoAccumulator/Parameters.lean) and the [earlier reader](TwoAccumulator/Reader.lean) with its [coverage](TwoAccumulator/Coverage.lean) |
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

This family is outside deployed v1. DR-027 still governs v1: one slot, light folds only, at most 64 steps. Neither the compressed final proof nor `LaneFinalProof` carries a two-slot stream, and no deployed verifier checks one.

A two-slot run keeps two accumulators. A light fold adds one fresh input to the selected slot. When that slot reaches the cap, a refresh replaces the light fold (DR-020, sections 2, 3 and 5). The prover splits the slot's opening into K balanced ternary children and commits to each. The step's sum-check range-checks every child with the fresh input. The verifier checks that the children's commitments recompose to the slot's commitment at radix 3. One fold of K + 1 inputs, the fresh input and the children, then gives the slot's new accumulator at depth zero. K stays a parameter. The claims below are stated for any K and evaluated at 9 and 10.

The claims prove the pieces of this protocol: the refresh step, a run of light and refresh folds, the scheme, its instance over the lane steps, the executable refresh verifier and both step circuits at v1's dimensions. Three links are open. The fold's knowledge soundness `Assumption1` is a hypothesis and not a consequence of the tree extraction. The step between them is an unproved proposition. The result for long runs is conditional on a knowledge assumption on one fold. Trace coverage for a prover that only submits an accepted proof is unproved. The last subsection lists all three.

A fourth route, DR-041's variant L, takes no assumption on the fold. The final proof carries a log of hash certificates of every step, and the final verifier checks all of them. Its long-run theorem is proved in the random permutation model, and its final verifier is not succinct. The subsection on the certificate log states the claims and their scope.

DR-041's variant R verifies a certificate inside the refresh circuit, so the final proof holds no exported certificate. The size of an accepted final proof and the counted calls of one final verification are bounded by numbers that do not depend on the run's length. Knowledge soundness is proved for its ideal scheme, whose final verifier is given every exported certificate, in the random permutation model. For the deployed scheme no probability is proved: step-circuit soundness, completeness on Poseidon2, the final verifier's call count and the final proof's size are. The step from the ideal scheme to the deployed one is an unproved proposition. The subsection on variant R states the claims and their scope.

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

The schedule is deterministic. SuperNeo's verified relation is weaker: only its light circuit has a depth guard, so its prover may run the refresh circuit at any depth ([SPEC.md Algorithm 3](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/SPEC.md#L418-L425), SECURITY_MODEL.md trust item 4). The scheme here guards both circuits. [TwoAccumulator/Scheme.lean](TwoAccumulator/Scheme.lean) states what its fold verifier accepts.

- `TwoAccumulator.verify_iff` characterizes `NIFS.V`. It accepts when the fresh instance has the kind of the circuit that ran last, the proof has the kind that the schedule selects, the selected depth is at most the cap, and the selected fold accepts on the selected slot.
- `TwoAccumulator.refresh_at_cap` and `TwoAccumulator.light_below_cap` say that an accepted refresh finds its slot at depth exactly the cap and an accepted light fold finds it below the cap.
- `TwoAccumulator.scheme_schedule_enforced` proves `OpenSecurity.two_slot_schedule_enforced` for `schemeVerifier`, the scheme's verifier on frames and a terminal state. Its verdict says that some terminal slot witnesses pass the final check.
- `TwoAccumulator.lane_schedule_enforced` gives the same property for the verifier of `LaneTwoSlotIVC` that checks the claim's two terminal witnesses.

### Refresh step

[TwoAccumulator/Refresh.lean](TwoAccumulator/Refresh.lean) covers one refresh on the lane cube, for any ring with a coefficient representation, any radix d and any K ≥ 1.

- `TwoAccumulator.refresh_step_complete` accepts the honest prover. It takes children of norm at most b − 1 whose parent is in `LaneAccRel` and a fresh witness in `CCSFreshRelLane` with bound b − 1. The output witness is the challenge-weighted sum of the fresh witness and the children, and the output accumulator is in `LaneAccRel` with bound (K + 1) · T · (b − 1). The parent's own bound does not enter the output bound. This is how the refresh resets the norm.
- `TwoAccumulator.refresh_count` fixes the openings. If they fail `LaneRefreshValid`, a prover is accepted with claims exact for them on at most (laneUnits + K + ℓ₂) · |S|^(2ℓ + ℓ₀ + ℓ₂ + 1) of the |S|^(2ℓ + ℓ₀ + ℓ₂ + 2) paths.
- `TwoAccumulator.refresh_tree_extract` is special soundness on trees. The tree has K + 1 values of the batching challenge θ, three of γ, and at each node a star of K + 2 fold challenge vectors in which each input is rewound on its own coordinate. If the step accepts at every leaf with output bound γ, each break between two nodes' openings is zero or a Module-SIS solution at norm 8 · T · γ. If every break is zero, the fresh opening is valid and the parent of the extracted children opens the slot's commitment in `LaneAccRel` with bound (b − 1) · ∑_{j < K} d^j. That bound does not depend on γ.

### Run of light and refresh folds

[TwoAccumulator/Chain.lean](TwoAccumulator/Chain.lean) extracts backwards over a whole run. Write γ(d) = γ_max + (cap − d) · T · (b − 1) for the extraction bound of a slot at depth d.

- `TwoAccumulator.chain_extract` takes an accepted tree of a two-slot run and a valid rewinding strategy. Every break of a light node that folds a slot at depth d is zero or a Module-SIS solution at norm 6 · T · γ(d + 1). Every break of a refresh node is zero or a solution at norm 8 · T · γ(0). If every break is zero, both slots at every node open in `LaneAccRel` with bound γ of their depth, and every fresh opening is in `CCSFreshRelLane` with bound b − 1. No bound depends on the number of folds or refreshes.
- `TwoAccumulator.chain_dichotomy` states the same result as one alternative: some node has a break that solves Module-SIS at norm 8 · T · γ(0), or every slot at every node opens and every fresh opening is valid.
- `TwoAccumulator.chain_norms` evaluates the bounds at T = 128, b = 2, radix 3, cap 64 and γ_max = (3^K − 1) / 2. They are `Params.TwoSlot.gamma K`, `Params.TwoSlot.lightNode K` and `Params.TwoSlot.refreshNode K`.
- `TwoAccumulator.honest_tree_accepted` accepts the honest prover's tree at every node for any number of fresh inputs. A slot at depth d holds a witness within (K + 1 + d) · T · (b − 1). The hypotheses ask that this bound at the cap fits K digits and that the final check allows it.

These are statements about trees of accepting transcripts. They assume nothing about Module-SIS. A soundness bound for a prover needs Module-SIS to be hard at the two node norms, and a rewinding argument that builds the tree from the prover.

[TwoAccumulator/Parameters.lean](TwoAccumulator/Parameters.lean) holds the numbers.

| K | Digit range (3^K − 1) / 2 | Honest bound at depth 64 | Loosest extraction bound γ(0) | Refresh node norm 8 · T · γ(0) | Largest light node norm 6 · T · γ(1) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 9,841 | 9,472 | 18,033 | 18,465,792 | 13,751,040 |
| 10 | 29,524 | 9,600 | 37,716 | 38,621,184 | 28,867,584 |

`TwoAccumulator.bounds_nine`, `TwoAccumulator.bounds_ten`, `TwoAccumulator.node_norms_nine` and `TwoAccumulator.node_norms_ten` prove the rows. `TwoAccumulator.honest_within_extraction` puts the honest bound of every depth inside the extraction bound once the honest bound at the cap fits K digits. `TwoAccumulator.light_loosens_by_expansion` and `TwoAccumulator.light_node_le_refresh_node` relate the bounds across depths. The refresh node norm is the largest of a run.

### Scheme and instance

The two-slot scheme is one instance of Construction 2, so Lemma 17 applies to it unchanged. [TwoAccumulator/Instance.lean](TwoAccumulator/Instance.lean) states the results for `LaneTwoSlotIVC`, the scheme with the lane accumulator in both slots.

- `TwoAccumulator.state_hash_binds` shows that the state hash binds both slots, both depths and the circuit that ran last. Two different inputs with one hash give a collision of the sponge or of the accumulator digest on one slot.
- `TwoAccumulator.lane_knowledge_sound` is Lemma 17's conclusion for claims of any number of steps. It assumes `Assumption1`, the fold's knowledge soundness with error ε for the relations at `Params.TwoSlot.gamma K`, and `Closed`, closure of the stage class under one extraction. It also takes both step circuits sound for their layouts, a cap of at most 64 and an honest bound at depth 64 that fits K digits. The conclusion is a chain of efficient extractors that fails on at most an n · ε share of tapes for claims of at most n steps.
- `TwoAccumulator.lane_complete` accepts the honest prover's final proof for every valid run of fewer than q steps, through every refresh. It takes both step circuits complete for their layouts.

### One fold and long runs

[TwoAccumulator/FoldKnowledge.lean](TwoAccumulator/FoldKnowledge.lean) covers one fold of `LaneTwoSlotIVC` against the scheme's own relations, the ones that `Assumption1` reads. `TwoAccumulator.refresh_tree_extract` and `TwoAccumulator.chain_extract` are stated for the lane step's relations. The claims here take b = 2 and T = 128.

- `TwoAccumulator.light_fold_extract` takes an accepted fold claim whose schedule selects the light fold on a slot at depth d, and a tree on which the interactive light step accepts at every leaf with output bound `Params.TwoSlot.gamma K (d + 1)`. Some leaf's collision solves Module-SIS for the scheme's key at `Params.TwoSlot.lightNode K d`, or the extracted witnesses open both inputs in the scheme's relations. The slot that the fold leaves alone keeps the folded instance's witness.
- `TwoAccumulator.refresh_fold_extract` is the same result for a refresh tree accepted at `Params.TwoSlot.gamma K 0`, with the node norm `Params.TwoSlot.refreshNode K`.
- `TwoAccumulator.light_fold_extracted` and `TwoAccumulator.refresh_fold_extracted` restate both with a Module-SIS bound of at least the node norm. The tree then gives an opening of both inputs or a break, which is what `Assumption1` counts as an extraction.
- `TwoAccumulator.assumption1_of_tree_coverage` derives `Assumption1` from `OpenSecurity.two_slot_fold_tree_coverage` at the same error, for the same adversaries and extractors.
- `TwoAccumulator.knowledge_sound_of_tree_coverage` is `TwoAccumulator.lane_knowledge_sound` with that proposition in place of `Assumption1`. `Closed` stays a hypothesis.
- `TwoAccumulator.tree_coverage_of_kernel` is the proposition's limit. An extractor that writes one hardwired kernel vector satisfies it with error zero and no tree.

The tree is a hypothesis of the first four claims. `NIFS.V` draws its challenges from DR-008's transcript, and no claim turns a claim that `NIFS.V` accepts into a tree.

[TwoAccumulator/LongRun.lean](TwoAccumulator/LongRun.lean) covers runs of any length under `OpenSecurity.two_slot_additive_fold_knowledge`, an assumption on one fold. Write P + k · c for the profile P with k copies of an overhead c added to its control, random tape and expected time.

- `TwoAccumulator.knowledge_sound_of_additive_fold` is conditional on that assumption, for claims of at most n steps at any n. It takes both step circuits sound, a cap of at most 64, an honest bound at depth 64 that fits K digits, an adversary whose first stage one machine within P computes, and P + k · c in the assumption's class for k < n. Then n extractors keep the stage after k of them within P + k · c, and at most an n · ε share of the last stage's tapes carry an accepted claim without a valid extraction. It takes neither `Assumption1` nor `Closed`.
- `TwoAccumulator.assumption1_of_additive_fold` derives `Assumption1` from the assumption at the same error, for the pending folds of the stages in the class.
- `TwoAccumulator.opening_of_additive_fold` shows what the assumption forces. With ε < 1, every accepted fold claim that a profile of the class can hold as a hardwired stage has an opening of both instances or a Module-SIS solution. The assumption is false at bounds where some accepted fold has neither.
- `TwoAccumulator.additive_fold_of_kernel` is the assumption's limit. One hardwired kernel vector gives it with error zero for every class, at every overhead within which a machine writes that vector over each pending fold.

`tests/V1/TwoSlotLongRun.lean` states the three results on the v1 instance at K = 9 and K = 10, where both step circuits are proved sound. The assumption stays a hypothesis of those targets.

### Certificate log, variant L

[TwoAccumulator/AccumulationStep.lean](TwoAccumulator/AccumulationStep.lean) and [TwoAccumulator/Certificate.lean](TwoAccumulator/Certificate.lean) cover variant L of DR-041. A certificate is one compiled step of hash-based accumulation (ePrint 2025/753, Construction 10.4). It accumulates the step-circuit assignments of `fresh.width` steps of one circuit kind into that kind's hash accumulator. The final proof carries a log: the public input of every step, and a chain of certificates for each kind. `LaneTwoSlotIVC.CertAccepts` is the final verifier. It runs the two-slot verifier with its final check, checks every certificate of both chains and the decider on the last accumulator of each, checks the four conditions of `CertLog.Binds`, and checks that the step count is below q. `CertLog.Binds` asks that the log has as many entries as the claim has steps, that the last entry's output state is the one the last fresh instance carries, that consecutive public inputs link, and that a certificate holds each step's public input.

- `TwoAccumulator.accumulation_step_sound` is state-restoration knowledge soundness of the interactive step (ePrint 2025/753, Theorems 9.1 and B.4, within unique decoding). A prover that asks for at most n challenges ends in an outcome without `Extracts` with probability at most n · `stepError`. Its hypotheses are the code's distance and erasure corrector, the system's degree and mutual correlated agreement of the pair generator. `Extracts` is conditional on a codeword within the radius of the new word of which the new claim holds.
- `TwoAccumulator.compiled_step_sound` is knowledge soundness of the compiled, non-interactive step (Theorem 10.3). Every adversary of at most N forward and backward queries fails on at most a `soundError` share of the permutations, at N plus the verifier's calls. It adds to the coding hypotheses a positive rate, digests that fit the rate and distinct position values. `TwoAccumulator.compiled_step_error_linear` bounds that error by N times a rate, for N up to a budget.
- `TwoAccumulator.certificate_knowledge_sound` is the long-run theorem. It bounds the permutations on which the extractor fails and is not a bound on accepting a false claim, as the scope list below says. Against an adversary of at most Q queries, the final verifier accepts a claim whose extraction is not valid in range on at most a `certFirstError` share of the permutations, at Q plus the final check's calls and at any number of steps. The error has each kind's step error once and does not add over the certificates. A valid extraction is the witnesses of a valid run from z_0 to z_n, or a `SpongeCollision`: two hash inputs with iterations and depths below q and one state hash, on which the fixed state sponge or digest sponge gives one output for two different element lists. The extractor `certExtractionOf` takes the trace of the adversary followed by the final check, and the claim. The hypotheses are both step circuits sound for layouts that read depths below q, each kind's compiled step on that kind's CCS and sound within its error, a cap below q, q ≤ 2^64, and size conditions on the trees and squeezes.
- `TwoAccumulator.certificate_history_sound` is its conditional form with no collision outcome. If for an adversary the verifier accepts and the extractor returns a `SpongeCollision` on at most an ε share of the permutations, then the verifier accepts a claim for which the extractor does not return the witnesses of a valid run on at most a `certFirstError` + ε share. No theorem bounds ε.
- `TwoAccumulator.certificate_check_calls` bounds the permutation calls of the final check by `certCalls` on every claim.
- `TwoAccumulator.certificate_valid_of_in_range` shows that validity in range implies `Extraction.Valid`, the validity that `TwoAccumulator.lane_knowledge_sound` counts.
- `TwoAccumulator.certificate_log_complete` is completeness. For every valid run of fewer than q steps and every function on the sponge's states, some log is an honest log for the run (`CertLog.Honest`) and the final verifier accepts the honest prover's claim with it, at every bound of at least `certBound`. The statement is an existential. `CertLog.Honest` fixes the entries, each chain's start, and each certificate's public inputs and fresh root. It does not fix a certificate's new accumulator or proof. Each kind's chain has ⌈n_kind / `fresh.width`⌉ certificates. It takes the hypotheses of `TwoAccumulator.lane_complete` and size conditions on the compiled steps.

The v1 instances are targets in the tests, listed in [STATUS.md](../../STATUS.md). They use 2^19 columns, a Reed-Solomon code of dimension 2^19 and length 2^23, 65 steps a certificate, 132 shift queries, a challenge field with coordinates of length 4 over q, and DR-008's sponge of rate 12 and capacity 4.

| Target | Module | What it states |
| --- | --- | --- |
| `V1StepRestoreSound` | `tests/V1/AccumulationSound.lean` | The interactive step fails with probability at most n · 2^-120 for n challenges. The hypotheses are a challenge field of q^4 elements and a system of degree at most 7. |
| `V1CompiledSound` | `tests/V1/AccumulationCompiledSound.lean` | The compiled step is sound within (N + c) · 2^-120, with c the verifier's calls. The hypothesis is the system's degree. |
| `V1CompiledAdvantage` | `tests/V1/AccumulationCompiledSound.lean` | With at most 2^64 queries and calls in all, the compiled step fails on less than a 2^-56 share of the permutations. |
| `V1CertifiedKnowledgeSoundFirstFail` | `tests/V1/TwoSlotCertificateFirstFail.lean` | The long-run theorem with nine and with ten children at any chain bound, with the error `v1CertFirstError`. The hypotheses are the block's row budget and the adversary's query bound. |
| `V1CertifiedCompleteAt`, `V1CertifiedCompleteRun` | `tests/V1/TwoSlotCertificateRun.lean` | Completeness with nine and with ten children, at every bound of at least `certBound`. For a valid run of fewer than q steps, the final verifier accepts the honest prover's claim with the honest log at the bound `bound` exactly when the run has at most `v1CertRun bound` = 66 · `bound` + ⌊(`bound` − 1)/64⌋ steps. |
| `V1CertifiedRunFirstFail` | `tests/V1/TwoSlotCertificateFirstFail.lean` | The joint statement with nine and with ten children, for one compiled step and one chain bound. The target is closed at 2^30 certificates a kind, and `v1_certified_run_firstFail` proves it at every bound up to 2^49. Completeness holds for runs of at most `v1CertRun bound` steps, which is 70,883,737,599 at 2^30. With at most 2^64 queries, the verifier accepts a claim whose extraction from the trace is not valid in range on less than a 2^-54 share of the permutations. If the extraction is a `SpongeCollision` on at most an ε share, it is not a valid history on less than a 2^-54 + ε share. |
| `V1CertifiedRunFirstFailNonVacuous` | `tests/V1/TwoSlotCertificateNonVacuity.lean` | Non-vacuity of the joint statement with nine and with ten children. For the Galois field of q^4 elements with coordinates, the reference block, any five tags and every permutation, the block fits and the final verifier accepts a claim of one step at the bound 2^30. |

`v1_step_restore_sound`, `v1_compiled_sound`, `v1_compiled_advantage`, `v1_certified_knowledgeSound_firstFail_of`, `v1_certified_advantage_firstFail_of`, `v1_certified_history_firstFail_of`, `v1_certified_run_firstFail`, `v1_certified_complete_at` and `v1_certified_complete_run` are the theorems that close them. The ten-children refresh circuit fits the same 2^19 columns from row 305,452 (`v1TwoSlotStepsFit`).

The joint target is closed at 2^30 because the final verifier's work is linear in the bound. At 2^30 the final check calls the permutation at most 12,098,965,919,552 times, between 2^43 and 2^44, and the closed form of the error is below 2^-55 + 2^-74, where 2^-55 is its floor at every bound. At 2^49, the largest power of two at which the closed form is below 2^-54, the calls are above 2^62 (`v1CertFirstError_headline`, `v1CertFirstError_long`).

The library keeps `LaneTwoSlotIVC.certified_knowledgeSound_trace`, whose error `certError` adds the step's error over the certificates. No claim and no v1 target states it. Its closed form at v1 is between 2^-42 and 2^-41 at 16,132 certificates a kind and 2^64 queries (`v1CertError_run`). The closed form in use is at most it from two certificates a chain and 5,634 queries on (`v1CertFirstError_le_certError`), and is larger at a bound of zero or one certificate (`v1CertError_lt_certFirstError`).

What these claims do not say:

- **The final verifier is not succinct.** `CertAccepts` takes the whole log. `CertLog.Binds` asks for one entry a step and a certificate that holds it, and `CertLog.checkM` runs the compiled verifier on every certificate of both chains. `TwoAccumulator.certificate_check_calls` charges each of `bound` certificates. `TwoAccumulator.certificate_log_complete` gives an honest log of ⌈n_kind / `fresh.width`⌉ certificates a kind. At v1 the bound `bound` covers that log exactly for runs of at most `v1CertRun bound` steps (`v1_certCounts_le_iff`, `v1Compilers_certBound`, `V1CertifiedCompleteRun`): 1,064,964 steps at 16,132 certificates a kind and 70,883,737,599 at 2^30 (`v1CertRun_values`). The final check calls the permutation at most `v1CertCalls bound` = 2 · (5,634 · `bound` + 21,523,360) times (`v1Compilers_certCalls`). The verifier's work and the log grow linearly with the run.
- **The conclusion does not rest on the lattice fold.** The theorem has no hypothesis on `Assumption1`, on the commitment key, on Module-SIS or on a tree of transcripts, and a valid extraction has no Module-SIS branch (`LaneTwoSlotIVC.InRangeValid`). The proof of `LaneTwoSlotIVC.certExtraction_inRange` reads four facts from the verifier's acceptance: a positive step count, the state-hash equation that the last fresh instance carries, both depths within the cap, and the step count below q. This list comes from reading the proof and is not a separate theorem. The result is knowledge soundness of a hash-based batch proof of the run's step circuits that runs beside the lattice IVC. It does not show that a lattice accumulator opens.
- **The model is one random permutation.** Every bound is a share of the permutations of the certificates' sponge states. The transcript and both trees of a compiled step call that one permutation, and the adversary queries it forward and backward. The step circuits and the state hash use the instance's fixed sponge. No claim transfers a bound to Poseidon2 or to any fixed permutation (DR-041, section 8). The theorem needs no separation between the transcript and the trees inside that permutation: `V1Tags` is five unconstrained capacities, and the joint statement holds with all five equal (`V1CertifiedRunFirstFailNonVacuous` has such an instance). Nothing in Lean relates the certificate tags to the state-hash tag, the digest tag or the fold transcript's tags, which matters once one concrete permutation instantiates all of them.
- **The bounds are work over advantage.** One compiled step at v1 fails on at most an (N + c) · 2^-120 share for N queries (`V1CompiledSound`). `v1SoundError_le_work` gives the error at most N · 2^-120 up to 2^123 queries, and `v1SoundError_exceeds` shows it is larger at 2^124. At 2^64 queries the bound for one step is 2^-56 (`V1CompiledAdvantage`). The long-run error `certFirstError` does not add over the certificates. It is each kind's step error once and the tree escapes. The step error is taken at the adversary's queries, plus the final check's calls, plus `bound` times that kind's compiled verifier's calls. At v1 it is at most `v1CertFirstError` = 2 · (N + 5,634 · `bound` + 5,634) · 2^-120 plus the escapes of the four trees (`v1Compilers_certFirstError_le`), with N the adversary's queries plus `v1CertCalls bound`. At 2^64 queries of the adversary that closed form is above 2^-55 at every bound, below 2^-54 up to 2^49 certificates a kind, and above 2^-54 at 2^50 (`v1CertFirstError_long`). The number of certificates enters through the query count alone. The reduction pays for this in queries. One adversary against the step, `CompiledStep.firstFail`, runs the log adversary, the final check and the compiled verifier on each of at most `bound` certificates of the kind, and outputs the first that fails. `CompiledStep.card_exists_failsOn_le` judges the failure of every certificate on that one trace. The event that the claim bounds is not on that trace: it is the extractor's failure on the trace of the adversary followed by the final check. The bound does not depend on the run's length: a claim of one step has the same bound as the longest run. No claim gives 2^-120 for a run.
- **A collision is a valid outcome.** `TwoAccumulator.certificate_knowledge_sound` bounds the share of the permutations on which the final verifier accepts and the extractor `certExtractionOf` fails, and it gives a bound on accepting a false claim only together with an efficient extractor and collision resistance of the fixed state sponge and digest sponge, neither of which is proved. The adversary is bounded only in its queries to the certificates' permutation. The state hash and the accumulator digest use the instance's fixed sponge, which costs no such query, and `InRangeValid` accepts a `SpongeCollision` of it. `OpenSecurity.two_slot_sponge_collision` states that collision resistance for machines within a profile and is unproved. `TwoAccumulator.certificate_history_sound` takes a bound ε on the share where the extractor returns a collision as a hypothesis on the adversary. No theorem derives that hypothesis from `OpenSecurity.two_slot_sponge_collision`: the derivation needs a machine that computes the adversary followed by the extractor on a permutation it samples, and no definition here states one.
- **The final proof is long and in the clear.** A claim's proof carries both lattice slot witnesses, which `finalCheck` reads, and for each chain the decider's witness `CertChain.witness`: at v1 a word of 2^23 elements of the challenge field and a message of 2^19. No claim is about zero knowledge.
- **The decider runs whatever the run's length.** `CertLog.checkM` runs the decider on the last accumulator of both chains, also for a claim of one step and for a chain with no certificate. At v1 `v1Compilers_decideCalls` counts 21,523,360 calls for each chain.
- **A chain's `start` is not checked, and an entry's `kind` is the prover's choice.** The theorem's conclusion depends on neither. The chain's extractor walks back from the decider's word and the claim's history is read from the certificates' fresh witnesses, and both kinds' circuits are sound for their layouts, so the extracted run is valid whichever kinds the log names. No claim says that the log's kinds follow the schedule or that a chain starts at the dummy accumulator.
- **The extractor is not shown efficient.** `LaneTwoSlotIVC.certExtractionOf` is a function of the trace and the claim. It takes no permutation and makes no query. On the trace of an accepted check it equals `LaneTwoSlotIVC.certExtraction` on the permutation (`LaneTwoSlotIVC.certExtraction_eq_certExtractionOf`). Lean compiles its definition, so the extractor makes no classical choice of its own: `stepExtract` decodes with `coordDec` in the compiled step's coordinates, takes the base part with `basePart`, and the walk compares hash inputs field by field (`hashInputDecEq`). Its parameters may be noncomputable terms: the corrector `ec`, the decoder of the base code, the compiled steps with their coordinates, the layouts, and the field operations and equality test of the challenge field. At v1 the base code `v1StepCode` and the corrector `v1StepCorrector` are compiled definitions, and `v1Compilers` is marked noncomputable. No claim bounds the extractor's running time. `OpenCost.two_slot_certificate_extractor` states such a bound and is unproved.
- **Variant L has no succinct verifier.** DR-041's variant R verifies each certificate inside the refresh circuit. The next section says what is proved of it: knowledge soundness of an ideal scheme whose final verifier is not succinct either, and no probability for the deployed scheme.

### Certificate at each refresh, variant R

[TwoAccumulator/VariantR.lean](TwoAccumulator/VariantR.lean) covers variant R of DR-041. The running instance carries a side state: for each circuit kind a digest of the public inputs that no certificate holds yet, the digest of that kind's hash accumulator, and a digest of the statements of the certificates that the kind's refresh steps made. A refresh fold certifies the pending steps of one kind and exports the certificate's statement, three digests (`VariantR.stmt`). The export digest moves at every refresh fold. Two schemes share this state, its state hash and its fold verifier.

- **The deployed scheme.** Its refresh circuit holds the verifier of one compiled accumulation step and shows that some certificate with the exported statement verifies on DR-008's fixed Poseidon2 permutation (`VariantR.Certified`). Its final verifier `VariantR.RAccepts` runs the two-slot verifier with its final check, the compiled verifier on at most one tail certificate a kind, one decider a kind, and the openings of the pending and accumulator digests. It reads no exported certificate and no opening of an export digest.
- **The ideal scheme.** Its refresh circuit is the deployed one without the verifier block: it hashes an opening of the exported statement and checks no certificate. Its final verifier `VariantR.IdealAccepts` is given each kind's exported certificates in full, checks that their statements open the kind's export digest, and runs the compiled verifier on each of at most `bound kind` of them and on the tail certificate. Its work grows with the run. It adapts the construction of ePrint 2023/1646, Section 6.3.

The two refresh circuits are different circuits with different equation systems. A certificate of the ideal scheme is for the ideal systems and one of the deployed scheme is for the deployed systems.

- `TwoAccumulator.variant_r_ideal_knowledge_sound` is knowledge soundness of the ideal scheme. It bounds the permutations on which the extractor fails and is not a bound on accepting a false claim. Against an adversary of at most Q forward and backward queries, the ideal final verifier accepts a claim whose extraction is not `VariantR.IdealValid` on at most an `idealError` share of the permutations, at Q plus the verifier's own calls and at any number of steps. The error has each kind's step error once and does not add over the certificates. A valid extraction is the witnesses of a valid run from z_0 to z_n, or a collision of a fixed sponge on two different element lists: a `VariantR.SpongeCollision` of the state hash between inputs in range, or a `Duplex.HashCollision` of the pending sponge, of a kind's accumulator sponge or of the export sponge. The extractor `VariantR.idealExtractionOf` takes the trace of the adversary followed by the verifier's calls, and the claim. The hypotheses are both step circuits sound for layouts that read depths below q with nothing asked of the exported statement, each kind's compiled step on that kind's system and sound within its error, a cap below q, q ≤ 2^64, and size conditions on the trees and squeezes.
- `TwoAccumulator.variant_r_ideal_history_sound` is its conditional form with no collision outcome. If the verifier accepts and the extractor returns a collision on at most an ε share of the permutations, the verifier accepts a claim with no extracted valid run on at most an `idealError` + ε share. No theorem bounds ε.
- `TwoAccumulator.variant_r_ideal_complete` accepts the honest prover with its certificates at the certificate-checking verifier, on every function O on the sponge's states at which the step circuits are complete, at every bound of at least each kind's number of refresh folds (`refreshCount`). Its certificates are chosen among the accepted ones that exist.
- `TwoAccumulator.variant_r_complete` is completeness of the deployed final verifier on Poseidon2, for every valid run of fewer than q steps. Poseidon2 is a function on the sponge's states here, and a permutation at v1's q. The statement is not on a random permutation, and it names no bound on the prover's calls. Its certificates are chosen among the accepted ones that exist.
- `TwoAccumulator.variant_r_complete_explicit` and `TwoAccumulator.variant_r_ideal_complete_explicit` are the two completeness statements for the honest prover as a function. Each certificate is the output of `CompiledStep.prove` (`VariantR.honestCertifier`), and a refresh circuit is handed the certificate whose statement it exports. They take step circuits that are complete for layouts that are given certificates (`VariantR.StepCompleteWith`), accepted default certificates, and round nodes 0, …, `roundDegree` that are distinct in the challenge field. The layouts and the defaults are arguments, and the instance supplies them with nine children and with ten.
- `TwoAccumulator.variant_r_honest_queries` says that the honest ideal final proof of a run of n steps is computed within (n + 1) · (e + b) calls of the certificates' permutation, for a certifier whose certificates are computed within b calls and starting accumulators within e: the bound charges one starting accumulator and one certificate to each of the n steps, whether or not it is a refresh, and once more to the final proof. At the instance the default certificates cost one more, so a run of 66 steps is within 69 · 96,295,591,973 calls (`rComputes_proveIdeal`). `Computes` says that a computation of that many queries exists. It is not written out, and the bound is not an efficient prover's cost. No claim bounds from below the calls of a computation of a certificate.
- `TwoAccumulator.variant_r_final_calls` bounds the permutation calls of the deployed final verifier's compiled verifiers and deciders by `VariantR.finalCalls` on every claim: one compiled verifier and one decider a kind, whatever the number of steps. It does not count the verifier's sponge hashes, which `TwoAccumulator.variant_r_verifier_calls` adds.
- `TwoAccumulator.variant_r_digest_calls` bounds the calls of the fixed sponge for the digests that the deployed final verifier computes by `VariantR.digestCalls`, for every final proof whose pending lists are within the cap: the state hash with both lattice accumulators' digests, both pending chains and one hash accumulator's digest a kind. `TwoAccumulator.variant_r_accepts_iff_digests` says that the verifier reads the fixed sponge through those digests and the last fold's verifier alone.
- `TwoAccumulator.variant_r_verifier_calls` and `TwoAccumulator.variant_r_accepts_iff_verifier` state the whole deployed final verifier as one counted computation, `VariantR.verifierM`. Its queries are the calls of the fixed sponge's permutation and of the certificates' permutation. By the first, on every claim, of any number of steps, and on every answer to a query it makes at most `VariantR.spongeCalls` + `VariantR.finalCalls` queries, both terms of the instance's sizes alone. By the second, on every function O and every claim, `RAccepts` holds on O exactly when the proposition that the computation returns holds, with the fixed sponge's permutation answering the calls of the fixed sponge and O the calls of the certificates' permutation. The second takes DR-008's sponge as the fixed sponge, q ≤ 2^64 and lengths below 2^32. The last fold's verifier is inside the computation. The result is a proposition and not a Boolean, the computation is not marked computable, and the bound counts calls and not the work between them. What a verifier does beyond the counted calls is listed under "What the count leaves out" below.
- `TwoAccumulator.variant_r_proof_size` bounds the elements of ℤ_q of every accepted deployed final proof by `VariantR.proofBound`, a term of the instance's sizes alone, at any number of steps. It is a count of elements. No encoding of the whole proof is given.
- `TwoAccumulator.variant_r_certified_accepts_iff` says what the certificate-checking verifier accepts of a deployed claim with given certificates E. It accepts exactly when the deployed final verifier accepts the claim, each kind has at most its bound of certificates, the compiled verifier accepts each, and their statements open the kind's export digest. E is given: no claim derives it from an accepted deployed claim.
- `TwoAccumulator.variant_r_step_sound` is soundness of the deployed step circuits over v1's field: a satisfying assignment reads as an input and output that the circuit binds, and past the base step a refresh circuit's exported statement has a certificate that the compiled verifier accepts on Poseidon2. `TwoAccumulator.variant_r_ideal_step_sound` is soundness of the ideal step circuits with nothing asked of the exported statement.

The instances are targets in the tests, listed in [STATUS.md](../../STATUS.md). They use commitment rank 17, a key of 2^20 ring elements, 2^26 rows, 2^21 columns, a cap of 64, nine children a refresh, 65 steps a certificate, a Reed-Solomon code of dimension 2^21 and length 2^25, 132 shift queries, trees of arity 3 and height 16, a challenge field with coordinates of length 4 over q, and DR-008's sponge of rate 12 and capacity 4.

| Target | Module | What it states |
| --- | --- | --- |
| `V1RIdealSound` | `tests/V1R/TwoSlotRIdealRun.lean` | Knowledge soundness of the ideal scheme over the ideal step circuits, with no hypothesis left on a step circuit or a compiled step. For an adversary of at most 2^64 queries and at most 2^49 exported certificates a kind, the ideal final verifier accepts a claim whose extraction from the trace is neither a valid run nor a collision of a fixed Poseidon2 sponge on less than a 2^-54 share of the permutations. If the extraction is a collision on at most an ε share, it is not a valid run on less than a 2^-54 + ε share. The hypothesis is the block's row budget from row 314,309. |
| `V1RIdealComplete` | `tests/V1R/TwoSlotRIdealRun.lean` | For a block that fits the ideal circuits from row 314,309 and column 330,810, every valid run of fewer than q steps and every function on the sponge's states, the ideal final verifier accepts the honest prover's claim with its certificates, at every bound of at least each kind's number of refresh folds. |
| `V1RIdealNonVacuous` | `tests/V1R/TwoSlotRIdealRun.lean` | The reference block fits the ideal circuits, and for every permutation and every n ≤ 65 · 2^49 there is a valid run of n steps of the reference application for which the ideal final verifier accepts the claim of the honest prover of `V1RIdealComplete` at the bound 2^49, on every choice of lattice layouts. |
| `RDeployedSound`, `RDeployedComplete` | `tests/V1R/TwoSlotRSteps.lean` | Both deployed step circuits are sound and complete for their layouts with `VariantR.Certified` on Poseidon2, for every block that fits from row 1,374,051 and column 1,445,848. |
| `V1RComplete` | `tests/V1R/TwoSlotRRun.lean` | For a block that fits, the deployed final verifier accepts on Poseidon2 the honest prover's claim of every valid run of fewer than q steps, and on every claim its compiled verifiers and deciders call the permutation at most 129,152,006 times. |
| `V1RBridge` | `tests/V1R/TwoSlotRRun.lean` | The certificate-checking verifier on the deployed step circuits at Poseidon2 accepts a deployed claim with certificates E exactly when the deployed final verifier accepts it and the certificates are few, verify on Poseidon2 and open the export digests. For a block that fits, it accepts the honest prover's claim with the honest certificates. |
| `V1RCompleteNonVacuous` | `tests/V1R/TwoSlotRNonVacuity.lean` | The reference block fits the deployed circuits, and for every n < q there is a valid run of n steps of the reference application for which the deployed final verifier accepts on Poseidon2 the claim of the honest prover of `V1RComplete`, on every choice of lattice layouts. |
| `V1RCompleteExplicit`, `V1RIdealCompleteExplicit` | `tests/V1R/TwoSlotRProverExplicit.lean` | With nine children, `V1RComplete` and `V1RIdealComplete` for the provers as functions, `rProve` and `rProveIdeal`, with no hypothesis left on a step circuit, a fold, a certificate or a system's degree. |
| `V1RCompleteExplicitTen`, `V1RIdealCompleteExplicitTen` | `tests/V1R/TwoSlotRExplicitTen.lean` | The same with ten children, for the provers `rProveAt` and `rProveIdealAt`, with blocks that fit from row 1,392,643 and column 1,465,654 for the deployed circuits and from row 332,901 and column 350,616 for the ideal ones. |
| `V1RVerifierCalls`, `V1RVerifierCallsTen` | `tests/V1R/TwoSlotRVerifier.lean` | The whole deployed final verifier is one counted computation, `VariantR.verifierM`. On every claim it makes at most 129,153,736 permutation calls with nine children and 129,153,838 with ten, and `RAccepts` holds on a claim exactly when the proposition it returns holds. The parts: at most 129,152,006 for the certificate checks on every claim, at most 637 for the digests of every final proof within the cap, and at most 1,093 or 1,195 for the last fold's verifier on every fold proof. |
| `V1RKeyedVerifierCalls`, `V1RKeyedVerifierCallsTen` | `tests/V1R/TwoSlotRVerifier.lean` | The same verifier with its key computed and not given: `VariantR.keyedVerifierM` first computes each kind's parameter digest and then runs `VariantR.verifierM` at that key. It returns the proposition of `VariantR.verifierM` at the scheme's key, so `RAccepts` holds exactly when its proposition does. It makes at most 129,153,736 calls with nine children, or 129,153,838 with ten, and the key's: ⌊(n − 1)/12⌋ + 1 for each kind, with n = 10 + the words of the kind's constraint system (`ccsWords`) + its layout words. The key's term is a formula in the block and has no number. |
| `V1RKeyedVerifierTerms`, `V1RKeyedVerifierTermsTen` | `tests/V1R/TwoSlotRVerifier.lean` | The same count with the constraint system's words bounded by the terms of the rows. For each kind, T is `Circuit.cellBound` of the kind's rows (`rRows`) and of the block's: the terms of each row's four linear forms and one for each form's constant. The verifier that computes its key makes at most 129,153,736 calls with nine children, or 129,153,838 with ten, and ⌊(179 + 3T + layout words)/12⌋ + 1 for each kind. T is a formula and has no number: no theorem counts the terms of a step circuit's rows. |
| `V1RProofSize`, `V1RProofSizeTen` | `tests/V1R/TwoSlotRVerifier.lean` | On every function on the sponge's states, the proof of every accepted deployed claim holds at most 419,573,410 elements of ℤ_q with nine children and 419,574,638 with ten, and its certificate part at most 285,338,912. |
| `V1RIdealExplicitNonVacuous`, `V1RCompleteExplicitNonVacuous` | `tests/V1R/TwoSlotRHonest.lean` | The two non-vacuity statements with nine children for `rProveIdeal` and `rProve`, on every choice of lattice layouts. The ideal proof holds one exported certificate for each refresh fold. |
| `V1RIdealExplicitNonVacuousTen`, `V1RCompleteExplicitNonVacuousTen` | `tests/V1R/TwoSlotRExplicitTen.lean` | The same two statements with ten children. |
| `V1RIdealHonest`, `V1RIdealHonestExtracts` | `tests/V1R/TwoSlotRHonest.lean` | With nine children there is a valid run of 66 steps such that, for every choice of lattice layouts, a computation of at most 6,644,395,846,137 queries returns on every permutation the claim of `rProveIdeal` for the run, and the ideal final verifier accepts it on every permutation at the bound 2^49. `V1RIdealHonestExtracts` states `V1RIdealSound` of that same computation: the extractor returns a valid run or a collision of a fixed sponge on all but a share below 2^-54 of the permutations. It does not say that the extractor returns the run. |
| `V1RIdealHonestRun` | `tests/V1R/TwoSlotRHonest.lean` | The same statement with the run named: the run of 66 steps is the only valid run of 66 steps from its initial state, and on all but a share below 2^-54 of the permutations the extractor returns that run's own witnesses or a collision of a fixed sponge. It does not exclude the collision. |
| `V1RIdealHonestTen`, `V1RIdealHonestExtractsTen`, `V1RIdealHonestRunTen` | `tests/V1R/TwoSlotRExplicitTen.lean` | The same three statements with ten children, with the same 6,644,395,846,137 queries, for `V1RIdealSoundTen`. |
| `V1RIdealHonestExact`, `V1RIdealHonestExactTen` | `tests/V1R/TwoSlotRHonestExact.lean` | With nine children and with ten, for the same kind of run of 66 steps and every choice of lattice layouts, a second computation, of at most 6,681,329,932,689 queries, returns the same honest claim on every permutation, the ideal final verifier accepts it on every permutation at the bound 2^49, and on all but a share below 2^-54 of the permutations the extractor returns the run's own witnesses. The collision is excluded for this computation, which also recomputes the fresh commitment of each certificate the prover holds. It is not excluded for the computation of `V1RIdealHonest`. |
| `V1RCommitLower` | `tests/V1R/TwoSlotRCommitLower.lean` | A computation that returns, on every function on the sponge's states and with forward queries only, the commitments to k words of n ≤ 3^16 rows makes at least k · n calls, in the fresh tree when the rows of all the words differ in their first 12 elements and its leaf tag differs from its node tag, and in an accumulator's tree when all the rows differ and its two tags differ. It is not a bound on the adversaries of `V1RIdealSound`. |
| `V1RCommitLowerAll` | `tests/V1R/TwoSlotRCommitLower.lean` | Such a computation of k ≤ 2^200 commitments makes at least k · (6n + N) calls in the fresh tree and k · (n + N) in an accumulator's, with N = Σ_{l<16} ⌈n / 3^(l+1)⌉ the nodes that have a row below them, when the rows also differ in their first 12 elements from the zero row that pads a word: every call of every row's hash and one call a node. At n = 3^16 the bounds are 279,803,686 and 64,570,081 a word, the counts of `rCommitCalls`, and at n = 2^25 they are 218,103,818 and 50,331,658 (`rCommitLowerAll_values`). |
| `V1RCommitLowerAllMet` | `tests/V1R/TwoSlotRCommitLower.lean` | The hypotheses of `V1RCommitLowerAll` hold together for some words: for every k ≤ 2^63 and n ≤ 3^16 there are k words of n rows, of the fresh tree and of an accumulator's, whose rows all differ in their first 12 elements and differ there from the zero row. Row j of word i is j + 1, then i, then zeros. The witness covers k ≤ 2^63, below the 2^200 of `V1RCommitLowerAll`. |
| `V1RCommitTight` | `tests/V1R/TwoSlotRCommitLower.lean` | At 3^16 rows the bound of `V1RCommitLowerAll` is met: for every k ≤ 2^63 the commitments to those k words are computed within k · 279,803,686 calls in the fresh tree and k · 64,570,081 in an accumulator's, by `SpongeTree.commitM` once a word, and within no fewer. Both sides are over computations that are right on every function on the sponge's states with forward queries only. Nothing is stated below 3^16 rows, where `commitM` also hashes the nodes over padding alone. |
| `V1RTransferPremises` | `tests/V1R/TwoSlotRTransferPremises.lean` | The seven hypotheses of the open proposition `OpenSecurity.two_slot_recursion_transfer` hold together at the v1 instance with nine children whose parameter words are any base words and then the seed's bytes, for every block that fits, with the one error (N + 5,922) · 2^-120 for the compiled steps of all seeds. This is non-vacuity of the hypotheses. It does not prove the proposition, and no theorem assumes it. |
| `V1RTransferGives` | `tests/V1R/TwoSlotRTransferPremises.lean` | At that instance, for every encoding of claims, depth, pair of machine profiles and ε, the open proposition holds exactly when its conclusion `V1RDeployedKnowledgeSound` does, which is written out: every adversary within the attack profile has an extractor within the extraction profile whose advantage is at most ε. It proves neither side. |
| `V1RTagSeparation` | `tests/V1R/TwoSlotRTagSeparation.lean` | At the deployed tags, for each kind the five capacities that a certificate's hashes start from are pairwise different, and none is the capacity of any hash that starts from `Duplex.rootOf` of a tag of two elements (`VariantR.TagsSeparated`, `VariantR.TagsOffRoots`). The capacity of one kind's transcript is none of the five capacities of the other kind (`VariantR.KindsSeparated`). It is a statement on the states that the hashes start from and says nothing of a later state. |
| `V1RCommitZero` | `tests/V1R/TwoSlotRCommitLower.lean` | The commitment to the zero word of any length is computed within 22 calls in the fresh tree and 17 in an accumulator's tree, against the 279,803,686 and 64,570,081 calls of hashing every leaf and every node. |

`v1RIdealSound`, `v1RIdealComplete`, `v1RIdealNonVacuous`, `rDeployedSound`, `rDeployedComplete`, `v1RComplete`, `v1RBridge`, `v1RCompleteNonVacuous`, `v1RCompleteExplicit`, `v1RIdealCompleteExplicit`, `v1RVerifierCalls`, `v1RVerifierCallsTen`, `v1RProofSize`, `v1RProofSizeTen`, `v1RIdealExplicitNonVacuous`, `v1RCompleteExplicitNonVacuous`, `v1RIdealHonest`, `v1RIdealHonestExtracts`, `v1RCompleteExplicitTen`, `v1RIdealCompleteExplicitTen`, `v1RIdealExplicitNonVacuousTen`, `v1RCompleteExplicitNonVacuousTen`, `v1RIdealHonestTen`, `v1RIdealHonestExtractsTen`, `v1RCommitLower`, `v1RCommitZero` and `v1RTransferPremises` are the theorems that close them.

The sizes with nine children are proved. The deployed refresh circuit is 1,366,693 columns and 1,374,043 rows, of which the verifier block is 1,053,694 and 1,059,742 (`rRefresh_sized`, `idealRefresh_saves`). Its columns end at 1,445,839, and with the constant and the 8 public columns its 1,445,848 columns leave 190,953 of the 1,636,801 field columns that a key of 2^20 ring elements holds (`rRefresh_end`, `rRefresh_fits`, `laneCapacity_r`). The ideal refresh circuit is 312,999 columns and 314,301 rows and ends at column 330,801 (`idealRefresh_sized`, `idealRefresh_end`). The light circuit is the same in both schemes: 120,188 columns and 120,270 rows (`rLight_sized`, `idealSides_light`). With ten children the sizes and the fit are proved, the deployed refresh circuit ending at column 1,465,645 with 1,392,635 rows and the ideal one at 350,607 with 332,893 (`rRefresh_end_ten`, `idealRefresh_end_ten`, `rRefresh_fits_ten`). The scheme targets are stated with ten children too: `V1RIdealSoundTen`, `V1RIdealCompleteTen` and `V1RIdealNonVacuousTen` in `tests/V1R/TwoSlotRIdealTen.lean`, and `RDeployedSoundTen`, `RDeployedCompleteTen`, `V1RCompleteTen`, `V1RBridgeTen` and `V1RCompleteNonVacuousTen` in `tests/V1R/TwoSlotRTen.lean`. So are the targets for the prover as a function and for the honest adversary, in `tests/V1R/TwoSlotRExplicitTen.lean`. The certificates' sizes do not read the number of children, so the honest adversary's query count is the same with nine and with ten.

What these claims say and do not say:

- **The knowledge soundness theorem is for the ideal scheme.** `V1RIdealSound` is over the ideal step circuits, whose refresh update has no verifier block, and the final verifier that is given every exported certificate. The model has two permutations: a uniform permutation σ for the certificates' transcripts and trees, which the adversary queries, and the fixed Poseidon2 sponge for the state hash and the pending, accumulator and export digests, which costs no query. The deployed scheme uses one permutation for both.
- **The bound is on the extractor's failure.** The extractor returns a valid run or a collision of the fixed sponge. The share ε on which it returns a collision is a hypothesis of the second half of `V1RIdealSound`, and its running time is not bounded. `OpenSecurity.two_slot_ideal_sponge_collision` and `OpenCost.two_slot_ideal_extractor` state the two and are unproved.
- **The numbers.** At 2^64 queries of the adversary the closed form `rIdealError` is below 2^-54 up to 2^49 exported certificates a kind, above 2^-55 at every bound, and above 2^-54 at 2^50 a kind (`rIdealError_values`). The ideal verifier's own calls are inside the error: at 2^49 a kind it calls the permutation 6,667,579,248,451,171,334 times, between 2^62 and 2^63. A bound of 2^49 a kind covers the runs of at most 65 · 2^49 steps (`refreshCount_run`). That is not every run below q. One compiled step fails on at most an (N + 5,922) · 2^-120 share at N queries (`rCompiled_sound`).
- **The ideal verifier is not succinct.** It reads every exported certificate and calls the permutation at most 5,922 times for each (`rScheme_verifyCalls`, `rIdealCalls`).
- **No probability statement is proved for the deployed scheme.** Five things are proved of it. A satisfying assignment of its refresh circuit holds a certificate that verifies on Poseidon2 for the exported statement (`RDeployedSound`). The honest prover is accepted on Poseidon2 for every valid run below q (`V1RComplete`), and so is the prover as a function, with nine children and with ten (`V1RCompleteExplicit`, `V1RCompleteExplicitTen`). The whole final verifier is one counted computation that makes at most 129,153,736 permutation calls with nine children on every claim (`V1RVerifierCalls`). An accepted final proof holds at most 419,573,410 elements of ℤ_q with nine children (`V1RProofSize`). Deployed acceptance together with certificates that verify on Poseidon2 and open the export digests is acceptance by the certificate-checking verifier over the deployed systems at Poseidon2 (`V1RBridge`). That last event is not the event of `V1RIdealSound`: the circuits differ, and Poseidon2 is one fixed function and not a sampled σ.
- **A deployed claim accepted with no certificates is outside every theorem.** The deployed final verifier never reads the exports, and no claim turns an accepted deployed claim into the certificates that `V1RBridge` takes.
- **What stays constant, with its numbers.** Constant means independent of the run's length. It does not mean small. One deployed final verification makes at most 129,153,736 permutation calls with nine children and 129,153,838 with ten (`V1RVerifierCalls`, `V1RVerifierCallsTen`, `rVerifierCalls_values`). Each total is a query bound of one computation, `VariantR.verifierM`, on every claim and on every answer to a query. That computation is the deployed final verifier: on every function O and every claim, `RAccepts` holds on O exactly when the proposition it returns holds, with the fixed sponge's permutation answering its calls of the fixed sponge and O its calls of the certificates' permutation (`rAccepts_iff_verifierM`, `queryBound_verifierM`). The total has three parts.
  - The certificate checks call the certificates' permutation at most 129,152,006 times on every claim, almost all of them the two deciders', 64,570,081 each (`rClaimCalls`, `rCompiled_decideCalls`). This is a query bound of a computation.
  - The digests call the fixed sponge at most 637 times for every final proof whose pending lists are within the cap: 335 for the state hash with both lattice accumulators' digests, 130 a kind for a pending chain and 21 a kind for a hash accumulator's digest (`rDigestCalls`). This is a query bound of a computation, and the verifier reads the fixed sponge through those digests and the last fold's verifier alone (`rAccepts_iff_with`).
  - The last fold's verifier calls the fixed sponge at most 1,093 times with nine children and 1,195 with ten, on every fold proof and every two digests of 4 elements (`foldM`, `queryBound_foldM`, `rFoldCalls`). The number is the refresh fold's transcript (`refreshStepCalls`), and a light fold's is 180 (`stackStepCalls`). The fold verifier decodes a proof into its typed fields before any call, so a proof of another length than its kind's, or one that does not decode, is rejected with no call of the transcript. This is a query bound of a computation too.
  - What the count leaves out. The computation returns a proposition and not a Boolean: the lattice final check and the match of the final proof with the digests read neither permutation and are not run as a program. The bound counts calls and not the work between them, so it is not a running time. The count is of the queries of `VariantR.verifierM` and nothing else. A program that runs the check also does the following, read from the definitions, and none of it is a counted query.
    - It derives the commitment key from the seed with SHAKE128: 17 × 2^20 ring elements (`deriveKey`, which the lattice final check `finalCheck` reads).
    - It runs the lattice decider on each of the two slot witnesses in full: the commitment equation A·w = cm, the claim rows and the norm bound (`laneDecide`).
    - It computes each kind's parameter digest, a Poseidon2 hash of the seed, the kind's whole constraint system and its layout words (`ppDigest`, read as the key `ppElems`). These are calls of the fixed sponge's permutation, and `VariantR.verifierM` takes the key as given. `VariantR.keyedVerifierM` computes it first and is counted: ⌊(n − 1)/12⌋ + 1 calls a kind for a digest input of n elements, 10 and the constraint system's words and the layout words (`queryBound_keyM`, `queryBound_keyedVerifierM`, `V1RKeyedVerifierCalls`). The term grows with the constraint system and so with the application's block. The constraint system's words are at most 170 and three for each term of the kind's rows and of the block's, where a row's terms are those of its four linear forms and one for each form's constant. So a kind's digest takes at most ⌊(179 + 3T + layout words)/12⌋ + 1 calls for T such terms (`length_ccsWords_rStepIVC_le`, `V1RKeyedVerifierTerms`, `V1RKeyedVerifierTermsTen`). T has no number for the reference block or any other: the size theorems of the step circuits count rows and columns, and a form's terms are not bounded by a constant, because gadgets return sums of their columns and add such sums with no row. The digest is a constant of the parameter set, so a verifier can compute it once and keep it.
    - It derives the sponges' tags with SHAKE256 (`Duplex.tag`).
    - It runs the fold verifier's sum-check and recombination checks (`laneHolds`, `laneRefreshHolds`).
    - It does the algebra of the compiled verifier and of the two hash deciders between their calls.
    - It compares the fresh instance's output with the state hash and checks that the step count is below q.
- **The final proof's size.** An accepted deployed final proof holds at most 419,573,410 elements of ℤ_q with nine children and 419,574,638 with ten, whatever the number of steps (`V1RProofSize`, `V1RProofSizeTen`, `proofElems_le_of_rAccepts`). That is about 3.126 GiB at 8 bytes an element (computed by `paper/checks/refresh_certificate_costs.py`). The certificate part is at most 285,338,912 elements (`rFinalElems`): for each kind at most 64 pending public inputs of 8 elements, one tail certificate of 62,360, and one accumulator of 248 with its witness of 142,606,336, a word on 2^25 points and a message of 2^21 entries over the challenge field. The rest is the lattice part, 134,217,728 elements of it the two slot witnesses. The verifier reads all of it. The bound holds because both final verifiers reject a pending list longer than the cap (`Final.Short`) and the compiled verifier rejects a path that does not have its tree's height. It is a bound for accepted claims. An accumulator and its witness are counted through injective encodings, a certificate field by field of its type, and the lattice part through the two-slot scheme's own encodings in 8-byte words. No encoding of the whole proof is given, so the number counts elements and is not the length of a serialization. No claim bounds the verifier's work between calls, and no claim is about zero knowledge.
- **The non-vacuity targets name the run and the honest claim.** For each number of steps, `V1RIdealNonVacuous` and `V1RCompleteNonVacuous` give a valid run of the reference application and say that the verifier accepts the claim of the honest prover of `V1RIdealComplete` and `V1RComplete` for it, on every choice of the lattice prover's layouts. That prover's certificates are chosen among those that exist. `V1RIdealExplicitNonVacuous` and `V1RCompleteExplicitNonVacuous` say the same with nine children for the provers as functions, and `V1RIdealExplicitNonVacuousTen` and `V1RCompleteExplicitNonVacuousTen` with ten. The ideal one adds that the ideal proof holds one exported certificate for each refresh fold.
- **An honest adversary within the query bound.** `V1RIdealHonest` gives, with nine children and for every choice of lattice layouts, a computation of the type that `V1RIdealSound` quantifies over, and `V1RIdealHonestTen` gives one with ten children for `V1RIdealSoundTen`, with the same numbers. It makes at most 6,644,395,846,137 queries, which is below 2^43, and on every permutation it returns the claim of `rProveIdeal` for one valid run of 66 steps of the reference application. The count is 69 · 96,295,591,973: one starting accumulator and one certificate, 64,570,081 + 96,231,021,892 calls, charged to each of the 66 steps, to the final proof and to each kind's default certificate (`rComputes_proveIdeal`). The ideal final verifier accepts that claim on every permutation at the bound of 2^49. The claim's proof holds one exported certificate of the light kind and none of the refresh kind: a run of 66 steps has one refresh fold, the first of the light chain, so this adversary passes one refresh of one kind and no later one. `V1RIdealHonestExtracts` states `V1RIdealSound` of that same computation, in one statement with its claim and its acceptance, and `V1RIdealHonestExtractsTen` does so with ten children: on all but a share below 2^-54 of the permutations the extractor returns a valid run or a collision of a fixed sponge. Neither says that the extractor returns the run. `V1RIdealHonestRun` adds what the run is: the run of 66 steps is the only valid run of that length from its initial state (`validRun_unique`, from `chainApp_witness_unique`: a witness that satisfies the reference block is the one that the step's input determines), so on those permutations the extractor returns the list of the run's own application witnesses or a collision of a fixed sponge. Equal is the whole of a history outcome, which holds the steps' application witnesses and nothing else. For that computation the statement leaves the collision open: its trace is not known, so no theorem says that the assignments the extractor decodes from it are the honest ones. `V1RIdealHonestExact`, and `V1RIdealHonestExactTen` with ten children, exclude the collision for a second computation of the same claim. It makes at most 6,681,329,932,689 queries, still below 2^43: after the claim it recomputes leaf by leaf, for each of the 66 states of the honest prover and each kind, the fresh commitment of the certificate that the state holds, 2 · 66 · 279,803,686 = 36,934,086,552 queries more (`VariantR.exists_honest_adversary`, `rCommitCalls`). The ideal final verifier accepts its claim on every permutation, and on all but a share below 2^-54 of the permutations the extractor returns the list of the run's own application witnesses, not a collision and not another run (`VariantR.ideal_honest_explicit`). The share is that of the bad event of the checked certificates, which `V1RIdealSound` counts. Off it every checked certificate has a fresh root that the trace opens to words within the decoding radius of codewords. The trace holds the calls of the honest commitment, so those words are the honest codewords, the decoded assignments are the honest prover's, each step circuit's layout reads back the input that the prover wrote, and the walk returns the run (`CompiledStep.readFresh_freshCommit`, `idealExtract_fresh`, `idealStep_reads_with`, `VariantR.extractionWith_honest`). The warm-up calls are what the proof reads the honest codewords from. No theorem states the same of a computation of the honest claim without them. `V1RIdealHonestRunTen` is the statement with ten children. The computation is shown to exist and is not written out (`Computes`, `Computes.forward`). Its bound is that of recomputing a commitment for each challenge and each path, at most 96,231,021,892 calls a certificate (`rProveCalls`). It is not the cost of an efficient prover.
- **What the honest prover's commitments cost, and what is proved from below.** The computation that this prover's count uses, `SpongeTree.commitM`, hashes every leaf and every node of a tree once: 279,803,686 calls for a certificate's fresh commitment and 64,570,081 for its accumulator's, 344,373,767 together (`rCommitCalls`). At that count 2^64 calls hold 2^35 such pairs and not 2^36. That figure counts this prover's `commitM` and nothing else.
  - It is not a lower bound on computing a commitment. Equal leaves need one hash: the commitment to the zero word of any length is computed within 22 calls in the fresh tree and 17 in an accumulator's tree (`V1RCommitZero`). So the statement that every computation of a commitment makes as many calls as `commitM` is false.
  - What is proved from below (`V1RCommitLower`, from `SpongeTree.le_of_computes_commits`). A computation that returns, on every function on the sponge's states, the commitments to k words of n ≤ 3^16 rows makes at least k · n calls, when the rows of all the words differ: in their first 12 elements in the fresh tree, and as whole rows of 4 elements in an accumulator's tree. The tree's leaf tag differs from its node tag at the deployed tags (`certRoot_injective`), so the bound has no hypothesis on the tags. That bound is one call a row.
  - Every leaf call and every node above a row (`V1RCommitLowerAll`, from `SpongeTree.le_of_computes_commits_all`). When the rows also differ in their first 12 elements from the zero row, which pads a word below 3^16 rows, and k ≤ 2^200, the computation makes at least k · (6n + N) calls in the fresh tree and k · (n + N) in an accumulator's, with N = Σ_{l<16} ⌈n / 3^(l+1)⌉: the six calls of every row's hash of 65 elements, the one call of an accumulator's row, and one call for every node that has a row below it. At n = 3^16 these are 279,803,686 and 64,570,081 a word, the counts of `commitM`. Words that meet the hypotheses exist at every k ≤ 2^63 and n ≤ 3^16 (`V1RCommitLowerAllMet`), and on those words of 3^16 rows `commitM` makes no call that could be saved: their commitments are computed within k · 279,803,686 and k · 64,570,081 calls and within no fewer (`V1RCommitTight`). Below 3^16 rows `commitM` also hashes the nodes over padding alone, and no theorem says whether those calls can be saved. At n = 2^25 they are 218,103,818 and 50,331,658 (`rCommitLowerAll_values`). The proof answers every call of the trees with its own code on one function, so the bound on k leaves the capacity and the digest more values than the trees have contents and leaf calls (`SpongeTree.exists_coded`). The nodes over padding alone are not counted and cannot be: the padding rows are equal, so those nodes are one content a level, as in `V1RCommitZero`. No theorem gives the count for words with a row that has the zero row's first 12 elements.
  - Its scope. The bound is for a computation that is right on every function on the sponge's states and asks it forwards only. It is not a bound on the adversaries of `V1RIdealSound`, which query a permutation in both directions and whose claim has to be accepted on a share of the permutations only.
  - Its reach. Within 2^64 calls a computation of that kind returns at most 2^39 such commitments to words of 2^25 rows (`rCommitReach`, which is the arithmetic that k · 2^25 ≤ 2^64 gives k ≤ 2^39). This is not a bound on what an adversary of `V1RIdealSound` exports.
  - Nothing is proved about the number of certificates of an accepted claim. No theorem bounds from below the calls of a computation whose claim a final verifier accepts, on every permutation or on a share of them, and no theorem says that the words of a certificate meet the hypothesis on rows.
  - The 2^49 exported certificates a kind of `V1RIdealSound` are the range of a bound on adversaries: every computation of at most 2^64 queries that exports up to that many is covered. It is not a number that a prover is shown to reach, and no theorem says that none can. The honest prover written here stays far below it by its own count.
- **The honest prover is a function and not a program.** In `V1RComplete` and `V1RIdealComplete` the honest certificates are chosen among the accepted ones that exist (`VariantR.certifier`, from `compiled_complete`), and so is the opening that an ideal refresh circuit holds. `V1RCompleteExplicit` and `V1RIdealCompleteExplicit` with nine children, and `V1RCompleteExplicitTen` and `V1RIdealCompleteExplicitTen` with ten, state completeness for provers that choose nothing, `rProveAt` and `rProveIdealAt`, which are `rProve` and `rProveIdeal` with nine children. Each certificate is the output of `CompiledStep.prove`, with round messages interpolated at the nodes 0, …, 34 and codewords from the encoder of `rProver_encoder`, and a refresh circuit's certificate columns are those of the certificate of its fold. `#audit_explicit` (`tests/Meta/ExplicitAudit.lean`) walks every constant that the data of both provers reaches outside proofs and propositions: through this package, Mathlib, the other pinned dependencies and the toolchain, down to constructors and recursors. Types and proofs are not walked. It checks that none of those constants returns a witness of an existence statement or an element of a type known only to be nonempty. That is what "no chosen witness in the prover's data" means here: each value in the final proof is built from the prover's arguments by constructors, recursors and arithmetic, and none is taken from a proof that one exists. It does not mean that the prover runs. The provers do decide propositions by the excluded middle, in one place: the polynomial arithmetic of Mathlib builds finitely supported functions through `Finsupp.single`, `Finsupp.zipWith` and `Finsupp.onFinsetSupport`, which decide classically whether two exponents are equal and whether a coefficient is zero. The audit allows a classical decision inside those three definitions and nowhere else, and the list is pinned for both provers (`#audit_classical_arithmetic`). No definition of this package is exempted. The audit refuses the provers of `V1RComplete` and `V1RIdealComplete`, and `tests/Meta/ExplicitAuditNegative.lean` pins that it refuses a witness taken through `Set.Nonempty.some`, `Function.extend`, `LinearEquiv.ofBijective` or `Finite.equivFin`, and the least element that `sInf` finds in a set of naturals. The step's code is `LinearCode.extendOnCube`, which is built from the extension encoder alone (`extendOnCube_eq`), and the audit refuses `LinearCode.extend`, which the step no longer holds. The definitions are not marked computable, and no claim gives an executable prover or its running time. The encoder's 2^25 evaluation points are the powers of 2 (`rStepCode`). They are not a subgroup: q − 1 is 4 modulo 8 (`rModulus_twoAdicity`), so no claim gives a fast transform.
- **One compiled step serves both kinds, at each kind's transcript tag.** The refresh circuit holds the verifier of `rVerifierStep`, the compiled step on the system with no equation, and reads a kind's system through its dummy claim, which both kinds share (`rSystems_dummy`). The kinds differ in the capacity that a certificate's transcript starts from: the kind's element, 0 or 1, is added to its fourth element (`kindTag`, `rKindTags`). The circuit builds that capacity from the bit that names the kind and adds no row for it (`kindCap`), so its rows give acceptance by that kind's compiled verifier (`refreshMidFC_sound`), and the final verifier runs each kind's compiled verifier at that kind's tag. The two transcripts start from different states, and neither state is a tree's (`V1RTagSeparation`, `VariantR.KindsSeparated`). No theorem says that a certificate accepted for one kind is rejected for the other: that would be a statement about the permutation. Both kinds share the four tree capacities, so a tree's root or opening of one kind is one of the other. The soundness theorems do not use the separation: the chains and the deciders are per kind, the side state keeps one pending, accumulator and export digest for each kind, and the export hash absorbs the kind.
- **The default certificate is not circular.** The verifier block has no enable, so the refresh circuit holds an accepted certificate at the base step too. `rDefaultCert_verified` gives one on every function, from the completeness of the compiled step on the system with no equation, which is fixed before either step circuit.
- **Nothing rests on the lattice fold.** `V1RIdealSound` has no hypothesis on `Assumption1`, on the commitment key or on Module-SIS, and its outcome has no Module-SIS branch. Its security comes from the hash certificates, as in variant L.

### Limitations of variant R

Every limitation of variant R, once, with the Lean name that shows it or the open proposition that covers it. The sections above and below give the detail.

**What the soundness theorem is about.**

- **Soundness is proved for the ideal scheme alone.** `V1RIdealSound` is over the ideal step circuits and the final verifier that is given every exported certificate. The ideal refresh circuit has no verifier block, so it is a different circuit from the deployed one, with a different equation system (`idealRefresh_sized`, `rRefresh_sized`, `idealRefresh_saves`).
- **The model has two permutations.** A uniform σ answers the certificates' transcripts and trees, and the fixed Poseidon2 sponge computes the state hash and the pending, accumulator and export digests at no query. The deployed scheme uses one Poseidon2 for both (`V1RIdealSound`). `V1RTagSeparation` separates the states the two start from and nothing later.
- **The bound is on the extractor's failure, not on accepting a false claim.** A valid extraction is a valid run or a collision of a fixed sponge (`VariantR.IdealValid`, `TwoAccumulator.variant_r_ideal_knowledge_sound`).
- **The share ε of collisions is a hypothesis.** The form with no collision outcome takes it, and no theorem bounds it (`TwoAccumulator.variant_r_ideal_history_sound`, `OpenSecurity.two_slot_ideal_sponge_collision`).
- **The extractor's running time is not bounded** (`OpenCost.two_slot_ideal_extractor`).
- **The ideal verifier is not succinct.** It reads every exported certificate and calls the permutation at most 5,922 times for each (`rScheme_verifyCalls`, `rIdealCalls`).
- **The range of the bound.** Below 2^-54 at 2^64 queries up to 2^49 exported certificates a kind, which covers runs of at most 65 · 2^49 steps and not every run below q. The ideal verifier's own calls, between 2^62 and 2^63 at that bound, are inside the error (`rIdealError_values`, `refreshCount_run`).
- **Nothing rests on the lattice fold.** The theorem has no hypothesis on `Assumption1`, on the commitment key or on Module-SIS, and no Module-SIS outcome (`V1RIdealSound`).

**What is not proved of the deployed scheme.**

- **No probability statement.** Knowledge soundness of the deployed scheme is the open proposition `OpenSecurity.two_slot_recursion_transfer`. It cannot be proved in the permutation model, because the deployed refresh circuit computes the permutation.
- **A deployed claim accepted with no certificates is outside every theorem.** The deployed final verifier reads no export, and `V1RBridge` takes the certificates as given.
- **Nothing is proved about the certificates of an accepted claim.** No theorem bounds their number within a number of calls, and the 2^49 a kind is the range of a bound on adversaries, not a number that a prover is shown to reach or not to reach.
- **No zero knowledge.** No claim states it.

**What the cost claims count.**

- **Constant means independent of the run's length.** One deployed final verification makes at most 129,153,736 permutation calls with nine children and 129,153,838 with ten, on a proof of at most 419,573,410 and 419,574,638 elements of ℤ_q, about 3.126 GiB at 8 bytes an element (`V1RVerifierCalls`, `V1RVerifierCallsTen`, `V1RProofSize`, `V1RProofSizeTen`).
- **Calls, not work.** The bound counts the queries of `VariantR.verifierM`. It leaves out the key's derivation with SHAKE128, the lattice deciders on both witnesses, the parameter digest inside the key, which is a Poseidon2 hash, the tags' derivation with SHAKE256, the fold verifier's sum-check and recombination checks, the algebra between calls and the final comparisons ("What the count leaves out" above, and the docstring of `RVerifierCalls`).
- **A proposition, not a program.** `VariantR.verifierM` returns a proposition and not a Boolean, and it is not marked computable (`rAccepts_iff_verifierM`).
- **The size is of accepted proofs, in elements.** It is a bound for claims that the verifier accepts. No encoding of the whole proof is given, and a path step is counted as its sibling digests without its index (`proofElems_le_of_rAccepts`, `rFinalElems`).

**What is proved of the honest prover.**

- **A function, not a program.** `rProveAt` and `rProveIdealAt` choose nothing, and they are not marked computable. The audit's scope is the bullet "The honest prover is a function and not a program" above: no chosen witness in the data, with classical decisions inside three Mathlib definitions of polynomial arithmetic (`V1RCompleteExplicit`, `V1RIdealCompleteExplicit`, `tests/Meta/ExplicitAudit.lean`).
- **The other targets choose.** In `V1RComplete`, `V1RIdealComplete` and the non-vacuity targets that name them, the certificates are chosen among the accepted ones that exist, and so is the opening of the ideal layout that `V1RIdealSound` extracts through (`VariantR.certifier`, `rIdealLayout`).
- **The honest adversary is shown to exist, with a naive bound.** `V1RIdealHonest` gives a computation that is not written out, of at most 6,644,395,846,137 queries. Its count recomputes a commitment for each challenge and each path. Its run of 66 steps passes one refresh of the light kind and none of the refresh kind (`Computes`, `rComputes_proveIdeal`).
- **The lower bound is on commitments, for one kind of computation.** `V1RCommitLower` and `V1RCommitLowerAll` are for a computation that is right on every function and asks forward queries only, on words whose rows all differ, and for the second also differ from the zero row in their first 12 elements. They are not bounds on the adversaries of `V1RIdealSound`.
- **No fast encoder.** The code's 2^25 evaluation points are the powers of 2 and are not a subgroup (`rStepCode`, `rModulus_twoAdicity`).

**Facts of the construction.**

- **The kinds are separated in the transcript's first state alone.** Each kind's certificate transcript starts from its own capacity, in the compiled steps, the refresh circuit and the final verifier (`kindTag`, `VariantR.KindsSeparated`). Both kinds share one compiled step otherwise, and the four tree capacities (`rSystems_dummy`, `rKindTags`). No theorem says that a certificate accepted for one kind is rejected for the other.
- **The separation of tags is of first states.** The deployed instance fixes the five tags of a certificate (`rCertTags`): a tag of the parameter words in two capacity elements and the hash's index in the third, where a hash that starts from `Duplex.rootOf` has 0. The tag names the hash and does not carry its input and output sizes, unlike the tags of DR-008. So the five differ from each other and from every hash that starts from a tag of two elements (`V1RTagSeparation`). Nothing is said of a state that a hash reaches after its first call, so this is not independence of the hashes on one permutation. The key digest and the other hashes of the scheme keep 0 in the third and fourth elements and are separated from each other by their tags of two elements, on which no theorem is stated.
- **The seed is in the parameter words of the deployed instance, and the bound stays an average.** Every v1 target of variant R is at the parameter words `rWords`, a base list and then the seed's bytes, with the seed keying the commitment key (`AtDeployed`, `V1RTransferPremises`). The two open propositions with a seed are about such a family. A deployment fixes one seed, and their bounds are averages over seeds.

**The four open propositions.** None is assumed by a theorem. "What remains open" below states each.

- `OpenSecurity.two_slot_recursion_transfer`. The error of the compiled steps is free and ε is tied to no error. The encodings of claims are parameters. The bound is an average over seeds. It is a knowledge assumption and is not falsifiable. Its collision outcome is between absorbed inputs but does not ask that state inputs are in range.
- `OpenSecurity.two_slot_ideal_sponge_collision`. No theorem bounds how many seeds share a tag under SHAKE256. It asks more than the extraction needs, as above. Nothing is claimed at δ = 0, and no theorem composes it with the first proposition.
- `OpenCost.two_slot_ideal_extractor`. The encodings are parameters, and it has content only for an output encoding that determines the extraction. The layouts and the corrector may be any functions.

**Variant L's collision item is degenerate.** `OpenSecurity.two_slot_sponge_collision` of variant L is stated for a fixed instance with no seed. A machine that holds one collision in its control wins on every tape, so the proposition can hold only for profiles that allow no such machine, and no theorem says which those are.

### Compressed slot check, variant R

[TwoAccumulator/SlotCompression.lean](TwoAccumulator/SlotCompression.lean) puts DR-028's compression argument in place of the two lattice slot witnesses of variant R's final proof (DR-043). It is one argument with a running claim and a table for each slot.

- `TwoAccumulator.slot_final_check_relation` states what the two-slot final check asks of each slot witness: the opening under the key, the linear equation at the accumulator's carried point, which is in the quadratic extension, and the infinity norm at most `limit K d` at the slot's depth d, exactly.
- `TwoAccumulator.slot_bound_by_depth` gives the bound, (K + 1 + d) · 128, at most 9,600 for at most 10 children at a depth of at most 64. At the cap it is 9,472 with 9 children and 9,600 with 10 (`V1RSlotCompression`, `V1RSlotCompressionTen`).
- `TwoAccumulator.slot_compression_knowledge_ideal` bounds by Q · ε, with ideal Akita openings, the probability that a prover with Q queries makes the verifier accept a running instance whose slices of W fail the two-slot final check.
- `TwoAccumulator.slot_compression_knowledge` gives Q · ε + εAkita with Akita's openings, under DR-028's `AkitaKnowledge` stated for this game as the hypothesis `akita`.
- `TwoAccumulator.slot_compression_accepts_witnessed` shows that a claim accepted by `VariantR.CompressedAccepts` has slot witnesses with which `VariantR.RAccepts` accepts it, or holds a slot result that is `SlotForged`. It is a case split on a field of the claim and has no probability: `CompressedAccepts` does not run the game's verifier, and `slot_compression_knowledge` bounds `SlotForged` as an event of the game's own experiment, not the chance that an adversary writes a forged result into a claim.
- `TwoAccumulator.slot_compression_complete` is completeness at the level of the claims.
- `TwoAccumulator.slot_compression_error` gives ε = 2^-121 at v1's shapes for a well-formed layout. DR-028's number `CompressLaneError` does not cover a slot's 2^26 cells and bound of up to 9,600.
- `TwoAccumulator.slot_compression_run_knowledge_ideal`, `slot_compression_run_knowledge` and `slot_compression_run_complete` ([TwoAccumulator/CompressionRuns.lean](TwoAccumulator/CompressionRuns.lean)) are for `VariantR.finalGame`, the final verifier that runs the slot argument: Q · ε and Q · ε + εAkita for accepting a claim that `RAccepts` rejects, and acceptance of the honest prover except with `Verifier.completenessError`, which is not zero and has no number here. Use them in place of `slot_compression_accepts_witnessed` (`V1RSlotCompressionRun`, `V1RSlotCompressionRunTen`).

Limitations. The hypothesis `akita` is an assumption and εAkita has no number: Akita's extractor rewinds in the classical random-oracle model, so εAkita is a term of its own and no claim adds it to a count of permutation queries. `V1RIdealSound` does not read the lattice final check, so this argument is defence in depth and changes no probability proved of variant R. The honest prover is accepted except with `Verifier.completenessError`, which no claim bounds by a number, and no claim bounds the size of a compressed proof: the two witnesses that leave are 134,217,728 elements (`rSlotWitnessElems`), and the argument's bytes are not measured at this shape (DR-043, section 5).

### Direct close, variant R

[TwoAccumulator/DirectClose.lean](TwoAccumulator/DirectClose.lean) covers the direct close of DR-044: a final proof and a final verifier for variant R with no tail certificate, no accumulator codeword and no lattice witness. The step circuits and the per-step scheme are those of variant R, unchanged. It is the statement that the compression game of DR-045 proves (next subsection).

Under the direct close nothing that the final verifier accepts depends on the lattice commitment. A fold verifier whose accumulator is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone. The scheme as closed this way is hash-based, with a lattice fold that gives no assurance, unless the optional slot check of DR-043 is added.

- **The final proof.** The last running instance and side state; each kind's pending steps, at most the cap, and the last step, each with its public input and its full circuit assignment; and for each kind with a hash accumulator, the accumulator, the message of its codeword and the Merkle paths of the positions that the kind's spot-check decider opens (`DirectClose`, `DirectCloseProof`).
- **The clear final verifier.** `VariantR.DirectCloseAccepts` checks that these open the state hash and the pending and accumulator digests, that each uncertified step's circuit is satisfied by its assignment at its public input, that the last public input's output half is the claimed state's hash, the depth caps and n < q, and it decides each kind's hash accumulator at the opened positions (`CompiledStep.spotDecideM`). It runs no fold verifier and no lattice decider.
- **The ideal final verifier.** `VariantR.DirectCloseIdealAccepts` is the clear one and is also given each kind's exported certificates in full, as `VariantR.IdealAccepts` is. `TwoAccumulator.direct_close_ideal_accepts_iff` states that it accepts exactly when the clear one does and the certificates are within the bound, verify and open the export digests.

The claims.

- `TwoAccumulator.direct_close_ideal_knowledge_sound` bounds the share of the permutations on which the ideal direct close accepts and the extractor `directExtractionOf` returns neither a valid run nor a collision of a fixed sponge by `directError`, at the adversary's and the verifier's queries. The error has each kind's step error once, the tree escapes and each kind's spot-check error once. The extractor is the walk of the ideal scheme started from the uncertified steps' assignments, a function of the trace and the claim.
- `TwoAccumulator.direct_close_ideal_history_sound` is the form with no collision outcome, under a bound ε on the share with a collision.
- `TwoAccumulator.direct_close_complete_explicit` and `TwoAccumulator.direct_close_ideal_complete_explicit` state that both verifiers accept the honest prover `proveDirectWith`, a function of the run.
- `TwoAccumulator.direct_close_accepts_iff_verifier` states that the clear verifier is the counted computation `directCloseVerifierM`, `TwoAccumulator.direct_close_verifier_calls` bounds its permutation calls by `directCloseCalls`, and `TwoAccumulator.direct_close_proof_size` bounds an accepted proof by `directProofBound` elements.

At the deployed instance, with 9 and with 10 children (`tests/V1R/`).

| Target | File | Statement |
|---|---|---|
| `V1RDirectCloseSound`, `V1RDirectCloseSoundTen` | `tests/V1R/TwoSlotRDirectCloseRun.lean`, `TwoSlotRDirectCloseTen.lean` | Knowledge soundness of the ideal direct close with 134 opened positions a kind: below 2^-54 of the permutations at 2^64 queries and at most 2^49 exported certificates a kind, above 2^-55 at every export bound, and the form with ε |
| `V1RDirectCloseIdealComplete`, `V1RDirectCloseIdealCompleteTen` | same | The ideal direct close accepts the honest prover on every function on the sponge's states, and the prover hands one certificate for each refresh fold |
| `V1RDirectCloseComplete`, `V1RDirectCloseCompleteTen` | same | The clear direct close of the deployed circuits accepts the honest prover on Poseidon2 |
| `V1RDirectCloseIdealNonVacuous`, `V1RDirectCloseNonVacuous`, and `…Ten` | same | Both hold on the reference block for a run of every length in range |
| `V1RDirectCloseVerifier`, `V1RDirectCloseVerifierTen` | `tests/V1R/TwoSlotRDirectCloseVerifier.lean` | The clear verifier is the counted computation; one verification makes at most 1,403,359 permutation calls; an accepted proof holds at most 287,366,797 elements of ℤ_q |
| `V1RDirectCloseTransferPremises`, `V1RDirectCloseTransferGives` | `tests/V1R/TwoSlotRDirectCloseTransfer.lean` | The eight hypotheses of the open proposition `OpenSecurity.two_slot_direct_close_transfer`, the seven of `two_slot_recursion_transfer` and that each decider opens at least 134 positions, hold at the deployed instance, and there it holds exactly when its conclusion does |

The numbers. 134 positions are the least for which the closed form `rDirectError` is below 2^-54 at 2^64 queries and 2^49 exported certificates a kind; at 133 it is above 2^-54 (`rDirectError_values`). It is the least for this closed form, and the step-error terms of the bound, not the spot term, set the level 2^-54. A decider makes 701,361 calls and the digests 637 (`rSpotCalls_values`, `rDigestCalls`). The two deciders' capacities differ from each other, from a certificate's five capacities and from `Duplex.rootOf` of every tag (`directCloseRoot_injective`, `directCloseRoot_ne_certRoot`, `directCloseRoot_ne_rootOf`).

Limitations.

- **Soundness is proved for the ideal scheme alone**, as for variant R: ideal refresh circuits, a final verifier that reads every exported certificate, and a random permutation for the certificates and the two deciders. Knowledge soundness of the deployed step circuits with the clear direct close is the open proposition `OpenSecurity.two_slot_direct_close_transfer`, unproved for every error below one. Its heuristic step now also covers the drawing of the opened positions on Poseidon2.
- **The lattice fold gives no assurance.** The final verifier does not run the last fold and opens neither lattice accumulator. Each step circuit runs the fold verifier of the step before it, but an accumulator that is never decided binds nothing, so that check adds nothing to what is proved or assumed. The theorem has no hypothesis on the lattice fold, as `V1RIdealSound` has none. DR-043's compressed slot check is the optional full check.
- **No zero knowledge.** The final proof holds up to 129 assignments in the clear.
- **The bound is on the extractor's failure**, collisions of the fixed sponges are outcomes, the share ε is a hypothesis, and the extractor's running time is not bounded.
- **The call count is of permutation calls.** It leaves out the evaluation of the constraint system on up to 129 assignments of 2^21 elements, the encoding of each message at the opened positions, the accumulators' claims, the parameter digest and the tags (`RDirectCloseVerifier` lists them).
- **No size of an Akita argument is a theorem.** The 75 to 80 KB of the live benchmark is a measurement for another statement. DR-045 counts the output outside the opening and compares it with measured openings.

### Compressed direct close, variant R

[TwoAccumulator/DirectCloseCompression.lean](TwoAccumulator/DirectCloseCompression.lean) covers the compression game of DR-045, which puts one Akita argument in place of the clear final proof of the direct close. The game is `DirectCloseCompression.game`: the statement and a first table with each accumulator's message and the coefficients of its interpolant; a consistency point; a main table with the uncertified steps' assignments, the paths and the opened symbols; a batching challenge; a sum-check for each accumulator's bundled-system claim; and DR-034's direct game on both tables with one opening.

Under the direct close nothing that the final verifier accepts depends on the lattice commitment. A fold verifier whose accumulator is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone. The scheme as closed this way is hash-based, with a lattice fold that gives no assurance, unless the optional slot check of DR-043 is added. The game compresses that verifier and adds nothing for the lattice fold.

- `TwoAccumulator.direct_close_compression_reduction` gives `DirectCloseAccepts` for the clear claim of the two tables from five parts, check by check. The opened positions are the spot-check decider's own draw from the accumulator and its whole message, and the verifier's view holds them. A verifier that holds a commitment and not the message cannot compute them, so this game models a verifier that is given the positions. The game with drawn positions, below, supersedes it as the model of a succinct verifier.
- `TwoAccumulator.direct_close_compression_knowledge_ideal` bounds by Q · ε, with ideal openings, the probability that the verifier accepts two tables whose clear claim the clear verifier rejects.
- `TwoAccumulator.direct_close_compression_knowledge` gives Q · ε + εAkita under `OpeningKnowledge` for this game and the event `CloseForged`.
- `TwoAccumulator.direct_close_compression_composed` and `direct_close_compression_composed_real` compose the game with a bound δ for the clear verifier: Q · ε + δ, and Q · ε + δ + εAkita.
- `TwoAccumulator.direct_close_compression_complete` is completeness at the level of the claims.
- `TwoAccumulator.direct_close_compression_no_accumulator` states that with no hash accumulator the argument is DR-034's direct game and neither challenge has a bad value.
- `TwoAccumulator.direct_close_compression_output_count` and `direct_close_compression_output_cases` count the final output outside the commitments and the opening: 985 elements of ℤ_q for one step, 1013 + 8m before the first refresh (1,533 at 65 steps), and 1019 + 1224a + 8m past it (4,499 with both accumulators and 129 steps).

At the deployed instance (`tests/V1R/TwoSlotRDirectCloseCompression.lean`): `V1RDirectCloseCompression` and `V1RDirectCloseCompressionTen` give ε ≤ 2^-119 for sizes of at most 300, for the deployed and the ideal step circuits and on every permutation, and `V1RDirectCloseCompressionDeployed` states the deployed circuits under two named hypotheses, `OpenSecurity.two_slot_direct_close_transfer` and `OpeningKnowledge`, and a setup of the game, which no theorem constructs and which is a third hypothesis. Its two conclusions are about two experiments, one over a sampled seed and the machines' tapes and one over the game's coins at a fixed seed, and no theorem links them.

Limitations.

- **No setup of the game is constructed.** The register's binding to the two tables (`DirectCloseCompression.binds`), the bundled sum-check's true rounds and the code's evaluation form are fields of the setup and so hypotheses of every theorem. The sizes of the three cases are a layout of DR-045 and not those of a constructed register.
- **The composition is one inequality for the ideal step circuits, in a new experiment.** δ is still a hypothesis of `direct_close_compression_composed_real`, whose probability fixes the permutation and counts no query. `TwoAccumulator.direct_close_composed_extraction` ([TwoAccumulator/CompressionRuns.lean](TwoAccumulator/CompressionRuns.lean)) joins the game and the ideal direct close in one experiment over a uniform permutation and the coins: `queries · ε` plus `directError` at the experiment's queries and the ideal verifier's calls (`V1RDirectCloseComposed`, `V1RDirectCloseComposedTen`). The counted queries are the experiment's, which are the prover's: `Interaction.Plays` counts no query as a move of the game, and the game's verifier asks none. `TwoAccumulator.oracle_experiment_fixes_coins` is the step that fixes the coins. Scope: the event `ExtractionFails` covers provers whose output carries exported certificates that verify, which the game does not bind. It bounds such outputs from which no run is extracted, and it is not a bound on accepting a false statement. The register is idealised: the theorem takes a setup on every permutation, and binding Merkle openings on a uniform permutation needs lanes with oracle gates. The deployed register is on fixed Poseidon2, where the statement is the open proposition `OpenSecurity.two_slot_direct_close_transfer`.
- **εAkita has no number**, Akita's extractor rewinds in the classical random-oracle model, and εAkita is never added to a count of permutation queries. In this game and the compact game the hypothesis also carries the step from positions computed from the message to positions that a verifier with a commitment can have. The game with drawn positions removes that from the hypothesis.
- **Completeness of the run holds for a complete register.** `TwoAccumulator.direct_game_complete` gives probability 1 for DR-034's direct game on a table that clears the register, and `TwoAccumulator.direct_close_game_complete` for this game and the honest prover, under `RegisterComplete`, the converse of `binds` (`V1RDirectCloseGameComplete`, `V1RDirectCloseGameCompleteTen`). No setup is constructed, so `RegisterComplete` is proved for none.
- **No zero knowledge, and the lattice fold is not decided.**

#### The compact game

[TwoAccumulator/DirectCloseCompact.lean](TwoAccumulator/DirectCloseCompact.lean) covers the compact game of DR-045, section 9: `DirectCloseCompact.game`, which shows the same five parts of the same two tables with fewer bytes outside the opening. One sum-check runs for every lane of the register and for both kinds' bundled claims, whose coordinates over the opening field are mixed by one challenge; each round sends an encoded message; the verifier reads the evaluation point, the bundling point and the claimed bundled value of each accumulator's instance and nothing else of it; and the prover's two messages are cells from which the two tables are decoded. There are two committed groups, one for everything committed before the challenges and the main table. The reduction to the clear verifier is `direct_close_compression_reduction`, unchanged.

- `TwoAccumulator.direct_close_compact_knowledge_ideal` and `direct_close_compact_knowledge` give Q · ε with ideal openings and Q · ε + εAkita under `OpeningKnowledge` for this game and the event `CloseForged`.
- `TwoAccumulator.direct_close_compact_composed` and `direct_close_compact_composed_real` compose the game with a bound δ for the clear verifier.
- `TwoAccumulator.direct_close_compact_composed_extraction` joins the compact game and the ideal direct close in one experiment over a uniform permutation and the coins, with the bound queries · ε + δ, as `direct_close_composed_extraction` does for the first game.
- `TwoAccumulator.direct_close_compact_complete` is completeness at the level of the claims, and `direct_close_compact_no_accumulator` states that with no hash accumulator no challenge is bad and the side claim is the zero sum from zero.
- `TwoAccumulator.direct_close_compact_bundle_rounds` proves, with no hypothesis, that the bundled sum of a CCS has true rounds of degree at most one more than its longest term, starting at the bundled sum.
- `TwoAccumulator.direct_close_compact_output_count`, `direct_close_compact_output_cases` and `direct_close_compact_output_breakdown` count the output outside the commitments and the opening: 479 elements of ℤ_q for one step; 391 + 14·index + 4·main before the first refresh, 601 to 605 at 2^7 slots; 679 + 224a past it, 903 with one accumulator and 1,127 with both. At 8 bytes an element: 3,832, 4,808 to 4,840, 7,224 and 9,016 bytes.

At the deployed instance (`tests/V1R/TwoSlotRDirectCloseCompact.lean`): `V1RDirectCloseCompact` and `V1RDirectCloseCompactTen` give ε ≤ 2^-119 for sizes of at most 300, and `V1RDirectCloseCompactDeployed` states the deployed circuits under the same two named hypotheses and a setup of the compact game that is not constructed, with the same two unlinked conclusions. `rCompactField` and `rCompactBundle` prove two parts of the setup there: the generator of the code's points, the coordinates of F_{q^4} over F_{q^2} and 2 ≠ 0; and the true rounds of each kind's bundled sum.

Limitations. Every limitation above holds of the compact game, the scope of the composed experiment and the model of the positions among them.

- **No theorem says that the compact game accepts the honest prover.** Completeness of its run is not proved: the one sum-check with a side claim and the scalar main sum-check have no completeness theorem.
- **No setup of the compact game is constructed.** Its batch, the form of each bundled sum at the sum-check's point (`bundle_end`) and the register's binding to the two tables (`DirectCloseCompact.binds`) are hypotheses of every theorem. The counted shapes are a layout of DR-045 and not those of a constructed register.
- **Sizes of the compact game: not every run is inside 80 KB.** One step is about 73.6 KB and runs of up to 7 steps about 78.8 KB. At the cap before the first refresh the total is 79.7 to 80.6 KB; the 80.6 KB is for one committed group, 75.3 KB of opening and 0.47 KB of commitment with 4.8 KB outside. Past the first refresh it is about 82.6 KB with one accumulator and 84.4 KB with both by this count, and about 82.7 KB and 84.4 KB by the count of the constructed setup, which sends 4 elements more (DR-045, section 12). Every one of these totals, the one-step total included, is the count of a specified layout plus a measurement of Akita's commitments and opening alone, on synthetic dense tables, on a probe branch. No argument is built or measured as a whole, for one step or for more, and no constructed register backs the layout.
- **Under the direct close nothing that the final verifier accepts depends on the lattice commitment.** The compact game compresses the same verifier and adds nothing for the lattice fold.
- **Sizes of the first game.** For the game of `DirectCloseCompression`, not the compact one: with the measured commitments and opening one step is about 77.6 KB by the count, inside 75 to 80 KB; 65 steps are about 88.5 KB as the game sends its messages, and a run past the first refresh about 111.4 KB. The best extrapolation with shared lanes is 83.3 to 84.4 KB, above the target (DR-045, section 6). These are counts plus the same measurement of Akita's part alone. No argument is measured as a whole, and nothing is implemented in Rust.

#### The game with drawn positions

[TwoAccumulator/DirectCloseCoin.lean](TwoAccumulator/DirectCloseCoin.lean) covers the game of DR-045, section 10: `DirectCloseCoin.game`, the compact game in which the verifier draws the opened positions as coins after the first message. It corrects the model of the two games above, whose verifier's view holds positions computed from the whole accumulated message. Here the view (`CompactView.at`) is a function of the first message's opening and the coins. The game concludes the relaxed predicate `DirectCloseRelaxed`, every check of the clear final verifier with the decider's checks at given positions, and `SpotChecked`, nearness of each message to the word that the first message declares under the root. It does not conclude `DirectCloseAccepts`, which fixes the positions by a sponge over the message and stays the statement of the uncompressed scheme. A register should target the setup `DirectCloseCoin`; `DirectCloseCoin.toCompact` gives the compact game's setup from it.

- `TwoAccumulator.direct_close_coin_spot_count` is the spot check as a count for one fixed word: the draws at whose every position two far words agree have density at most `spotShare`. No sponge and no query is in the statement.
- `TwoAccumulator.direct_close_coin_near` gives a near accumulator from accepted openings at given positions that are spot-checked against the word under a fixed root, off the escapes of the accumulators' tree.
- `TwoAccumulator.direct_close_coin_reduction` gives `DirectCloseRelaxed` from the parts at given positions, check by check.
- `TwoAccumulator.direct_close_coin_knowledge_ideal` and `direct_close_coin_knowledge` give Q · ε with ideal openings, the positions' draw inside ε, and Q · ε + εAkita under `OpeningKnowledge` for this game.
- `TwoAccumulator.direct_close_coin_complete` is completeness at the level of the claims.
- `TwoAccumulator.direct_close_coin_composed_knowledge` and `direct_close_coin_composed_knowledge_real` join the game and the ideal direct close at given positions in one experiment over a uniform permutation and the coins: `queries · ε + coinError`, and `+ εAkita` under `OracleRestoreKnowledge`. The game is the one whose first message carries a list of the experiment's permutation queries (`DirectCloseCoin.withLog`), from which the declared word is read (`wordUnder`), and the experiment is a run with legal positions on every permutation (`Interaction.Restores` with `DirectCloseCoin.LogLegal`). The event `CoinExtractionFails` does not mention the declared word. `coinError` has no squeeze term and does not depend on the number of positions: the spot check is paid once for each restoration of the game, inside `queries · ε`, and not once for each permutation query.
- `TwoAccumulator.direct_close_coin_restores_anchored` is the game half on any one function, Poseidon2 with its inverse among them: a run with `LogLegal` positions of the game with the list ends in an accepted transcript that lacks the relaxed predicate, `SpotChecked` or `WordAnchored` with probability at most `queries · ε`. No permutation is sampled.
- `TwoAccumulator.direct_close_coin_anchored_extraction` is the extraction half over a uniform permutation, with no setup and no game: every experiment of at most n queries has `AnchoredExtractionFails` with probability at most `coinError`. `AnchoredExtractionFails` is `CoinExtractionFails` together with the relaxed predicate, `SpotChecked` and `WordAnchored`.

At the deployed instance (`tests/V1R/TwoSlotRDirectCloseCoin.lean`): `V1RDirectCloseCoin` and `V1RDirectCloseCoinTen` give ε ≤ 2^-119 at 134 positions for sizes of at most 300; `V1RDirectCloseCoinComposed` and `V1RDirectCloseCoinComposedTen` give `queries / 2^119 + rCoinError` with `rCoinError` below 2^-54 at 2^64 queries and 2^49 exported certificates a kind; and `rSpotDraw_values` shows that the positions' draw of both kinds is at most 2^-119 from 132 positions, above it at 131, and at most 2^-121 at 134. So 134 is no longer the least count in this game: 132 is, for a positions' draw no larger than the other draws, and the deployed 134 are kept.

Limitations.

- **The composed bound covers runs with legal positions.** `CoinExtractionFails` covers experiments whose output carries certificates that verify, and no longer asks `WordAnchored`: `DirectCloseCoin.restores_anchored` proves it for every run with `LogLegal` positions. Legality asks that the list in each named first message is a prefix of the queries asked so far, and that each accumulator's root is `RootFixed` on the list. Both restrict the experiment. The first is met by an experiment that lists its own queries (inferred; no lemma lifts a run of the game without the list). The second is a restriction on the prover and not a consequence of the first: an experiment that names a root that none of its queries fixes is not covered, and `RootFixed` for an arbitrary prover is not proved. One added query that reads the root as a child would give it (DR-045, section 10; not proved). As for the games above, the event is not a bound on accepting a false statement, and the register is idealised.
- **The hypothesis on Akita is `OracleRestoreKnowledge`.** The experiment with ideal openings that is assumed of the Akita argument must be `Interaction.Restores` with `LogLegal` positions on every permutation. No theorem proves it, and εAkita has no number.
- **No theorem compiles the coins by Fiat–Shamir.** A deployed argument derives the positions from the transcript after the first commitment, and a prover can grind over first commitments. The model pays ε for each restoration, so `queries · ε` is the grinding term. No number is claimed for the compiled argument.
- **Two setups are constructed**: one for a claim with no hash accumulator, on every function `O`, on which the game accepts what the clear final verifier accepts, and one for a run past its first refresh, on Poseidon2 alone (next two sections). The second accepts the honest run and every accepted claim whose accumulators' roots commit to the codewords of their messages, which is a hypothesis for a claim that is not the honest run's. Its register does not bind the declared word, and no setup with a hash accumulator is constructed on a uniform permutation, so the composed bound has none. For that setup the anchoring is proved on Poseidon2 and the extraction half over a uniform permutation, and no theorem joins them (the section on that setup). Every limitation of the compact game holds of this game, except the one on the positions.

### The constructed setup of the direct close, for a run with no hash accumulator

[TwoAccumulator/DirectCloseSetup.lean](TwoAccumulator/DirectCloseSetup.lean) covers DR-045, section 11: the setup `registerSetup` of the game with drawn positions for a claim with no hash accumulator. The honest run of at most 65 steps, a run before its first refresh, gives such a claim (`direct_close_honest_early`). The first message is the statement, the main message is both depths and one table of cells of ℤ_q, and the register is one batch of the kinds' shared step lanes, the closing lane with no opening, and the clear check of the step count and the depths, which belongs to no lane and is the constant range polynomial of the closing lane's member.

- `TwoAccumulator.direct_close_register_binds` is the setup's field `binds`: a table that clears the batch decodes to a main table with `LaneChecked`.
- `TwoAccumulator.direct_close_coin_knowledge_clear` and `direct_close_coin_knowledge_clear_real` give queries · ε, and queries · ε + εAkita under `OpeningKnowledge`, for the clear final verifier `DirectCloseAccepts` on a setup with no hash accumulator. No declared word is in the statement.
- `TwoAccumulator.direct_close_setup_lossless` and `direct_close_coin_game_complete` give the run's completeness for a prover whose table clears the register, with probability 1.
- `TwoAccumulator.direct_close_register_clears` completes a table whose closing-lane input cells open and whose slots hold satisfied steps or zeros to one that clears the batch.
- `TwoAccumulator.direct_close_setup_complete` is the run's completeness from the clear final verifier: a claim with a final proof and no hash accumulator that `DirectCloseAccepts` accepts and that fits the register is accepted by the game with probability 1, on a transcript whose clear claim is the claim with each step's witness as its slot reads it. `direct_close_routed_accepts` says that the clear final verifier accepts that routed claim.
- `TwoAccumulator.direct_close_honest_early` says that the honest prover's state after at most `cap + 1` steps has no hash accumulator, a last step of the light kind, no pending step of the refresh kind, and witnesses that are already as their slots read them.
- `TwoAccumulator.direct_close_coin_game_absent` says that every transcript of the game of a setup with no hash accumulator holds none, so the composed event on this setup has no condition on a declared word.

At the deployed instance (`tests/V1R/TwoSlotRDirectCloseSetup.lean`, `tests/V1R/TwoSlotRDirectCloseHonest.lean`), with no setup among the hypotheses. Each target has a twin with 10 children, named with the suffix `Ten`.

- `V1RDirectCloseSetup` gives `queries / 2^119` for the clear final verifier on every function `O`, Poseidon2 among them, at main tables of 2^22, 2^24, 2^28 and 2^29 cells.
- `V1RDirectCloseSetupComplete` gives acceptance with probability 1 of every claim with no hash accumulator that the clear final verifier accepts and that fits the shape, at each of the four shapes.
- `V1RDirectCloseSetupHonest` gives acceptance with probability 1 of the honest prover's claim itself for every valid run of at most 65 steps, on Poseidon2, and `V1RDirectCloseSetupNonVacuous` exhibits such runs of the reference block for every length from 1 to 65, with a main message that clears the batch. So the knowledge bound is on a verifier that accepts.
- `V1RDirectCloseSetupSeeded` is a statement on the named setup `rRegisterSetup` at the deployed seeded instance on Poseidon2: its first message is the statement, its main message is both depths and a table of cells of ℤ_q, its opening holds no hash accumulator, and its sizes are at most 300. It has no twin with 10 children. That the type of setups has a member is not a target: it has members that bind nothing.
- `V1RDirectCloseSetupDeployed` has the open proposition and `OpeningKnowledge` as its two hypotheses. Its second conclusion is stated for any type `Real` and any function `winsOf`, so it is the transfer inequality alone until an experiment of Akita's opening is given for them.
- `V1RDirectCloseSetupComposed` is the composed bound on this setup, for the event `CoinExtractionFails`, which has no condition on a declared word.
- `rRegisterSetup_shape` and `rRegisterSetup_shape_both` show that the setup's messages are those that the compact count counts: 479 elements for one step, 601 before the first refresh, and 613 with both kinds' slots.

Limitations.

- **No hash accumulator.** The setup is for a claim with none. The honest run has none up to 65 steps. A run past its first refresh needs the first table, the paths at the drawn positions, the joint claim and the bundled sums' ends in the register. It has the setup of the next section, on Poseidon2 alone.
- **The accepted transcript's clear claim is the routed claim.** A slot of a shared step lane reads its constant column at its gate and its public columns at the closing lane's cells, so the table holds no cell for those columns of a witness, and the decoded witness has `1` and the public input there. A step circuit's system reads neither of a witness. For the honest prover the routed claim is the claim. For an arbitrary accepted claim it has the same statement, running instance, public inputs and accumulators.
- **A claim must fit the shape.** A shape with `cap` places a kind takes at most `cap` pending steps a kind, and a shape of the light kind alone takes a last step of the light kind and no pending step of the refresh kind. `bothKindsShape` asks no hash accumulator alone. The honest run of at most 65 steps fits `beforeRefreshShape`, and no honest run needs `bothKindsShape`, since the honest final proof of at least 66 steps holds an accumulator of the light kind (`direct_close_honest_acc`): it serves a claim with no hash accumulator and pending steps of both kinds, which the clear final verifier may accept.
- **A claim of no step is rejected.** The game's clear check asks at least one step.
- **The setup is on every `O` because it opens no path.** The composed bound on it is still over a uniform permutation, for the ideal step circuits, with an event that names exported certificates. The deployed statement still has two conclusions about two experiments.
- **Sizes.** The counts are of this setup's messages. The sizes in kilobytes add Akita's commitments and opening as measured on synthetic tables; no whole argument is measured, and no theorem compiles the coins by Fiat–Shamir.

### The constructed setup of the direct close, for a run past its first refresh

[TwoAccumulator/DirectCloseAccSetup.lean](TwoAccumulator/DirectCloseAccSetup.lean) covers DR-045, section 12: the setup `accSetup` of the game with drawn positions for a run with the light kind's hash accumulator or with both, on the fixed Poseidon2. The first message is the statement, each hosted kind's accumulator with its message and coefficients, and the declared word, which is a component of the message's type and no cell of the table. The main message is both depths and a table of cells of ℤ_q. The register is one batch of the kinds' shared step lanes, the closing lane with its openings and the rows that tie it to the first table and to the drawn positions, the clear check, and a member of linear claims for the check on each accumulator's two tables.

- `TwoAccumulator.direct_close_acc_register_binds` is the setup's field `binds`: a table that clears the batch decodes to two tables with `LaneChecked`, `PathsOpenAt` on Poseidon2 at the drawn positions, and `JointAcceptedAt`. The tie rows make the root, µ and the public input that the lane opens those of the first table, and the symbols of the check on the two tables are the leaves that the paths open. `JointAcceptedAt` holds the one random-point check that the coefficients are the message's interpolant; its error is the consistency point's bad set, the field `point` of `Fits`, inside ε.
- `TwoAccumulator.direct_close_acc_setup_lossless` and `direct_close_coin_game_complete` give the run's completeness for a prover whose table clears the register and whose bundled claims hold, with probability 1. A round's message is 8 elements, every coefficient but the linear one.
- `TwoAccumulator.direct_close_acc_register_clears` completes a table whose closing-lane input cells open, whose added rows hold, whose slots hold satisfied steps or zeros and whose accumulators have `JointClaim` on the cells to a main message that clears the batch.
- Knowledge is `TwoAccumulator.direct_close_coin_knowledge_ideal` and `direct_close_coin_knowledge` at this setup: Q · ε and Q · ε + εAkita for the relaxed predicate with the spot check.

At the deployed instance (`tests/V1R/TwoSlotRDirectCloseAccSetup.lean`), with 9 and 10 children and no setup among the hypotheses: `V1RDirectCloseAccSetup` and `V1RDirectCloseAccSetupTen` give `queries / 2^119` on Poseidon2 for an accepted transcript that lacks the relaxed predicate or is not spot-checked, at a main table of 2^29 cells; `V1RDirectCloseAccSetupDeployed`, with 9 children, has the open proposition and `OpeningKnowledge` as its two hypotheses, and its second conclusion is stated for any type `Real` and any function `winsOf`, so it is the transfer inequality alone until an experiment of Akita's opening is given for them; `rAccSetup_shape` and `accRegisterShape_elements` show that the setup's messages are 683 + 224a elements for a hosted kinds, 907 and 1,131, which is 4 more than the compact count; and `rAccSetup_accepts` gives acceptance with probability 1 for a prover that has, at each draw, a table whose cells open. These targets are on the named setup `rAccSetup` and take no hypothesis on it.

The word under the root, in two halves that no theorem joins:

- `V1RDirectCloseAccSetupAnchored` and `V1RDirectCloseAccSetupAnchoredTen` are on `(rAccSetup …).withLog`, whose first message carries a list of permutation queries and whose declared word is read from it (`wordUnder`). For any oracle for the experiment's queries and any run with `LogLegal` positions, the result lacks the relaxed predicate on Poseidon2, the spot check or `WordAnchored` with probability at most `queries / 2^119`, and every event costs at most that much more than the same event with those three properties.
- `V1RDirectCloseAnchoredExtraction` and `V1RDirectCloseAnchoredExtractionTen` are over a uniform permutation, at the ideal step circuits and a bounded block: every experiment of at most 2^64 queries has `AnchoredExtractionFails` with probability at most `rCoinError`, below 2^-54.
- `V1RDirectCloseAccLoggedHonest` and `V1RDirectCloseAccLoggedHonestTen` (`tests/V1R/TwoSlotRDirectCloseAccLogged.lean`) show that the runs of the first item are not an empty class: for an accepted claim whose accumulators' roots commit to the codewords of their messages, the honest experiment is a run with `LogLegal` positions that the game accepts with probability 1. It is built for one oracle that answers forward queries by Poseidon2.

`V1RDirectCloseAccSetupExists` and `V1RDirectCloseAccSetupExistsOne` say that the type of setups on Poseidon2 has a member with sizes of at most 300 and lossless encodings that opens to every statement and first table, or to every one with no accumulator of the refresh kind. They are not targets with binding content: a member with an empty main message type has the same properties and binds nothing, because `binds`, `bundle_end` and `Lossless` quantify over main messages. The setup's content is in `V1RDirectCloseAccSetup`, `rAccSetup_shape` and `rAccSetup_opens`. A statement on the named setup, as `V1RDirectCloseSetupSeeded` is for the setup with no accumulator, is not stated.

Limitations.

- **Poseidon2 alone, and no composed target.** The closing lane's rows are Poseidon2's, so the setup is not a setup on every permutation, and the composed bound over a uniform permutation has no counterpart for it. The composed bound that exists, `V1RDirectCloseCoinComposed`, assumes a setup on every permutation and a run with legal positions on every permutation; the bound with no legality is for the setup with no accumulator. For this setup the anchoring is stated on Poseidon2 and the extraction half over a uniform permutation. The only step not proved between them is replacing the uniform permutation by Poseidon2 inside the one event `AnchoredExtractionFails`, which does not hold for every experiment on one fixed permutation. The two targets are also stated at different instances, every side gadget against the ideal step circuits, and no declaration gives Poseidon2 on these blocks as a permutation, which the event takes. On the fixed Poseidon2 the statement stays the open proposition.
- **The target is the relaxed predicate with the spot check**, not the clear final verifier `DirectCloseAccepts`.
- **No row binds the declared word.** In the game of `rAccSetup`, `SpotChecked` is against the word that the first message declares, and a first message that declares the codeword of its own message has it at every draw. Of an accepted transcript, off the bad sets, `V1RDirectCloseAccSetup` gives that the first table's message satisfies each accumulator's claim and that each root opens on Poseidon2 to that message's codeword at the 134 drawn positions. It says nothing of the other leaves. In the game with the list the word is read from the experiment's queries, and `V1RDirectCloseAccSetupAnchored` gives `WordAnchored` for runs with `LogLegal` positions and for no other experiment.
- **Not proved for the honest run with legal positions.** That the word read from the honest list is the codeword of the accumulator's message: it needs that the honest tree's calls hold no second preimage of a digest under Poseidon2. The honest experiment is exhibited on one oracle, with a number of restorations that is not stated.
- **Completeness is conditional for a claim that is not the honest run's.** The game accepts the honest run and every accepted claim that fits the register (next section), so the knowledge bound is on a verifier that accepts. For an accepted claim that is not the honest run's, that each accumulator's root is the commitment to the codeword of its message is a hypothesis: the clear final verifier checks 134 paths a kind.
- **What `OpeningKnowledge` asks here.** A strategy that sends, before the coins, the statement, each hosted accumulator's instance, message and coefficients and a declared word, and after the positions and the consistency point both depths and a table of 2^29 cells of ℤ_q. The first table's cells are ℤ_q coordinates at fixed cells of that table and cannot change after the draw. No theorem proves it for Akita. For the game with the list the hypothesis would be `RestoreKnowledge` or `OracleRestoreKnowledge`: an experiment that names no word, lists the queries it asked before each first message, and fixes each root on that list. No target states it at this setup.
- **Sizes.** The counts are of this setup's message types, except the 208 elements for α, τ and η of each instance, which the count carries from the compact count as a literal, and the two elements a round of the main sum-check, which no field of the setup fixes. The declared word is not counted. The sizes in kilobytes, about 82.7 and 84.4 KB, are these counts plus Akita's commitments and opening as measured on synthetic tables, computed in prose; no whole argument is measured, and no theorem compiles the coins by Fiat–Shamir. A run past its first refresh stays above 80 KB by that count.

### The honest prover of the direct close past the first refresh

[TwoAccumulator/DirectCloseAccHonest.lean](TwoAccumulator/DirectCloseAccHonest.lean) covers DR-045, section 12: the honest prover of the setup `accSetup`, with no table among the hypotheses. The first message is the statement, each accumulator with its message and the coefficients of the message's interpolant, and the codeword of each message as the declared word. The game draws the positions after it, and the main table opens the true codeword there. The claim's own paths are not read, and a kind with no accumulator has the tree of the zero word in its columns.

- `TwoAccumulator.direct_close_acc_honest_clears` takes a claim with a final proof that the clear final verifier accepts on Poseidon2 and that fits the register (`AccClaimFits`): at most `cap` pending steps a kind, accumulators of hosted kinds alone, and each accumulator's root the commitment on Poseidon2 to the codeword of its message. At each draw of the elements and the consistency point a main message clears the batch at every batching challenge, with true bundled claims, on a transcript whose clear claim is the claim with the honest paths at the drawn positions and each step's witness as its slot reads it.
- `TwoAccumulator.direct_close_acc_setup_complete` is the run's completeness under the same hypotheses: the game of `accSetup` accepts with probability 1 a transcript with that clear claim, whose declared words are the codewords of the accumulators' messages, that has the relaxed final predicate `DirectCloseRelaxed` at the drawn elements and is spot-checked.
- `TwoAccumulator.direct_close_honest_acc` says that the honest final proof of a valid run of 1 ≤ n < q steps fits: at most `cap` pending steps a kind, each accumulator's root the commitment to the codeword of its opening's message, every step as its slot reads it, and no accumulator of the refresh kind when n ≤ (cap + 1)(cap + 2). It holds an accumulator of the light kind when n ≥ cap + 2 and one of the refresh kind when n > (cap + 1)(cap + 2).

At the deployed instance (`tests/V1R/TwoSlotRDirectCloseAccHonest.lean`), on Poseidon2, with no table and no setup among the hypotheses. Each target has a twin with 10 children, named with the suffix `Ten`.

- `V1RDirectCloseAccSetupComplete` gives acceptance with probability 1 of every claim that the clear final verifier accepts, whose accumulators are of the hosted kinds and have as roots the commitments to the codewords of their messages, at every shape.
- `V1RDirectCloseAccSetupHonest` gives acceptance with probability 1 of the honest prover's claim for every valid run of 1 ≤ n < q steps, at the shape of the light kind's accumulator alone for n ≤ 4,290 and at the shape of both for every n. The accepted transcript's clear claim is the honest claim with the honest paths at the drawn positions.
- `V1RDirectCloseAccSetupNonVacuous` exhibits such runs of the reference block for every length below q. From 66 steps the final proof holds an accumulator of the light kind and from 4,291 steps one of the refresh kind.

Limitations.

- **The roots' condition is a hypothesis for a claim that is not the honest run's.** The clear final verifier checks 134 paths a kind, so no theorem gives the game's acceptance from its acceptance alone. The condition is proved for the honest run.
- **The accepted transcript's clear claim is not the input claim.** It is the routed claim with the honest paths at the drawn positions. For the honest run the routed claim is the claim, and the paths are still those at the drawn positions.
- **The spot check is against the word that the prover declares.** The honest first message declares the codeword of its own message, and no row binds it. In the game with a list of queries the honest experiment is a run with legal positions (`V1RDirectCloseAccLoggedHonest`, previous section), and its word is the one read from its queries, of which nothing is stated. Every limitation of the setup in the previous section stands: Poseidon2 alone, no composed bound, the relaxed predicate with the spot check, and sizes that are counts plus a synthetic measurement.
- **Shapes and lengths.** The honest run's targets ask a shape that hosts an accumulator and a run shorter than q. A run of at most 65 steps holds no accumulator and is also read by the setup with no hash accumulator (`V1RDirectCloseSetupHonest`).

### Executable refresh verifier

[TwoAccumulator/RefreshVerifier.lean](TwoAccumulator/RefreshVerifier.lean) ties `laneRefreshFsVerify`, the verifier on proof bytes, to the refresh step.

- `TwoAccumulator.refresh_verifier_iff` reads acceptance with an output that opens at a witness as the step's `LaneRefreshStepAccepts` at the challenges that the transcript derives.
- `TwoAccumulator.refresh_verifier_honest` accepts the honest proof and puts its output in `LaneAccRel` with bound (K + 1) · T · (b − 1).
- `TwoAccumulator.light_rejects_refresh_proof` shows that the light verifier rejects every byte string that the refresh verifier accepts. The two proofs have different lengths.

### Step circuits at v1

[TwoAccumulator/StepCircuit.lean](TwoAccumulator/StepCircuit.lean) discharges the two circuit hypotheses of the instance at v1's dimensions: 2^19 key columns, κ = 17, cap 64 and b = 2. The light step circuit carries the guard depth < 64 and the refresh one the guard depth = 64.

- `TwoAccumulator.step_circuits_sound` proves `StepSound` for both kinds, for every application block whose rows fit after the refresh step circuit.
- `TwoAccumulator.step_circuits_complete` proves `StepComplete` for both kinds on the span layouts, for every block that fits its rows, columns and spans.

| Step circuit | Columns | Rows | Claim |
| --- | ---: | ---: | --- |
| Light | 118,864 | 118,936 | `TwoAccumulator.light_step_size` |
| Refresh, K = 9 | 285,568 | 286,852 | `TwoAccumulator.refresh_step_size_nine` |
| Refresh, K = 10 | 304,146 | 305,444 | `TwoAccumulator.refresh_step_size_ten` |

The one-slot F′ of deployed v1 takes 93,783 columns and 93,854 rows. `tests/V1/TwoSlotClosed.lean` assembles both circuits into the instance at K = 9 and K = 10 and states knowledge soundness and completeness there with no step-circuit hypothesis. `Assumption1` and closure remain hypotheses of those targets.

### Earlier coin-based reader

The claims in [TwoAccumulator/Reader.lean](TwoAccumulator/Reader.lean), [TwoAccumulator/Work.lean](TwoAccumulator/Work.lean), [TwoAccumulator/ReverseWalk.lean](TwoAccumulator/ReverseWalk.lean) and [TwoAccumulator/Coverage.lean](TwoAccumulator/Coverage.lean) predate the range-checked refresh. They describe a reader that recovers openings from a private trace, and a conditional reverse walk.

The reader models a refresh as the earlier reset: ten balanced ternary digits of the parent, recomputed by the reader and mixed by ten coins that the frame carries, with a fixed bound of 29,524 on the parent and the output. That reset has no range check on prover-supplied digits and no extraction that resets the norm. Its honest run on the lane step and its lane decision have been deleted. The reader stays because `OpenSecurity.two_slot_trace_coverage` is stated over it. No theorem relates its refresh frame to the range-checked refresh, and its ten digits cannot match a refresh with nine children.

`extract` in [the reader](../Implementation/Folding/TwoSlot/History.lean) takes a fixed commitment key, a depth cap, an expected terminal state, an ordered list of frames and a separate private stream. Each frame names the selected slot, the fold kind, the challenge, the fresh commitment and the resulting commitment. A refresh also carries the ten mixing challenges. The stream supplies the updated slot's mixed opening after each fold. For each frame the reader computes the scheduled slot and fold kind, solves `out = seed + c · fresh` for `fresh`, checks its norm and both commitments, and updates the selected slot.

- `TwoAccumulator.reciprocal_mul` proves the executable inverse correct for every nonzero v1 challenge. The reader rejects a zero or out-of-range challenge.
- `TwoAccumulator.extract_iff` characterizes success for arbitrary frames and observations. It does not check application constraints or derive challenges from proof bytes.
- `TwoAccumulator.accepted_depths` gives the terminal schedule and its depth bound on acceptance.
- `TwoAccumulator.roundtrip` proves exact recovery from the reader's own recorder for any number of folds at a cap of at most 64. The recorder mixes with coins taken as inputs.
- `TwoAccumulator.recover_lane_step` recovers the fresh witness from the honest light lane step's input and output openings when its challenge is short and nonzero.
- `TwoAccumulator.mixed_of_extracted` regenerates the observations from any extracted history at fixed frames. Treat the whole capture as private. Keep it out of the public proof and logs.
- `TwoAccumulator.recovered_history`, `TwoAccumulator.extraction_linear`, `TwoAccumulator.ring_budget` and `TwoAccumulator.record_and_extract_linear` price the reader given the trace. A recorded run of n folds costs exactly 2n + 1 control units, and ring products at width m and rank κ number at most n(2κm + 11m + 4098) + 2κm + 1. They do not price acquiring the trace from a prover.

[TwoAccumulator/ReverseWalk.lean](TwoAccumulator/ReverseWalk.lean) keeps conditional results adapted from SuperNeo's [reverse stages](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/NightstreamFPrime/Spec/HyperNova/ReverseStages.lean). They do not mention the reader or a reset.

| Claim | What it establishes |
| --- | --- |
| `TwoAccumulator.time` | If each reached read reports cost at most c, n reads report at most n × c. |
| `TwoAccumulator.loss` | If every bad history outside a global exception has a collision or a failed stage, bounds on reached stages add to the exception's probability. |
| `TwoAccumulator.closure_by_comparison` | With valid answers that open and references that keep the tape law, each stage costs at most four probabilities: collision, missing local opening, failed reference and disagreeing openings. |
| `TwoAccumulator.reference_from_a1` | The library's HyperNova Assumption 1 supplies an efficient reference with error ε for the projected one-fold adversary over a uniform finite tape, if that adversary is admitted. |
| `TwoAccumulator.light_predecessor` | Given a linear commitment, the output equation and a fresh opening, subtraction yields a parent opening. |
| `TwoAccumulator.weighted_predecessor` | Given every child opening and the weighted commitment equation, recomposition yields a parent opening, for any digit count. |

`TwoAccumulator.refresh_predecessor` is the 14-digit instance, SuperNeo's binary split. The predecessor results give a commitment opening only. `TwoAccumulator.chain_extract` gives the opening with its norm.

### What remains open

**From tree extraction to `Assumption1`.** `TwoAccumulator.lane_knowledge_sound` assumes `Assumption1` and `Closed` for the two-slot scheme. `Assumption1` is a hypothesis in deployed one-slot v1 too. `OpenSecurity.efficient_stage_extraction` states it there, and no claim derives it from tree extraction for either slot count. `TwoAccumulator.light_fold_extract` and `TwoAccumulator.refresh_fold_extract` extract from a tree of accepting transcripts of one fold. The step from such a tree to `Assumption1` now has a Lean proposition, `OpenSecurity.two_slot_fold_tree_coverage`. It says that every admitted fold adversary has a search with an efficient extractor that returns a tree of the fold that `NIFS.V` selected, or a Module-SIS solution, on all but an ε share of its tapes and coins with an accepted claim. It is unproved for an extractor that has to find the tree. A proof needs a rewinding extractor with its success probability and running time, and the Fiat-Shamir transform of the light and refresh steps (DR-013, and DR-018, item 5).

`OpenSecurity.two_slot_fold_tree_coverage` is sufficient for `Assumption1`, not necessary. `TwoAccumulator.assumption1_of_tree_coverage` proves the implication at the same ε. That proof needs a Module-SIS bound of at least `Params.TwoSlot.refreshNode K`, 18,465,792 at K = 9 and 38,621,184 at K = 10. The proposition is satisfiable by an extractor that hardwires a short kernel vector of the key. `TwoAccumulator.tree_coverage_of_kernel` proves this at every Module-SIS bound of at least 1, for any key with more Boolean inputs than commitments, with error zero and no tree. v1's key of 2^19 ring elements at rank 17 is that wide. The content of the proposition is therefore the extractor's budget. It says nothing unless that budget is below the size of the kernel vector.

**Long runs.** `TwoAccumulator.knowledge_sound_of_additive_fold` is conditional on `OpenSecurity.two_slot_additive_fold_knowledge`. This is an assumption and no claim proves it. It says that every stage that one machine within a profile P of a class computes has an extractor for its pending fold with error ε, and that one machine within P + c computes the next stage, for an overhead c that does not depend on P. It is a knowledge-type assumption and it is not falsifiable. It asserts an extractor for every machine, and no experiment decides whether one exists. It is the additive form of `Assumption1` that Bitansky, Canetti, Chiesa and Tromer need for recursion of polynomial depth ([ePrint 2012/095](https://eprint.iacr.org/2012/095), Remark 6.3). Rewinding does not give it, because a rewinding extractor runs its prover several times.

The classes of the assumption do not exclude the kernel trick. `TwoAccumulator.additive_fold_of_kernel` gives the assumption with error zero for every class, once the overhead pays for writing one hardwired kernel vector over each pending fold. The assumption is unproved for every smaller overhead. The theorem's conclusion has the matching limit. Control grows by `c.control` per step, so the last stage's machine has control `P.control + n * c.control`. A break counts as a valid extraction. The statement is therefore informative only while the accumulated control cannot hold a break report. Once it can hold a kernel vector of the key, the n · ε bound says nothing about the run.

The theorem does not instantiate `LaneTwoSlotIVC.knowledgeSoundAt`, the form of Lemma 17 with a stage class per remaining depth. It replaces `Assumption1` and both closure premises with the one assumption, and its proof works on stages. `TwoAccumulator.assumption1_of_additive_fold` gives `Assumption1` only for two classes that forget the stage and are not closed under an extraction. The assumption and the theorem are stated for a fixed key. Their error is a share of tapes and coins at that key. `OpenSecurity.two_slot_trace_coverage` is the seed-averaged coverage game over the earlier reader. The long-run theorem does not discharge it.

**Long-run coverage.** `OpenSecurity.two_slot_trace_coverage` says that every prover within a machine profile has an extractor within a second profile whose stream the reader accepts, except with probability ε over the seed, the prover's tape and the extractor's coins. It counts claims of at most a stated depth that the verifier accepts on the deterministic schedule. It is proved only for a verifier that accepts the empty run: `TwoAccumulator.empty_run_covered`. `TwoAccumulator.coverage_needs_verifier` shows that it fails for a verifier that accepts everything. `TwoAccumulator.walk_loss_from_coverage` is the conditional bridge: under coverage with error ε, a reverse walk that meets the hypotheses of `TwoAccumulator.closure_by_comparison` outside the missed draws returns a bad history with probability at most ε plus the stage comparisons. The proposition is stated over the earlier coin-based reader. A statement for the range-checked refresh needs a reader for K children first.

**Certificate log.** `TwoAccumulator.certificate_knowledge_sound` needs neither `OpenSecurity.two_slot_additive_fold_knowledge` nor `OpenSecurity.two_slot_fold_tree_coverage`. Four things stay open for variant L.

- The cost of its extractor. `OpenCost.two_slot_certificate_extractor` says that one machine computes `LaneTwoSlotIVC.certExtractionOf` within a polynomial number of transitions in the length of its input. The encodings are parameters. It is unproved for every encoding. The function it asks a machine to compute is fixed by the proposition's parameters, with no classical choice inside `certExtractionOf`. The corrector `ec` is one of those parameters and may be any function.
- The chance of a `SpongeCollision`. `OpenSecurity.two_slot_sponge_collision` states collision resistance of the two-slot state sponge and digest sponge for machines within a profile, on the model of `OpenSecurity.state_hash_advantage` for the one-slot state hash of v1. It is stated for a fixed instance with no seed, so a machine that holds one collision in its control breaks it; it has not been restated over a sampled seed as variant R's has. It is unproved, and no theorem derives from it the hypothesis of `TwoAccumulator.certificate_history_sound`.
- The transfer from a random permutation to the permutation that a deployment fixes. It is outside what the permutation model can state (DR-041, section 8).
- A succinct final verifier. The list of open propositions has no entry for it. The library has no cost model for a verifier that queries a permutation: `OracleComp.QueryBound` counts calls and not the work between them. A proposition on calls alone would not exclude a verifier that decides the claim by a search with no call, so it would not state succinctness.

**Variant R.** Four propositions stay open. One of them, `OpenSecurity.two_slot_direct_close_transfer`, is a hypothesis of the targets `V1RDirectCloseCompressionDeployed` and `V1RDirectCloseCompactDeployed`. No theorem assumes the others.

- Knowledge soundness of the deployed scheme. `OpenSecurity.two_slot_recursion_transfer` keeps an earlier name, and it transfers nothing. It states the deployed scheme's knowledge soundness outright, up to collisions of its fixed sponges, with a free ε. Nothing in it refers to the ideal scheme or to its bound: `TwoAccumulator.variant_r_ideal_knowledge_sound` is evidence for it and not a premise.
  - What it takes. A family of instances, one for each seed, whose parameter words hold the seed, so the seed is in the input of every tag of a fixed sponge. A state hash of at least one output element, and q ≤ 2^64. Step circuits that are sound with `VariantR.Certified` on Poseidon2, layouts that read depths below q, compiled steps on their own circuits' systems, and compiled steps that are sound within an error on a random permutation (`SoundWithin`), as the ideal theorem assumes.
  - The experiment. Fixed before the adversary: the family, the encodings of claims, a bound `depth` on the claim's steps, both machine profiles, and Poseidon2, which is never sampled. Sampled: a uniform 32-byte seed, as in `OpenSecurity.adaptive_ivc`, and the tapes. The adversary runs on the seed. The extractor is chosen after the adversary and reads the seed, the adversary's tape and its own coins. With probability at most ε the deployed final verifier accepts on Poseidon2 a claim of at most `depth` steps while the extractor's output is neither the witnesses of a valid run nor a collision of a fixed sponge at the seed's tags between two inputs that the sponge absorbs in the scheme, each read by one fixed code.
  - Why this form. The earlier statement fixed the instance. A machine that holds one collision of the pending sponge in its control then met it with no error, since a collision is valid for every claim. With the seed in every tag a constant collision is right on the seeds of one tag only. The extractor's output is read by a fixed code because a decoder chosen with the seed could return a collision on every string. The steps are bounded because an accepted claim exists for every number of steps below q (`V1RCompleteNonVacuous`) and the extractor's budget is fixed.
  - Why the two added hypotheses. With no output element every two inputs of the state hash collide, and an extractor that prints two of them would be right on every seed, so the proposition would hold for a reason that is no extraction. Above 2^64 two elements can have one 8-byte word, and the fixed code would not determine what the extractor returned.
  - The hypotheses can be met. `V1RTransferPremises` proves that the seven hold together at the v1 instance whose parameter words are base words and then the seed's bytes, with one error for the compiled steps of all seeds (`transfer_reads` states that the proposition is these seven hypotheses and then the conclusion `V1RDeployedKnowledgeSound`, which is written out, and `V1RTransferGives` that at this instance the proposition holds exactly when that conclusion does). That is non-vacuity of the hypotheses. It is not a proof of the proposition and not an assumption.
  - What it does not say. The error of `SoundWithin` is free and ε is tied to no error. The encodings of claims are parameters, and the proposition has meaning only for encodings that a machine computes. The deployed instance has the seed in its parameter words (`V1RTransferPremises`), and for a deployment, which fixes its seed, the bound is an average over seeds. It is the standard heuristic step of recursive proof composition. It cannot be proved in the random permutation model, because the deployed refresh circuit computes the permutation, and the ideal and the deployed scheme have different refresh circuits and different equation systems. It is a knowledge-type assumption and it is not falsifiable. It is unproved for every ε below one.
- Knowledge soundness of the deployed step circuits with the direct close. `OpenSecurity.two_slot_direct_close_transfer` is `OpenSecurity.two_slot_recursion_transfer` with the clear direct close `VariantR.DirectCloseAccepts` in place of `VariantR.RAccepts`: the same seven hypotheses and an eighth, that each decider opens at least 134 positions, the same experiment over a sampled seed, and the same two outcomes of the extractor. It transfers nothing, it is a knowledge assumption, and it is unproved for every ε below one. `V1RDirectCloseTransferPremises` proves that its hypotheses hold at the deployed instance and `V1RDirectCloseTransferGives` that it holds there exactly when its conclusion does. The eighth hypothesis is all that is asked of the number of opened positions: no ε is tied to that number.
- The chance of a collision. `OpenSecurity.two_slot_ideal_sponge_collision` states collision resistance of the fixed sponges of variant R for machines within a profile, over the same sampled seed: the state sponge, the lattice digest sponge, and the pending, accumulator and export sponges, on two different lists of one length that the sponge absorbs in the scheme (`stateElems`, `digestInput`, `pendInput`, `accInput`, `expInput`). It takes that the state hash has at least one output element, without which it is false below δ = 1, and that q ≤ 2^64. It still asks more than the extraction needs: a state collision of the extractor is between hash inputs in range with one state hash (`VariantR.SpongeCollision`), and neither is asked. For a fixed instance it would hold only at δ = 1, for the reason above. `OpenSecurity.two_slot_sponge_collision` does not cover it, since variant R hashes a larger state and has three more digests. It is unproved, no theorem derives from it the hypothesis of `TwoAccumulator.variant_r_ideal_history_sound`, and no theorem composes it with the first proposition.
- The cost of the ideal scheme's extractor. `OpenCost.two_slot_ideal_extractor` says that one machine computes `VariantR.idealExtractionOf` within a polynomial number of transitions in the length of its input. `OpenCost.two_slot_certificate_extractor` does not cover it: the two extractors are different functions on different claims. It has content only for an output encoding that determines the extraction and an input encoding that does not hold it. It is unproved for every encoding.
- The separation of tags is not open any more, and it is a narrow statement. `V1RTagSeparation` proves, at the deployed tags, that the five capacities of a kind's certificate hashes are different from each other and from the capacity of the state hash, the lattice digest, the pending, accumulator and export hashes and the fold transcripts, and that the two kinds' transcripts start from different capacities. In the deployed scheme all of these hashes call one Poseidon2, and the statement is of the states they start from. That the hashes then behave as independent functions is part of what `OpenSecurity.two_slot_recursion_transfer` asks.

The list of open propositions still has no entry for a succinct final verifier. `TwoAccumulator.variant_r_verifier_calls` bounds every permutation call of one deployed final verification. It does not bound the work between calls, and at the instance its bound is above 129 million calls on a proof of about 3 GiB.

**Schedule for other verifiers.** `OpenSecurity.two_slot_schedule_enforced` takes the verifier as a parameter. It is proved for `schemeVerifier` by `TwoAccumulator.scheme_schedule_enforced` and for the verifier that accepts only the empty run by `TwoAccumulator.empty_run_scheduled`. It stays in the list of open propositions as a predicate, like `OpenSecurity.adaptive_evidence_reduction`: any other verifier of frames, such as a deployed one, has to prove it. v1 has no such verifier.

Coverage has to overcome two obstacles that SuperNeo records ([SECURITY_MODEL.md](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/SECURITY_MODEL.md#L1065-L1080), trust item 3 and adversary 3). Stage j + 1 runs the extractor of stage j, which may rerun stage j. Cost therefore grows with depth, and no random-oracle closure premise exists because a stage's query bound grows with its depth. The step circuits evaluate the fixed Poseidon2 permutation, so a random-oracle result for one fold bounds no deployed recursive check. SuperNeo's [IvcWalk.covered](https://github.com/LFDT-Nightstream/SuperNeo-deprecated/blob/96fddfbc260ae200ef2796ad1af672c6315b38c1/formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/IvcWalk.lean#L598) uses its own terminal relation and depth bound and leaves the cost of composing extractors to the caller.

`tests/Exec/ExecTwoSlotReader.lean` exercises the reader on the first self-refresh at a small cap, a polynomial challenge, and malformed frames and openings on a one-row key. To cross the first self-refresh at depth 64 with the same fixture, run this from `formal/` after the build.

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
* `OpenCost` and `OpenCompiler` index the cost and compiler predicates. `OpenCost.two_slot_certificate_extractor` is the cost of the extractor of the two-slot certificate log and `OpenCost.two_slot_ideal_extractor` that of the ideal scheme of variant R, both outside v1. `OpenSecurity` defines the outstanding propositions. Their names
  are checked against `artifacts/open-claims.txt`. The proof census covers the other claim modules.

HyperNova (ePrint 2023/573), Definitions 7–12 and 29 and Appendix H.3, Lemmas 17–18, supplies
the comparison for one application function under the v1 cap. Non-uniform dispatch, zero knowledge, CycleFold and nlookup require
additional constructions outside this profile.
