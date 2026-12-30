# ProtogaLattice in Lean

Lean 4 formalization of ProtogaLattice (ePrint 2026/1317; paper text in
`../docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`). The Lean development is the
authority; the Rust implementation consumes data from its [vector emitters](ProtogaLattice/Implementation/Export/).

The project pins Lean and Mathlib to `v4.36.0`.

[Deployed v1 security claims and their differences from the papers](DEVIATIONS.md)

The [two-accumulator refresh claims](ProtogaLattice/Claims/README.md#two-accumulator-refresh) cover a
two-slot schedule, its honest run, a trace reader and a conditional reverse walk. Deployed v1 and
its fold limit are unchanged, and the extraction obligations are registered as open. The
[certificate log claims](ProtogaLattice/Claims/README.md#certificate-log-variant-l) prove long runs
in the random permutation model with a final verifier that checks every certificate and is not
succinct.

## Where to start

The [claims guide](ProtogaLattice/Claims/README.md) groups the public theorems by the question they answer.
Import [ProtogaLattice.Claims](ProtogaLattice/Claims.lean) for the full collection.
Open a theorem to see its hypotheses and the implementation result it applies.
For example, [the F′ transition claims](ProtogaLattice/Claims/FPrime/Transition.lean) cover
the general augmented circuit. [The v1 claims](ProtogaLattice/Claims/FPrime/V1.lean)
specialize it to a block and its layout.

| Question | Public statements | Source |
|---|---|---|
| How does the paper fold compare with the repaired fold? | [Fold](ProtogaLattice/Claims/Fold/) | [Folding specification](ProtogaLattice/Spec/Folding/) |
| When does an F′ circuit assignment encode a legal transition? | [FPrime](ProtogaLattice/Claims/FPrime/) | [Transition proofs](ProtogaLattice/Proofs/FPrime/Transition.lean) |
| What can we extract from a recursive proof? | [IVC](ProtogaLattice/Claims/IVC/) | [History proofs](ProtogaLattice/Proofs/History/) |
| How is a CCS instance encoded and linearized? | [CCS](ProtogaLattice/Claims/CCS/) | [CCS specification](ProtogaLattice/Spec/CCS/) |
| How are memory events bound to an execution? | [Nebula](ProtogaLattice/Claims/Nebula/) | [Memory specification](ProtogaLattice/Spec/Nebula/) |
| How does a replay recover a checkpoint reply? | [History](ProtogaLattice/Claims/History/) | [Lookup programs](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/) · [Lookup proofs](ProtogaLattice/Proofs/History/Checkpoint/Lookup/) |
| What is proved about a two-slot refresh outside v1? | [TwoAccumulator](ProtogaLattice/Claims/TwoAccumulator/) | [Schedule](ProtogaLattice/Spec/Folding/TwoSlot/Schedule.lean) · [Reader](ProtogaLattice/Implementation/Folding/TwoSlot/) · [Proofs](ProtogaLattice/Proofs/Folding/TwoSlot/) · [Certificate log](ProtogaLattice/Spec/IVC/Scheme/TwoSlotCertificate.lean) |

For the deployed verifier, [DEVIATIONS.md](DEVIATIONS.md) traces the reductions and the
remaining obligations. The [premise inventory](artifacts/claims-premises.tsv) lists the
binders of each public theorem. The [open propositions](artifacts/open-claims.txt) and
[audited status](STATUS.md) record the outstanding specifications and the tested targets.

## Library layout

The source path determines the Lean import. The same protocol can have a specification, an executable construction, and a proof connecting the two.

| Directory | Contents |
|---|---|
| [Foundations](ProtogaLattice/Foundations/) | Shared rings, polynomials, commitments, norms, fields and sum-check |
| [Spec](ProtogaLattice/Spec/) | Protocol rules, parameter profiles, security experiments and transcript formats |
| [Implementation](ProtogaLattice/Implementation/) | Circuits, verifiers, byte machines and [vector emitters](ProtogaLattice/Implementation/Export/) |
| [Proofs](ProtogaLattice/Proofs/) | Correctness, cost, history extraction and security reductions |
| [Claims](ProtogaLattice/Claims/) | Public theorems and their hypotheses |

[NOTICE](../NOTICE) credits the general compression modules ported from SuperNeo.
The separate [PGLToMathlib library](PGLToMathlib/README.md) stages generic lemmas for upstreaming and imports only Mathlib and its own modules.
`scripts/check.sh` checks imports of public claims, vector emitters and tests.

The tests are grouped by what they check:

| Folder | Contents |
|---|---|
| `tests/Meta/` | The axiom audit command and its negative tests, shared notation, and the non-vacuity of the soundness targets |
| `tests/Paper/` | The paper's claims as printed and as corrected, its counterexamples, and two improvements to it |
| `tests/V1/` | DR-001's fold, Corollary 1, v1's ring, the paper's schedules and chains, v1's parameters and knowledge errors, v1's step (DR-030's on the lane cube: its knowledge errors, tree, binding route, chain and run, `LaneStep.lean` and `LaneRun.lean`) with DR-027's stacked step (`StackChain.lean`, `StackRun.lean`) and DR-015's front end under it, and DR-013's sponge trace |
| `tests/Compression/` | DR-028's compression layer: logUp, the sum-check game, state restoration, the key reduction and the verifier's soundness bound, and the audit of every ported theorem |
| `tests/Exec/` | The executable reference, DR-018's circuits, package and IVC, v1's on the lane cube in one slot (`ExecLane*.lean`), and memory checking for Starstream's runs on it, its model (`ExecMemoryModel.lean`) and its circuit, block and cells (`ExecMemory.lean`) |

Conventions:

* Each test file `tests/<Group>/<Name>.lean` uses the namespace `ProtogaLattice.Tests.<Name>`.
  Test file names are unique across folders.
* A target is a literal `def … : Prop` stated with Mathlib notions, closed by a theorem from the
  library. New targets go into the test file of their area. A new test file is added to the
  lakefile's roots.
* The project supplies optimized bodies through `@[csimp]` lemmas, kernel-checked equalities
  between a definition and its replacement. `Foundations/Polynomials/Computation/Tabulate.lean` and `Foundations/Sumcheck/Computation/SumCheck.lean` compute
  a shared table once, and `Foundations/Ring/Rq/Basic.lean` and `Foundations/Field/Fq2/Basic.lean` compute on 64-bit words
  when `q = 2^64 − 2^32 + 1` (`Foundations/Ring/Rq/Native.lean`). The targets `TabulateSound`
  (`tests/Exec/ExecFiatShamir.lean`) and `NativeArith` (`tests/Exec/ExecRq.lean`) restate them.
  The source gates reject handwritten `implemented_by` and `extern` attributes. For Lean’s generated constructor
  tags, the axiom audit checks both the kernel branches and the runtime tag reader.
* `PGLToMathlib` uses Lean's module system, as Mathlib does; the other libraries do not yet, and
  `allowNonModules` in the lakefile silences Lake's warning about them. Converting them buys
  rebuild avoidance only once the whole tree is converted bottom-up: with `PGLToMathlib` as modules,
  a proof-only edit in `PGLToMathlib/Algebra/MvPolynomial/Grid.lean` still rebuilt all 87 of its
  non-module dependents (measured 2026-10-23), and the tests' `#guard` lines would need their
  compile-time imports reworked.
* `STATUS.md` lists every target with the theorem that proves or refutes it, its exact axioms and
  the named assumptions it takes. `python3 scripts/status.py` regenerates it after the tests build;
  CI fails when it is stale, so a change to a target's axioms shows up as a diff. What the claims
  rest on beyond the kernel is in `../TRUST.md`.
* Every module starts with a `# Title` docstring. The index below is generated from those titles by
  `python3 scripts/module_index.py`, and `scripts/check.sh` fails when it is stale.

Errata found while formalizing, with paper line ranges and the Lean declarations that witness
them, are in `../paper/errata.md`.

### HyperNova obligations for the v1 lane

The public claims specialize one running instance, one fresh instance and one fixed application per run. A prover may choose the application after seeing a uniformly sampled 32-byte seed. The v1 run cap is 64. The paper's adaptive definitions, compatibility requirements and recursive proof appear in [HyperNova, Definitions 7–12 and 29 and Appendix H.3](https://eprint.iacr.org/2023/573).

The open end-to-end requirement is at least **100 bits of computational soundness** for the deployed verifier. The open parameterized obligations below contribute to that requirement. An end-to-end result must compose their losses at compatible adversary and extractor budgets. [v1 specification](../SPEC.md#1-status-and-authority)

Table-free composition and checkpoint-transfer reductions are now exported in `RecursiveUpdate.compact_adaptive_chain`, `Retry.interactive_fold_compact`, `TerminalCubic.kind15_v1_compressed_knowledge_of_checkpoint`, and `TerminalCubic.kind15_registered_fixed_transfer`. Instantiating them end to end still requires constructing the concrete compact TM2 driver for the sequential public-coin fold scan and the concrete middle-level (root through level 6) Akita checkpoint extractor.

#### Original 17 v1 propositions

| Status | Propositions | Declarations |
| --- | --- | --- |
| Proved (4) | CCS circuit encoding, partial encodings, row-count monotonicity, compiler compatibility | [Compiler](ProtogaLattice/Claims/Compiler/Compatibility.lean) |
| Proved (4) | Succinct fold verification, honest fold proving, complete clear prefix update, public-coin fold extraction | [Cost](ProtogaLattice/Claims/Cost/Bounds.lean) · [Security](ProtogaLattice/Claims/Security/Reductions.lean) |
| Proved at explicit budgets via the evidence branch (3) | Fixed-setup stage extraction at the canonical evidence width, adaptive fixed-hash fold extraction at its finite-table budget, adaptive evidence reduction through 64 steps at its extractor and reporter budgets | [Security](ProtogaLattice/Claims/Security/Reductions.lean) · [Definitions and proofs](ProtogaLattice/Proofs/Folding/Lane/Extraction/FoldEvidence.lean) |
| Refuted as stated (1) | Full key preparation for unbounded column exponents. The bounded replacement is proved through the Rust cap of 30. | [Cost](ProtogaLattice/Claims/Cost/Bounds.lean) |
| Proved on the canonical wire (1) | Physical recursive stage advancement (`RecursiveUpdate.adaptive_runtime`, `RecursiveUpdate.adaptive_child_bounded`, `RecursiveUpdate.compact_adaptive_chain`, `RecursiveUpdate.closure`, plus legacy `Security.canonical_recursive_closure`). | [RecursiveUpdate](ProtogaLattice/Claims/IVC/RecursiveUpdate.lean) · [Security](ProtogaLattice/Claims/Security/Reductions.lean) |
| Open parameterized targets (5) | Clear-history extraction, state-hash advantage, seeded Module-SIS advantage, and pinned-seed compression remain open for v1. The fifth target concerns a hypothetical multi-seed compressed verifier. | [Definitions](ProtogaLattice/Claims/Security/Open/Security.lean) · [Audited names](artifacts/open-claims.txt) |

#### Hardness assumptions for the five open targets

All five targets take the attacker's machine profile as a parameter. The clear verifier samples a 32-byte public setup seed. The uniformly seeded compressed experiment models a hypothetical verifier family. `OpenSecurity.compressed_opening_transfer` instead fixes a registered setup and takes the allowed ideal queries and error as additional parameters.

| Target | What a deployment bound requires |
| --- | --- |
| Adaptive witness history | A bound on failures to recover the actual witnesses over setup and attacker tapes. `PrimitiveSecurity.compact_keyed_history` charges a supplied compact extractor directly. At the legacy terminal-table profiles, `Security.adaptive_history_from_keyed_primitives` assumes advantage bounds for tagged Poseidon2 collisions and seeded Module-SIS solutions, but its capped reporter table exceeds `2^256` control (`PrimitiveSecurity.framed_history_budget_limit`). Because `laneAccDigest` is unkeyed across seeds, `PrimitiveSecurity.keyed_structured_polytime_limit` and `PrimitiveSecurity.keyed_hash_polytime_limit` exhibit an affine-time non-uniform TM2 that wins even the keyed structured state-hash game across all seeds without a per-seed table; `PrimitiveSecurity.keyed_structured_branch_split` separates the keyed state branch from the unkeyed accumulator branch, `PrimitiveSecurity.keyed_break_zero_on_state_branch` proves the bypass has probability zero on the keyed state branch, and `PrimitiveSecurity.compact_split_keyed_history` charges accumulator collisions only when the chosen extractor reports a valid collision reached from the attacker’s accepted statement. Its probability at the specified attacker and extractor budgets remains an assumption. |
| State-hash advantage (A2) | Collision resistance for the deployed Poseidon2 sponge at its two registered tags, for pairs of 17-word state messages or 1,978-word accumulator messages, at the projected machine budget. `PrimitiveSecurity.state_hash_domain_bound` states the projection and hardness assumptions. The standalone A2 game permits either supplied key. A single constant output wins on every seed once the framed attacker budget reaches `PrimitiveSecurity.state_hash_profile_limit`, and the unkeyed accumulator branch admits the polytime break in `PrimitiveSecurity.keyed_structured_polytime_limit`. |
| Module-SIS advantage (A3) | A bound for finding a nonzero vector within the chain norm bound in the kernel of the 17-row matrix derived from the public seed by DR-011. `PrimitiveSecurity.framed_msis` pays for extracting the vector from the application frame. Its hardness hypothesis gives the solver the same seed used to derive the key. `KeyOracle.msis_paper2` links to Paper 2 Theorem 10.2 via `scripts/check_paper2.sh` (pinned external `formal-math` `487d5598`, checked in the scheduled and manual comparator workflow), where `δ = 2^-100` gives SIVP factor in `(2^53, 2^54)` at dimension 1,088 (per-dimension root near 1.034). |
| Compressed opening transfer | The registered v1 verifier accepts only the pinned seed. `TerminalCubic.kind15_registered_fixed_transfer` specializes the conditional checkpoint bound to that seed and the supplied registered key. In the hypothetical multi-seed game, `OpenSecurity.seeded_compressed_opening_transfer` samples the 32-byte setup seed uniformly and requires non-empty verifier acceptance on every seed to rule out trivial verifiers. For the fixed-seed one-step Akita model, `Security.kind15_akita_transfer` charges missed packed partials, challenge cancellation under the deployed transcript, bad outer replay and a returned state-hash collision. For multiple steps, `Security.kind15_history_transfer` takes bounds on opening disagreement, outer replay and existential `PathEvidence` over a shared table pair; because the premises bound real false histories directly, its ideal strategy ignores the ideal game and query budget. Applying a model bound to the native verifier requires one-way acceptance on identical input bytes with matching step count and endpoints (`Security.compressed_transfer_of_coverage`). `TerminalCubic.kind15_akita_msis_instances` pins the 75 unique Akita key30 MSIS instances and their 24 Pareto-dominating frontier instances, measured in `paper/checks/akita_msis.py` (all L2 instances at least 173.57 bits ADPS16 quantum, all sublattice L_inf instances at least 177.55 bits). For SuperNeo's parallel Akita key30 formalization, see SuperNeo PR #296 (`5fd5f2ae`). |

For the terminal group, `Deployed.kind15_terminal_nonce_support` bounds the reachable five-challenge tuples when each scalar path fixes the Keccak cursor after the E prefix and digest. The two nonces give at most 4,194,304 tuples per path, even before the work filter. If the ring challenge set C has at least 46 members, this cannot meet the strict density premise of `Deployed.kind15_uniform_terminal_extraction`. A transfer by rewinding must explain which earlier transcript states or oracle replies vary and pay for obtaining them. The terminal eight-row matrix also uses a fixed public seed. Bounding the terminal Module-SIS event requires a solver reduction whose control, tapes and transitions include extraction and any advice about this fixed matrix. The seeded clear-history Module-SIS assumption averages over fresh DR-011 keys and supplies no bound for that single matrix.

[Akita, Lemma 10.2](https://eprint.iacr.org/2026/1983) describes programming individual challenge streams. The pinned reader takes the first five retained candidates from one 5,112-byte message. `Deployed.kind15_terminal_pool_conditioning` constructs the conditional distribution on that entire message for any admissible five ring values. It preserves the distribution of rejected candidates and padding. `Deployed.kind15_terminal_pool_cost` counts successful messages from the actual retained alphabet and bounds the expected number of independent uniform message draws up to any retry cap. Applying these results to the Fiat–Shamir transcript still requires a consistent oracle simulation and a bound on its running time.

At a fixed fresh input to the permutation, `Deployed.kind15_terminal_pool_window` traces the native work word, pool and remaining 48 rate bytes across 38 Keccak outputs. For a uniform ideal permutation and a fixed consistent query history with d distinct prior inputs, `Deployed.kind15_terminal_pool_permutations` proves equal positive mass for each admissible five-ring tuple among completions that pass the three-bit work test, fill the pool, and use fresh, distinct capacities. Before filtering for work or pool success, the fraction of completions that lose capacity freshness is at most (1444 + 76d)/(2⁵¹² − 1), under the stated history-size bounds. The counting proof sums over the work words and unused bytes. The theorem introduces the ideal permutation explicitly. For fixed Keccak-f, the outstanding assumption must bound the specific verifier or extraction event for the admitted attacker. `Deployed.kind15_fixed_keccak_probe` checks the known output at the public zero state with one raw oracle query. It always matches fixed Keccak and matches a uniform permutation with probability 2⁻¹⁶⁰⁰. Arbitrary raw-oracle distinguishers therefore rule out a blanket indistinguishability assumption.

`Deployed.kind15_terminal_nonce_grinding` allows the prover to inspect the results of a prescribed menu of nonce pairs and then pick one. With two free absorb lanes, distinct prior input count d, and all menu inputs fresh given that history, the chance of passing work and decoding a tuple in a fixed target set T is at most the menu size times (|T|/|C|⁵ + (1444 + 76d)/(2⁵¹² − 1)), where C is the retained dense ring alphabet. `Deployed.kind15_terminal_nonce_reader` uses the same work test and group decoder for both permutation steps. With fixed Keccak it returns the deployed nonce sampler’s result. With an ideal permutation it returns the successful target decodes counted in the bound. Nonce results may be dependent. The union bound includes every menu entry. The menu can contain up to 4,194,304 pairs. `Deployed.kind15_adaptive_nonce_grinding` permits an adaptive prefix of at most Q forward or inverse queries to choose the target set and nonce menu before inspecting fresh menu outcomes. The fresh-input term uses d + Q. Successful choices whose inputs the prefix has already queried contribute their actual probability as a separate term.

For a fixed checkpoint in the ideal game, `Deployed.kind15_terminal_world_conditioning` changes the five challenge values by a bijection on entire consistent permutations passing the work, freshness and pool checks. An arbitrary verifier continuation can inspect later oracle replies. `Deployed.kind15_terminal_continuation_queries` preserves its result with exactly 38 extra oracle calls. At one coordinate, fix a reference permutation and the other four symbols. If K is the retained alphabet size, the share of **all** good worlds that accept and have at most k accepting choices in that bin is at most k/K. With more than k accepting choices and k > 0, independent 131-bit words find a distinct accepted choice in at most 2^131/k draws on average up to any cap. After n draws the failure probability is at most (1 − k/2^131)^n. With a continuation bounded by Q queries, `Deployed.kind15_terminal_observed_fork` performs the entire capped search using the original observed permutation. The reference permutation indexes the proof and is never supplied to the algorithm. A trial reads 38 states and uses their capacities and rate bytes to simulate the continuation. The capped search uses at most (38 + Q) · 2^131/k oracle calls on average. Every returned word changes the selected challenge and passes the continuation. See `Deployed.kind15_terminal_sparse_forks`, `Deployed.kind15_terminal_fork_retries` and `Deployed.kind15_terminal_coordinate_reader`. For all five coordinates at the same fixed checkpoint, `Deployed.kind15_terminal_group_fork_failure` bounds the joint probability of original acceptance and failure to find at least one coordinate alternative by 5k/K + 5(1 − k/2^131)^n, when the good-world space is nonempty and 0 < k ≤ 2^131. The denominator counts all clean, work-passing, filled-pool completions times all uniform tapes. The five searches can reuse one tape. Each successful alternative changes its own coordinate relative to the same observed run.

Starting at a supplied level-seven entrance, `Deployed.kind15_terminal_file_search_loss` allows an adaptive prover to choose the suffix bytes. The extractor runs the prover and suffix verifier, replays the first query of the accepted terminal input, and searches all five coordinates using the observed permutation. The verifier checks the opening equations with the freshly drawn challenges. When specialized to the native reader, it returns the same response as the deployed Lean suffix verifier on every input (`Deployed.kind15_terminal_suffix_fixed_reader`).

For Q prover queries let A = Q + 38 and B = Q + 76. From empty oracle history, the probability that the original suffix accepts and the search fails to certify all five alternatives is at most I(Q) + B · ((1444 + 76B)/(2^512 − 1) + 5k/K + 5(1 − k/2^131)^n) when Q + 114 ≤ 2^1088 and 0 < k ≤ 2^131. The sample space consists of all permutations and independent uniform n-word retry tapes, with prover randomness fixed. The inverse-query term I(Q) is at most Q · 2^1494/(2^1600 + 1 − Q). The verifier first queries the selected input in the forward direction, so only the prover can make its first visit an inverse query. See `TerminalCubic.kind15_terminal_nonce_pair_loss`. The complete search takes at most 2B + 38 + 5n(38 + B) forward or inverse queries, counting the verifier and the replay (`Deployed.kind15_terminal_file_search_queries`). The parser fixes the 12-bit and 10-bit nonce words at zero-based lanes seven and eight. Each accepting continuation returns to the selected 1600-bit input. The predecessor fixes the four transmitted T columns and the digest of the fifth. For each coordinate, `Deployed.kind15_terminal_file_matrix_openings` uses both accepted integer responses to give either a tagged SHA3-256 collision or an explicit ring vector mapping to all eight rows of that column. This matrix equation gives no shortness guarantee on the divided vector.

`Deployed.kind15_terminal_file_prefix_binding` traces the prepared evaluation position, four transmitted E entries and E digest to the native word-absorption sequence. From lane two, each accepted suffix writes 296 words and reaches lane nine after 17 Keccak permutations. If two such suffixes reach the same terminal input, those fields agree or two distinct recorded permutation inputs have identical 512-bit output capacities. The theorem supplies inputs from the two replayed suffixes.

Under the same search bound, `Deployed.kind15_terminal_file_opening_loss` gives, for each of the five coordinates, a single ring vector satisfying both the eight matrix equations and the E evaluation, or concrete collision evidence. The evidence consists of a capacity collision on these two native traces or a tagged SHA3-256 collision on the reconstructed T or E encodings. Charging the capacity term requires a bound on producing such reachable traces for the registered verifier at the attacker's budget. Treating arbitrary Keccak output capacities as collision resistant would be unsound in a model with inverse access.

`Deployed.kind15_terminal_evidence_loss` covers an executable recovery program. A verified recovery contains the bytes and receipts of the original suffix and five alternatives. The theorem bounds original acceptance together with failure to obtain such a verified result. For each coordinate a verified result contains a ring vector, two distinct traced Keccak inputs with equal output capacities, or two distinct T or E encodings with equal tagged SHA3-256 digests. The two runs for that coordinate use the same terminal input. The returned vector satisfies both the matrix and E evaluation equations. With A and B as above, replaying and collecting the six files adds at most A + 38 + 5(38 + A) oracle calls to the search budget (`Deployed.kind15_terminal_evidence_queries`). Local machine transitions for arithmetic, parsing, hashing and search still require a bound.

`TerminalCubic.grinding_trace` reconstructs the grinding plan for the selected registration, checks its SHA3-256 digest against the root descriptor, and checks the exact sequence of requested sites, work bits, nonce widths and fold-group sizes. For each successful recursive signed-fold read, `TerminalCubic.signed_fold_work` derives the required difficulty from the decoded groups and proves the checked nonce meets it. The root descriptor vector checks all six schedules. The caller supplies the operation trace. Establishing which trace the native verifier consumes on every accepted file remains open.

`Deployed.kind15_terminal_five_opening_loss` adds δ_capacity and δ_digest to the search loss above. These parameters bound the probability of verified collision reports from the actual computation at the supplied prover and retry budgets. No numerical hardness estimate for either term is assumed elsewhere in this terminal theorem. When two verified recoveries return openings at the same coordinate and carry the same T prefix and digest at equal matrix budgets, `Deployed.kind15_terminal_recovered_comparison` computes, for unequal openings, either a tagged SHA3-256 collision or a nonzero vector in the registered eight-row matrix kernel with maximum centered coefficient magnitude at most 13,893,632. The program clears both challenge differences. The accepted frequency filter and the decoded Rice payloads bound its squared Euclidean norm by 61,877,599,001,600, below the registered limit of 70,368,744,177,664. A security bound across scalar paths still requires producing the two recoveries with matching T fields and bounding successful collision reports for that matrix and hash. Authenticating the entrance, coordinating compatible openings across recursive levels, accounting for machine transitions and transferring the game to deployed Keccak remain open.

At level six, the native verifier receives 2,048 canonical T coefficients and a 32-byte digest before its ring-switch alpha challenge. `Deployed.kind15_level_six_terminal_comparison` takes the fields from those reads. If the last 512 bits of the two tau1 output states coincide, either the recovery comparison applies or the two absorption traces supply concrete inputs with matching output capacities. The two starting permutation states may differ. For the terminal path without an intervening inherited setup draw, `Deployed.kind15_terminal_cubic_handoff` derives the terminal opening point, witness evaluation, cursor and remaining proof bytes from the level-six cubic replay. Its caller supplies the cubic input (including physical L2), its starting state, the expected-output evaluator and grinding context. `Deployed.kind15_terminal_physical_range` starts at the ring-switch exit. It replays the binary and quartic product checks, the fused direct-L2 sumcheck and both final batching challenges to obtain the cubic cursor, range image and physical term. The 64-step fixture matches the native cubic input including its nonzero physical term. `Deployed.kind15_terminal_raw_handoff` derives the two incoming scalars from a successful level-five commitment read and a supplied level-five cubic result. On the single-group evaluation-trace path, the next verifier reads the 128 opening coefficients, uses the prior 192 commitment coefficients and the checked extension-reduction target, and feeds the resulting scalars into the level-six cubic. Rows 9–11 hold the commitment, rows 12–13 the opening payload and row 14 the trace target. For any two different such prefixes fixed before independent uniform alpha and tau1 draws, `Deployed.kind15_terminal_raw_prefix_loss` bounds collision of the combined scalar by 67/q². On the raw level-six route, `Deployed.kind15_terminal_cubic_output` computes the trace and physical contributions to the expected cubic output from the replay. Its matrix evaluator takes the preceding opening point, signed challenges, ring-switch challenges and cubic point. For a fixed replay, `AkitaTerminalCubicOutput.output_eq_iff` proves that two matrix values give the same endpoint exactly when they agree or the witness evaluation is zero. `TerminalCubic.fixed_matrix` computes that weight using the seven signed challenges, the reduced opening point and the same 32 fixed SHAKE256 setup pages used by the terminal verifier. The A, B and D row families read prefixes of 2,048, 1,848 and 154 rings respectively from the same setup. Their row widths are 256, 616 and 77. The native fixture independently compares the structured and setup contributions, then checks the original proof with the computed value. `TerminalCubic.fifth_fold` links this terminal verification to the previous raw fold. Starting with a level-four signed checkpoint and cubic result, it checks level five’s opening reduction, signed challenges, direct norm proof and complete cubic equation using 64 fixed setup pages. The recording reproduces the level-five signed transcript and level-six entrance independently. On schedules (26,27) and (27,28), `TerminalCubic.middle_fold_file` derives both level-four checkpoints from the checked file. The third fold uses coefficient packing and quotient lifting. The fourth uses an extension-opening reduction and a trace opening. Both check their cubic outputs against the fixed setup matrix. The 64-step regression follows the opening from its root through terminal verification and checks each middle fold rejects altered final witness bytes. On schedules (28,29) and (29,29), `TerminalCubic.v29_fold_file` derives the two evaluation-trace cubics from the same file. Both middle folds check the physical norm and compression challenges. The fourth fold uses three base-32 digits per physical coefficient. The caller supplies the registered setup, statement, transcript key and terminal grinding context. `TerminalCubic.registered_fold_file` covers all six schedules with one opening checker. On (29,30) it verifies the third fold’s direct physical norm and the fourth fold’s range proof. On (30,30) it follows the extension opening at the second fold and verifies both middle evaluation-trace cubics. The deployed challenge distribution, inherited setup and grinding context, and compatible extraction across folds remain open.

`TerminalCubic.physical_integer_norm` relates the 16-byte norm report to an integer squared norm within the verifier’s cap. It assumes that every witness digit satisfies the range polynomial and that the recomposed field sum of squares equals the report. The pinned direct profiles bound the largest possible integer sum below the field modulus. `TerminalCubic.physical_norm_loss` bounds acceptance of a false norm by (1 + 5n)/q² for n fused rounds with fresh uniform challenges, fixed digit tables and both endpoint evaluations checked against those tables. On the parsed transcript, `TerminalCubic.physical_norm_restoration` identifies the offending merge or round challenge whenever the norm is false and the two endpoint evaluations are bound. `TerminalCubic.physical_two_stage_loss` lets an adversary choose both openings after the fused rounds. For a fixed witness table with balanced digits and the pinned coefficient block width, a false integer norm passes the fused and cubic games with probability at most (2 + 8n)/q². This assumes fresh uniform draws, relation and opening claims that may depend on the fused point and both reported evaluations and are fixed before the two batching challenges, and a cubic endpoint checked against the same witness and weight tables. `TerminalCubic.terminal_norm_restoration` follows the fixed-matrix terminal verifier from the level-five checkpoints. Given a witness opening and a base-weight table matching the computed matrix-plus-trace evaluation, a false field norm forces a root hit in the parsed fused or cubic transcript. This implication holds for the actual challenges without a sampling assumption. Extraction still needs to bind that final witness, establish digit validity and account for deployed challenge probabilities.

`TerminalCubic.extension_output_count` counts the 25-word states passing the work test whose extension challenge lies in a chosen set. It uses the deployed four-word decoder, including rejection of noncanonical field words. `TerminalCubic.extension_fresh_queries` bounds fresh forward hits over a uniform ideal permutation after an observed history. Its target set may depend on the history and the new query input. Querying an already known pair requires a separate charge. Applying this result to a chosen file requires identifying its target before the relevant reply and relating its transcript to the ideal permutation.

The three evidence-branch proofs depend on the quantifiers in their definitions. Each fixed rank-17 key has a nonzero kernel vector of norm at most one by counting Boolean input vectors. Under the canonical opening codec, the tagged vector occupies 2,147,483,656 bits. For the already fixed key, `Security.fixed_stage_evidence` charges 2,147,483,670 control units, zero random bits and input length plus two transitions to return fixed evidence.

The real clear verifier checks the index of the final fold, so acceptance implies at most 64 steps for every submitted claim. The event of missing witnesses is identical at declared depth d and at min(d, 64). In `adaptive_fold_evidence` and `adaptive_evidence_any_depth`, the machine is chosen before the 32-byte seed is sampled. Their profiles charge the entire finite table. The fold predicate accepts either openings or valid evidence. The evidence reduction has zero residual loss after charging its two reporters. Witness-only extraction still depends on state-hash and seeded Module-SIS advantage at those same reporter budgets (`adaptive_history_any_depth`). At a budget that can store one valid solution per seed, `PrimitiveSecurity.msis_table_limit` shows that the seeded Module-SIS advantage must be at least one. `history_reporter_msis_limit` applies the same obstruction to the history reporter when its output-width bound covers that table. For the two primitive games used by `PrimitiveSecurity.keyed_framed_history_recovery`, the projected reporter budget fits a binary seed table with a 2³¹-bit output for each seed. `PrimitiveSecurity.framed_history_budget_limit` proves that each primitive advantage bound must be at least one for every attack profile. The alternative `PrimitiveSecurity.compact_keyed_history` charges a supplied budgeted extractor and adds the probability that it fails to produce a valid reachable terminal report on an accepted claim. If the extractor uses control s and the attacker has at most k random bits at setup, the primitive reporter costs 2(s + 2k + 274) + 6 control units. Constructing an extractor with sufficiently low residual loss and establishing the two primitive advantages at that profile remain open.

The v1 predicate `PhysicalRecursiveStage.recursive_closure` follows HyperNova Appendix H.3. A root adversary has an input tape encoding and a machine profile. At each fold, the knowledge hypothesis selects an extractor and its budget for that adversary. The next stage receives the parent's original encoded tape and the exact private bit string supplied to the extractor. Its budget can grow with both machine profiles. Stage machines must compute the right record on every tape and satisfy an expected transition bound over the inherited uniform tape. `Security.clear_history` proves the depth-n witness bound under these premises, retaining each actual machine and tape encoding along the chain. `Security.canonical_recursive_closure` supplies both machine profiles for the canonical wire. `Security.recursive_update_time` gives pointwise affine time on every canonical record–answer pair and charges the finite lookup table to control. The table depends on the fixed application and seed. It reads the 15,824-byte running accumulator at the front of the parent proof. Its table key still includes the full opening and is capped at 4,295,222,541 bits (`Security.recursive_update_key_size`). The quoted control budget is at least 2 raised to that power, by `Security.recursive_update_table_control`. `Security.recursive_forwarded_update` copies the inherited witness directly from the opening to the prior proof and copies the supplied break bytes on the other branch. The machine budget covers both branches. Its table key is capped at 2,147,738,885 bits (`Security.recursive_forwarded_key_size`). `Security.canonical_forwarded_closure` uses this successor at the same fixed setup. The construction handles arbitrary histories and parent counters by processing their encodings outside the table. These fixed-setup results give no uniform setup-generation bound or pre-setup extractor.

`RecursiveUpdate.runtime` computes the complete successor directly from the parent record and the F′ fields in the opening. It forwards the original break bytes on a break and preserves a completed record. `RecursiveUpdate.closure` uses this update at fixed application and seed. The fixed-setup affine bound charges every field reader, and the finite control includes the setup data. `RecursiveUpdate.cost_by_width` proves these bounds agree across all seeds and applications of equal witness width. `RecursiveUpdate.shared_machine` uses one machine per application across all seeds. Its input includes the derived verification key. `RecursiveUpdate.seeded_machine` takes the 32-byte setup seed instead and charges key preparation to its finite control and affine time. The machine is fixed per application. `RecursiveUpdate.adaptive_runtime` fixes one physical machine and one transition polynomial before the application, seed and row are chosen. Its input frames the canonical DR-011 request with the parent stage and opening. It derives the verification key, reads the four common witness fields and every application span, and assembles the exact successor. The polynomial is existential and measured in input bits. `RecursiveUpdate.adaptive_expected` composes it with any finite-tape machine that produces these canonical inputs. The expected-time profile uses the tape cardinality to bound the largest intermediate input. `RecursiveUpdate.adaptive_child` constructs the successor producer from the machine for the setup and parent record and an admitted extractor that returns canonical openings. It carries the same setup forward and charges all inherited tapes and fresh coins. End-to-end extraction still requires the initial record producer, suitable extractors and bounds on their losses across the run.

For the indexed recursive tape codec, `Security.bounded_recursive_history` derives the clear verifier’s depth-d witness bound from fold extraction at one budget fixed before the attacker and chain are chosen. The inputs to that budget are a finite set of possible starting records, at most 2ᴮ initial tapes, the wire, the depth, and the extractor profile. If the extractor uses at most K private bits, stage i needs at most B+iK tape bits. The output bound ranges over every reachable record, including all possible opening and break responses. The resulting fraction of missing witnesses is at most dε plus the fraction of tapes returning valid collision or Module-SIS evidence. `indexed_chain_machines` charges randomized extraction and every stage map to finite control. For other tape codecs, `normalized_chain_machines` preserves failure probabilities under an explicit tape reindexing.

At fixed setup, `Security.supported_recursive_closure` covers any number of deterministic extraction rounds from the saturated finite set of records reachable from the initial pool. The bound on private tape cardinality is preserved. For every finite typed prover, `Security.fixed_clear_chain` supplies a 64-edge chain, budgets all 65 stage machines and charges missing witnesses to valid terminal evidence. Its stage profile depends on the initial prover. Conversely, unrestricted closure on indexed tapes must cover every typed report at an admitted singleton pending fold. When the extractor budget admits the constant report for every typed break value, `Security.recursive_closure_output_floor` requires at least 2,147,483,647 bits of stage output capacity at empty input. The rule covers reports that fail the validity check as well. For zero private bits, `Security.deterministic_chain_budget` computes one profile from the root machine budget, wire and root tape-size bound. At every depth it admits the stage records, fold claims, parent projections and extractor answers. The root budget itself bounds the initial record set.

The earlier typed-coin model is retained for its counterexamples. In that model even two distinct reports require many child-stage behaviors. In `Security.recursive_closure_coin_partitions`, one machine reads the last of k+1 private bits. Its control size is the sum of the two encoded report lengths plus 21. The extractor can choose the equivalence between these physical coins and its typed coins at no cost. At one admitted singleton fold, unrestricted closure therefore has to recognize every balanced subset of the same 2^(k+1) child tapes. For 128 private bits, any fixed-width encoding distinguishing those behaviors needs at least 2^128 − 128 bits. `Security.recursive_closure_fails` also counts the finite machines that could implement these behaviors, including their transition tables and the input and output encodings. At 128 private bits, unrestricted closure fails when stage control is below 2^30 units. At 256 private bits it fails below 2^61 units. Both conclusions assume an admitted singleton pending fold and two distinct break reports at the stated extractor budget. Every finite stage budget admitting the singleton fails at some private coin width. `Security.recursive_closure_fixed_stage` gives an explicit starting budget that admits the singleton. For every fitting application, fixed seed and stage wire, `Security.recursive_closure_fixed_wire` constructs the singleton, both distinct reports, and an explicit private-tape width from the stage control. At these budgets unrestricted closure fails for every fold budget. This counterexample concerns the definition’s quantification over all stages, including stages outside an accepted run. The physical successor uses the literal bit string on which its parent extractor ran.

For a prover that chooses the application after setup, `Security.decoded_recursive_history` partitions accepted original tapes by application at each seed. Repeated submissions keep their multiplicity. A common fold budget is fixed before setup. Under fold error ε, `Security.adaptive_history_from_decoded_chains` bounds the loss of one pre-setup witness extractor by min(d, 64)·ε plus the average terminal evidence rate, weighted by the original seeds and tapes. Every extractor in the chains used for this average receives the actual private bit string of its implementing machine. `Security.physical_fold_knowledge` proves that this convention preserves the fold-knowledge error, and `Security.adaptive_physical_chain` applies it to the chains selected by the witness bound. The bound still requires scoped fold knowledge and a numerical bound on the terminal evidence rate.

`Security.adaptive_history_fitting_output` measures the cost of reporting the witnesses. At the stated finite-table profile, an extractor with a limit of w output bits misses exactly the accepted statements for which every valid encoded history exceeds w bits, including statements with no valid history. For any charged randomized extractor, the probability of that event is at most its witness failure probability plus its expected output capacity divided by w+1. The capacity is evaluated at the length of the actual seed and attack tape frame (`Security.adaptive_history_output_floor`).

The witness selector used by `Security.adaptive_history_iff_unattainable` now searches the application rows. `Security.block_history_search` proves that every result satisfies the claim and that failure excludes every valid history of its exact length. For one step, the given endpoint fixes the successor columns, so search enumerates only the private columns. For longer histories, it stores one valid suffix per reachable intermediate state at each layer. The admitted machine uses the resulting finite table. Its time bound charges table lookup. The exhaustive search can be impractical at v1 sizes.

At a fixed setup, `Security.fixed_setup_physical_fold_evidence` gives an explicit zero-error instance of the fold-knowledge premise. The extractor pays for a finite machine that stores one valid Module-SIS break and returns it on every tape. The witness-only conclusion still charges the probability of that break. HyperNova's adaptive knowledge claim chooses the extractor before sampling setup.

`Security.compressed_transfer_of_coverage` states the verifier comparison needed to use a model's false-history bound. For every file accepted by the reference verifier, the model must accept those same input bits and return the same number of steps, initial state and final state for the selected run. `CompressedTransferSupport.reject_all_fails_coverage` shows that one accepted reference file rules out an always-rejecting model. The native-to-Lean comparison for all deployed files remains open. A risk estimate also needs an attacker that fits the stated budget. At zero finite control there is no machine, since every machine has an initial state.

For compressed runs, `Security.compressed_false_tape_count` counts the tapes on which the verifier accepts an endpoint with no valid execution of the specified length. At a fixed setup with k runs and fewer than 27k+9 ideal queries, transfer at loss ε is equivalent to this count being at most ε times the tape count for every admitted attacker. `Security.compressed_history_certificate` gives zero loss for any query budget if every output up to the attacker’s width passes exhaustive checking. Below the query floor, subunit loss requires such a certificate at every width whose constant submissions fit the attacker budget. The production-width certificate has not been evaluated.

For a registered block implementing a deterministic function F, `Security.kind15_deterministic_history` proves that the real false-history event is exactly acceptance with a registered endpoint different from F iterated for the registered number of steps. A correct endpoint gives zero loss at every attacker and query budget. Below the ideal query floor, if the attacker can submit one accepted file as a constant, transfer with any nonnegative loss below one is equivalent to equality of the endpoints (`Security.kind15_deterministic_transfer_iff`). The 64-step fixture checks every recorded transition against the reference Poseidon2 function. The theorem fixes the statement before the attacker runs. Security against an attacker who chooses a false statement still requires bounding acceptance.

For actual witnesses, `Security.adaptive_history_iff_unattainable` identifies the optimal loss at every finite depth at its stated table budget. Every extractor misses accepted claims for which no valid execution reaches the declared endpoint. One deterministic extractor per admitted attacker is fixed before setup and attains exactly this lower bound. For a deterministic application implementing F, this event occurs precisely when the verifier accepts within the depth bound and the declared endpoint differs from the result of running F for the claimed number of steps (`Security.deterministic_history_failure`). For a compiled source program with private advice, the event requires that no sequence of advice values reaches the endpoint in the claimed number of steps (`Security.compiled_history_failure`). The probability of accepting such claims remains open for adversaries able to submit positive proofs.

For a batch of k runs, any accepting ideal compressed path uses at least 27k+9 recorded draw steps. Each fresh run needs 27 draws, and the shared argument adds at least nine. A uniform lower bound on the witness and key-block rounds increases the threshold. Below it the ideal false-history probability is zero, so `Security.compressed_query_floor_transfer` equates transfer with a bound on the real false-history probability. If the assumed transfer loss is below one, `Security.compressed_file_history` recovers the existence of a valid history for the selected run of each file accepted by the supplied verifier whose constant-output machine fits the specified control and time budget. At a fixed registration and any fixed loss between zero inclusive and one exclusive, `Security.compressed_all_budgets_iff` proves that transfer for *every* machine budget and query count is equivalent to semantic validity of the selected run of every accepted file. The general transfer from a real opening still needs proof.

For the deployed kind-14 verifier, a present file that passes has exactly 30,549 bytes plus 512 bytes per live witness ring (`ClearFile.accepted_file_bytes`). The v1 layout requires at least 62,547 live rings, giving 32,054,613 bytes before caller argument encoding. In the Lean machine experiment those bytes sit inside five nested product headers. Each framing doubles the enclosed file bits. A false acceptance requires a present file, so a machine reaching probability s needs control size times expected transitions of at least s · 8,205,980,991 (`ClearFile.false_file_work_floor`). The five headers belong to the machine experiment. A Rust caller supplies the proof bytes directly. For an application, step count and endpoints fixed before setup, `ClearFile.raw_file_verdict` checks exactly those bytes against the key derived from the sampled seed. The machine chooses its file after seeing the seed. Its output floor at success s is s times the actual file width in bits (`ClearFile.raw_file_work_floor`). For a supplied 64-stage extraction chain, false acceptance is bounded by its first-stage-failure sum and the mass of terminal evidence (`ClearFile.raw_file_history`). For a checked application and statement, `ClearFile.raw_submission_work` converts each successful raw-file machine to a full-submission machine at the same success target, using the same random tape. Its resource profile charges for constructing all five headers on every output.

For one accepted step, `ClearFile.one_step_recovery` reads the witness from the recovered F′ assignment. When the assignment satisfies F′, the reader checks the iteration, input state and output state. If they describe the claimed single transition, it returns a witness valid between those endpoints even if the accumulator differs. Otherwise the two 17-word state messages differ but hash to the same output. The left message contains the actual key words, step index one, and the submitted endpoints. Thus `ClearFile.one_step_false_acceptance` charges only accepted files with a failed circuit check or a returned state-tag collision. Bounding these probabilities and pricing this reader as a machine remain open. For an accepted one-step claim whose selected fold has a zero folded commitment and a nonzero folded witness, the base reader tries the predecessor opening first. If that check fails, it checks the folded witness against the seeded Module-SIS relation and returns it as binding evidence. `HistoryBaseOpening.zero_folded_commitment` proves the reader finishes for every retry cutoff and tape in this case.

For a longer accepted claim, `ClearFile.replayed_first_step` uses the deployed replay schedule and its original prover. If the replay reaches the first fold without a missed opening, the reader joins the recovered first witness to the suffix and validates the full run against the original endpoints. Its other outcomes are a failed reconstructed assignment or a state-tag collision at the first fold. If the assignment fails, the theorem also bounds the probability that a capped retry yields no valid result by its missed-opening probability. An extracted fresh opening supplies a full history or the state-tag collision, and an extracted break must satisfy the deployed break relation. This retry also covers zero fold challenges. The probabilities of earlier and final missed openings remain open.

`Kind14RetryProgram.reached_success` uses the retry program’s returned result on the reached first fold. `Kind14RetryProgram.seeded_calls` charges the setup digest on the actual DR-011 input, the reached stage, the capped opening, and up to 330 forward permutation calls to construct a collision report. The two nested accumulator digests each absorb 1,978 field words. Returning a witness sequence or an opening-supplied break uses no report-construction calls. This bound counts oracle queries. Reading the assignment and serializing the result still need a machine-time bound.

At one fixed reached fold, `ClearFile.repeated_first_retry_loss` bounds failure after `n` independent retry tapes by the single-stage miss probability raised to `n`. The stopping test checks the fresh assignment against F′ using the file’s public columns, or checks the reported Module-SIS vector under the seeded matrix. It can accept a valid first witness even when the accompanying running opening fails. For single-attempt rejection probability `r`, exhaustion has probability exactly `r^n`. `ClearFile.repeated_first_retry_calls` charges the stage once, up to `L` forward permutation calls per attempted retry, and construction of one report on success. The time to run the stopping test, including a seeded matrix-vector product on the Module-SIS branch, remains unpriced. The exponent applies before averaging over reached folds.

Across all 64 stages, `ClearFile.checked_history_returned` validates each returned history, hash collision or commitment break against the original accepted claim, even if some stages exhausted their retries. The extractor advances a pending fold only after checking the running and fresh opening relations or the seeded kernel witness. Exhaustion keeps the previous record. Finished records incur no further opening attempts. At an accepted pending fold, `CheckpointCheckedStage.rate_eq` identifies the rejection rate with the deployed single-attempt miss probability. The first-exhaustion bound raises that rate to the stage’s attempt count before averaging over successful predecessor branches. `ClearFile.checked_history_false_file` charges a false accepted kind-14 submission to that bound or a winning primitive report. `ClearFile.checked_history_calls` bounds the reporter’s oracle queries by the producer budget, the sum of the per-stage attempt counts times their caps, and 330 calls to construct hash collision evidence. The kernel, commitment, circuit, and state-update computations require separate machine-time bounds. Quantitative bounds on the distribution of reached miss rates remain open.

For a submitted history of `k` steps, an empty result requires at least `65 - k` exhausted batches. `ClearFile.checked_history_false_file_by_length` also bounds the probability of an empty result by the expected number of exhausted batches divided by that threshold. The expectation includes retries after earlier failures. The theorem takes the smaller of this bound and the first-exhaustion bound.

`ClearFile.checked_seeded_history` averages the checked reduction over the uniform public seed and the prover’s finite random tape. The prover can choose the application and file after its permutation queries. Only submissions accepted by the kind-14 verifier contribute replay loss. The reporter returns evidence tied to the sampled seed. `ClearFile.checked_seeded_calls` bounds its permutation queries on every path, including malformed submissions, by twice the original producer budget plus the retry allowances and 330 evidence calls.

`ClearFile.seeded_primitive_reports` separates the two primitive success probabilities. The collision reporter encodes both field-word lists and their hash domain. The state domain requires the sampled application key prefix. The accumulator domain uses its fixed tag and 1,978-word inputs. The Module-SIS reporter outputs the canonical vector bytes for the matrix derived from the sampled seed. Each reporter has the query bound in `CheckpointPrimitiveReports.calls`. Charging machine time for writing the evidence and bounding each primitive success probability remain open.

`ClearFile.accumulator_report_limit` exposes a limit of this reduction under non-uniform machine advice. A fixed winning accumulator collision exists by counting. Its canonical report uses 1,554,718 bits. With 1,554,732 control units and the time allowance `n + 2` on inputs of length `n`, a machine can carry the entire report and win the collision game on every seed. This argument concerns the primitive game. Turning that collision into a false accepted history would require a separate construction.

`ClearFile.seeded_reached_accumulator` splits the collision term by hash domain. On an accepted submission, a winning accumulator report occurs exactly on the retry tapes where the extractor returns a valid accumulator collision reached from that submission. `ClearFile.reached_accumulator_fold` identifies an accepted fold with checked running and fresh openings, a positive iteration within the submitted history, and two distinct accumulators with equal deployed digests. The fixed zero-counter pair used for the unrestricted primitive game cannot be those returned hash inputs. At iteration one, the checked fresh witness gives the first application step. Joining it to the recovered suffix yields a valid history even when the accumulators differ. False acceptance can therefore charge only accumulator collisions at iteration two or later. For submissions of at most one step, `CheckpointReachedAccumulator.short_zero` proves that term is zero. Its rate for longer histories remains open.

The one-checkpoint experiment `CheckpointSavedLine.tryAt` fixes the application, seed, producer and target permutation input. It runs the producer in the supplied permutation, verifies its returned file and witness there, recomputes the file’s checkpoint address, and returns the pair only if the address matches. `CheckpointSavedLine.tryAt_cost` charges at most the producer’s primitive-call budget plus 34 times the verifier’s row cost. This counts oracle calls in one supplied world. For a logged prefix with unique chains, consider two clean completions that preserve the folding challenge and separate the final challenge. If the saved predecessor row fails and its commitment equals the parent’s running commitment, `CheckpointSavedLine.tryAt_pair` turns two successful returns into a running-accumulator digest collision or a bounded Module-SIS witness for the original seed. For two independent uniform five-word replacements at that address, `CheckpointSavedLine.tryAt_pair_rate` lower-bounds the probability of two clean returns with distinct decoded challenges by ρ(ρ − ε), where ρ is the single-draw probability of a clean return using a free output and ε = (1 + 2⁻¹⁷¹)/5⁶⁴. Bounding ρ from original outer-file acceptance remains open.

For a positive predecessor with a nonzero fresh commitment, suppose the commitments agree and its saved witness fails the deployed row. `CheckpointSavedPair.fixed_witness_rejected` rules out that witness on every completion of the logged prefix preserving the folding challenge. The same witness would open the same commitment, forcing the final challenge back to its original value and reproducing the failed row. `CheckpointSavedPair.reached_unread` applies this to the actual producer on a reached accumulator collision. If the producer returned the saved submission without querying its final address, every raw producer query lies in the prefix the retry must preserve. Every admissible replacement therefore leaves the failed submission intact, giving zero clean checked returns. Without the commitment hypotheses, the same unread-address condition leaves the failed row affine in the final challenge. At most one decoded challenge can pass, with single-draw probability at most (1 + 2⁻¹⁷¹)/5⁶⁴. The trace test uses the producer’s calls before the guard appends its verifier queries.

`CheckpointSavedPrediction.reached_prediction` links the original reached opening in this unread-address case to a forward prediction game. The game runs the producer, reconstructs the final address, and checks its first answer against the returned submission. A missing submission or a repeated address scores zero. `CheckpointSavedPrediction.game_cost` charges at most the producer budget plus the verifier row-query bound plus one forward call. `CheckpointSavedPrediction.transfer` bounds the event by the ideal-permutation probability plus the signed difference between deployed and ideal win rates for this game. The ideal bound accounts for outputs already used. The deployed difference has no established small bound. In particular, a nonuniform producer can carry advice about a fixed public permutation. This game checks an opening and does not require a false history. The bound counts oracle calls and leaves machine costs open.

`CheckpointFailedPrediction.rejected_restart` classifies rejection of the actual saved predecessor at a later reached accumulator collision. When the commitments agree and the fresh commitment is nonzero, rejection forces a repeated final address or a prediction win. The narrower game in `CheckpointFailedPrediction.partition` emits a submission only from a checked run ending in a collision with matching keys and iteration counters. It checks that the saved predecessor has positive iteration, equal running commitments, a nonzero fresh commitment and a failed stacked row. On each original retry tape the indicator of that event equals the sum of two disjoint indicators. Either the producer or address reconstruction already read the final address, or the game predicts the decoded challenge from its first answer. This identity requires the original history invariant and the 64-step bound. It needs no clean-transcript hypothesis. `ClearFile.failed_row_prediction_loss` keeps repeated addresses and the deployed-minus-ideal win rate explicit. A failed saved witness does not establish that every witness for the predecessor fails. `CheckpointFailedPrediction.cost` counts forward oracle calls. Checking the row also takes arithmetic work.

For a clean repeated address, `CheckpointRepeatedFork.staged` recovers the original producer's continuation at its first read of that address. It preserves the earlier replies and charges the forward queries for resuming and checking a row. If only verifier reconstruction queried the address, `CheckpointRepeatedAddress.ideal_reconstruction` bounds that event in the uniform-permutation experiment. `CheckpointRepeatedFork.ideal_retry` counts exhaustion jointly with selection of a compatible opening, over the original permutation and retry tape. Runs without such a selection contribute zero to this statistic. A successful retry in `CheckpointRepeatedFork.opening_from_retry` yields either distinct running inputs with the same digest or a different bounded commitment opening at the changed challenge. Recovering a witness that satisfies the original predecessor's stacked row and transferring the ideal retry bound to deployed Poseidon2 remain open. The analogous reachability hypothesis in [VCVio, Appendix G.4](https://eprint.iacr.org/2026/899) requires the original query log to contain the selected fork index. Here the prover chooses the file after seeing replies, so the proof locates the returned file's address in the original producer trace.

After a compatible retry, `CheckpointRepeatedOpening.retry_pair` proves that the interpolated vectors open the original running and fresh commitments unless the running inputs give a digest collision. In the absence of either digest collision, if a second retry returns a third bounded response off the line, `CheckpointRepeatedOpening.third_retry` produces encoded evidence accepted by the seeded Module-SIS game. The on-line case still requires the predecessor equations. For a fixed candidate the sparse-path bound concerns full, accepting interactive paths. A retry returning a bounded vector alone does not certify those path checks.

`ClearFile.transcript_only_third_probe` identifies a limitation of using that path bound with the deployed byte producer. Holding the raw permutation and producer tape fixed while changing transcript replies preserves the returned submission. Under the history invariant and depth cap, one checked path probe for that returned failed row misses with probability at least `1 - 1/5^64 - 1/2^slack`. After the first compatible retry with matching running inputs, `CheckpointRepeatedProbe.retry_then_frozen` proves that every such third path returns no kernel report. For consistent changes to the raw replies, `CheckpointRepeatedScan.located_run` implements the finite-bit retry on the original forward oracle. Given agreement on the located prefix, a fresh final address and room for replacements, the run with producer query bound `S` and row reconstruction bound `R` uses at most `2*S + R + 1 + attempts*(S+R)` forward calls, where `attempts` counts draws actually tried. The probability that a raw replay yields a checked branch for the original predecessor, and the local machine costs of sampling and checking it, remain open.

For a reached failed row with a compatible final fork, `CheckpointRepeatedCoverage.reached_replay` treats the original file as the target. The two responses fix a candidate before the rate words of six earlier permutation replies are resampled, holding their capacity profile and the earlier prefix fixed. On a clean trace with a fresh replacement profile, the probability of returning no seeded kernel report is at most the probability of an uncovered replay plus `27/q² + 2^-padding`, unless the proof already yields a digest collision or an opening of the original predecessor. Coverage uses the raw producer scan. Its two distinct challenges must give bounded openings against the original commitments, and their interpolated candidate must make the original file's row residual zero under the resampled challenges. At a compatible located site with matching commitments, an agreeing prefix with unique chains, a fresh address, room for replacements and enough fuel, `CheckpointRepeatedCoverage.located_scan` reduces coverage after a successful retry to that single residual check unless the running inputs collide under the digest. Exhausted and rejected probes count as uncovered. `CheckpointRepeatedCoverage.scan_cost` bounds the probe in the supplied world by its forward-query cap. The retry tape stays fixed while the resampling coins vary. Simulating that world from deployed oracle access requires separate accounting.

`CheckpointRepeatedCoverage.original_probe_empty` explains the choice of probe. Under the history invariant and 64-step depth bound, on a reached failed-row event in the deployed permutation, the probe that verifies the saved child before forking returns no pair for any retry tape or cap. The raw scan can use a bounded opening from this producer even when its saved row equation fails. The probability of obtaining a pair that passes the original residual in the resampled world remains open.

For the first physical pair, `CheckpointScanRate.reached_miss` bounds the joint event that the deployed failed-row producer returns a submission and its raw scan finds no pair. It charges the deployed-minus-ideal advantage of an explicit forward-query game. In the uniform-permutation experiment, `CheckpointScanRate.ideal_game` accounts for a failure of guarded-transcript cleanliness, predicting the decoded challenge at an unread final address, exhausting eligible retries or returning the same decoded challenge, and the finite-bit sampling error. The retry term is weighted by the producer query budget; the sampling error is `n/2^slack` for `n` draws. The claim states how much scan fuel suffices and what the comparison game costs in forward queries.

For the later scan, `CheckpointShiftedRate.selected_scan` averages over the original uniform permutation and charges the initial checkpoint selected by the returned file against all visited addresses. It bounds the joint event that after resampling the rate words of six replies the producer returns a bounded submission and the scan returns no pair. A missing checkpoint or unusable capacity profile costs one on a returned file. `CheckpointShiftedRate.covered_cases` partitions the uncovered runs on usable checkpoints. Two cases remain to bound. In the first, the changed producer has no bounded return and the run is uncovered. In the second, it returns a bounded submission and the scan finds a pair, but a leaf fails boundedness for the original file, the challenges coincide, or the candidate fails the original row equation. For the second case, `CheckpointShiftedRate.returned_identity` identifies the original and replayed public statements or produces a digest collision when the raw submissions return to the same initial address, the retry agrees up to the located original checkpoint, both traces are clean, and both fold indices are in range. The witnesses themselves may differ.

`CheckpointRawReturn.original_retry` starts with a bounded raw return in the original ideal-permutation experiment. It averages over the inner scan tape and reuses that tape on every outer retry. The first scan pays for dirty transcripts, successful prediction at an unread final address, retry exhaustion, equal challenges and finite-bit sampling. On a clean bounded return where the producer read the final address, a pair returned within the stated fuel bound has two bounded leaves at distinct challenges or supplies a digest-collision report accepted by the byte checker. With an eligible original pair, the outer search retries its initial address. A missing or unusable checkpoint, exhausted search, or unchanged initial rate vector on the first eligible retry counts as a loss. For `n` attempts, the retry term per visited address is `1/(n+1) + 1/card(Rates) + 2/2^padding`, plus the capacity-profile allowance. `CheckpointRawReturn.pair_outcome` identifies both returned scans. They give a checked digest collision, or the same public statement with equal interpolated candidates or a bounded kernel witness.

`ClearFile.raw_pair_physical` implements the retry comparison game using forward permutation queries. At the selected address, replay setup uses six forward queries to read the original rate and capacity words. Each virtual forward query then uses one real forward query with relabelled input and output. The game checks both bounded leaves against the original commitments, or accepts a byte-checked digest collision. `CheckpointRawEmulate.scanFile_compare` compares the two actual scan outputs even on the deployed permutation. When a checked replay pair returns, a difference in the interpolated candidates yields a checked digest collision or a bounded kernel witness. A shared candidate can still fail the original row. The public bound states a worst-case forward-query count and keeps the deployed-minus-ideal advantage explicit. `CheckpointRawEmulate.reached_value` specializes the game to the deployed failed-row producer. Under the history invariant and depth bound, every returned submission enters the evidence check. Expected machine work, the concrete advantage and full-history extraction remain open.

`CheckpointScanResidual.reached_checks` ties three equations from the parent circuit to the file actually returned on a deployed failed row. The terminal sumcheck equation holds, and both advertised value vectors satisfy their stacking projections. For a candidate failing the original projected predecessor test, `CheckpointScanResidual.parent_residual` identifies a nonzero sumcheck discrepancy of degree at most eight that vanishes at the original challenge, or a differing value vector. In the latter case its degree-at-most-three projection discrepancy vanishes at the original stacking point or the candidate fails that side’s stacked row. For one such differing value vector, `CheckpointScanResidual.sampled_reading` locates the physical stacking query in a clean guarded trace. It holds the original file, candidate and side fixed, preserves the earlier replies, and bounds equality of the two projections after resampling by `CheckpointLambdaUniform.rootLoss` plus the finite sampler bias. For two clean raw returns at the same physical stacking address with in-range fold indices and agreement at the located original checkpoint, `CheckpointScanResidual.replay_readings` compares two bounded leaves at distinct challenges on each return. It yields a checked digest or kernel report, or the same public statement, interpolated candidate, and both advertised and recovered reading vectors. `CheckpointScanResidual.replay_projection_loss` fixes the original file, leaf pair and side. Even when the replay file and leaves depend on the replacement coins, it bounds the chance of equal stacking projections for differing readings when the digest check and both kernel checks return false.

`ClearFile.raw_stacking_retry` starts with the original bounded raw return under a uniform permutation. The first scan and stacking replay contribute separate loss terms. The latter includes exhaustion, finite sampling error, and the projection root bound. It bounds the probability of obtaining neither checked first-scan digest evidence nor a stacking replay whose comparison passes the filter at the original challenge. Each successful replay gives digest or kernel evidence, or a common candidate whose selected reading vectors agree or have different projections at that original point (`CheckpointStackingRetry.outcome`). With the original parent checks and a failed candidate, `CheckpointStackingRetry.original_obstruction` leaves byte-checked digest evidence, a vector satisfying the kernel check, a nonzero original stacked row, or a sumcheck crossing of degree at most eight. The ideal-permutation bound and its retry counts do not price deployed machine work.

`ClearFile.replay_sumcheck_crossing` follows a raw return to one of the 25 physical sumcheck queries. If a compatible replay supplies two bounded leaves at distinct decoded challenges and the three evidence checks fail, the original and replay files determine the same candidate and discrepancy polynomial for that round. With a finite-bit replacement, the probability of such a replay hitting a nonzero discrepancy root is at most `CheckpointRoundUniform.rootLoss N + 2^-padding`.

`ClearFile.sumcheck_crossing_report` fixes the round address, its prefix and the inner scan tape. Across uniform completions of that prefix, the original crossing mass exceeds the probability of returning checked evidence by at most `1/(n+1) + n/2^padding + CheckpointRoundUniform.rootLoss N`. The evidence is either a digest collision or a kernel vector for the same seed. Every exhausted retry on an eligible original crossing counts in the loss. The expected number of additional branch evaluations is at most `1 + CheckpointSampledWork.workBias n padding`. `ClearFile.raw_sumcheck_retry` locates the physical address in each original run for the chosen round. Over uniform permutations the loss bound is multiplied by the guarded producer’s forward-query bound. `ClearFile.first_sumcheck_report` selects the least-index crossing among all 25 rounds using the original bounded pair. Retrying this selected round pays at most 25 times the per-round loss. Every returned byte report passes the digest or seeded kernel check.

`CheckpointStackingPersistence.reached` starts at the physical stacking query of a clean raw return with a wrong reading for one side. The original file and its bounded pair fix a nonzero polynomial of total degree at most three. The replacement output supplies its evaluation point. Outside its zero set, every in-range continuation at that address whose verifier prefix is logged and whose two leaves are bounded at distinct challenges gives digest or seeded kernel evidence, or keeps the candidate and fails either its advertised mixing equation or its stacked row on that side. Later proof data may vary. A finite-bit replacement hits the exceptional set with probability at most `CheckpointLambdaUniform.rootLoss N + 2^-padding`. This conditions on the original pair and reading.

`CheckpointSigmaPersistence.reached` starts with a nonzero two-component row. By the physical sigma query, the transcript includes both claimed stacking values. Outside the exceptional set for that row, every compatible bounded pair at distinct decoded challenges yields binding evidence or preserves the candidate and has a nonzero weighted row `row₀ + σ row₁`. A finite-bit replacement hits the exceptional set with probability at most `CheckpointPairRing.affineLoss N + 2^-padding`. For fixed leaves and an embedded file, `CheckpointSigmaPersistence.verifier_row_bound` carries the same weighted row into the final verifier equation. Given a logged prefix of length less than q¹⁶ through the absorption of F and a fresh final query, it bounds the fraction of uniform permutation completions on which the candidate line passes that equation. Bounding failed rows over original runs and proving that an accepted parent supplies a passing witness on this line remain open.

`ClearFile.raw_sigma_retry` averages over original bounded returns, the first scan tape and the sigma retry tape under a uniform permutation. The scan tape stays fixed across the outer retries. The extractor selects a nonzero side from the original pair whenever either row is nonzero. The two-side bound pays the first scan loss once. `CheckpointSigmaRetry.chosen_outcome` shows that a returned pair yields checked digest or kernel evidence, or preserves the candidate and carries a nonzero row on that side into a nonzero weighted row at the **original** sigma. The bound charges every exhausted retry on the original bounded-return event where the first scan produced no digest evidence. A successful retry still needs a passing final verifier row for the original predecessor to finish this fold. `CheckpointSigmaRetry.unreported_mass` bounds the joint event that the original scan returns a pair whose selected nonzero row vanishes at the original sigma and the retry emits no checked report. It holds for each fixed inner tape and counts retry exhaustion in that event.

`CheckpointParentTarget.original` starts with the deployed failed-parent producer returning the raw child submission. The saved frame identifies the parent accumulator U and witness W, and the circuit computes the embedded output V. If the six row inputs agree, failure of W on V forces different targets. The raw submission contains the embedded file and W. Changing only U.e can leave that submission, the commitment and all six row inputs unchanged; the parent opening check rejects the changed target with W (`CheckpointParentTarget.raw_target_ambiguity`, `CheckpointParentTarget.rejects_changed_target`). The parent's third statement absorption, `acc/digest`, covers U. Different targets there give distinct absorption payloads or checked accumulator-digest evidence (`CheckpointParentTarget.target_change`). This accumulator digest is unkeyed.

`CheckpointParentTarget.raw_replay` starts with two raw returns of the same failed-parent producer and history tape at a common final address. Both traces through absorption of F are in the shared prefix. Every permutation run retains the parent opening checked by the history scan. The failed-return gate and the collision frame also fix its embedded key to the lane key. With in-range files and unique transcript chains, either a side has misaligned row inputs, the comparison yields digest or seeded Module-SIS evidence, or both saved witnesses and both targets agree across runs and the replay still has the original target discrepancy. Here the parent openings enforce the deployed circuit; the permutations determine the replay address.

`ClearFile.failed_parent_return` bounds the reached equal-commitment, nonzero-fresh-commitment, failed-saved-row event over the actual history tapes. It concerns a checked collision with matching keys and iteration counters and a positive embedded iteration. It assumes the original history invariant, depth at most 64, T < q⁵ and T + 2 rowCost ≤ q¹². A compatible bounded raw return must predict the deployed final challenge for its canonical file checkpoint: the saved vector opens the computed commitment, and a nonzero fresh commitment determines at most one legal challenge for that vector. A clean shared physical prefix fixes the canonical checkpoint across the two returns. Thus a compatible retry at a different decoded challenge is impossible. Counting these exhausted attempts on original runs and accounting separately for dirty and unread prefixes bounds the ideal probability. The public bound charges the deployed-minus-ideal advantage of the explicit test and `CheckpointParentReturnRate.bound`. The test makes at most T + rowCost + 1 forward queries, where T includes the producer and the 64-stage schedule. A small bound on this test’s deployed-minus-ideal gap remains open. Any transfer must cover the admitted producer and its advice about the fixed public Poseidon2 permutation. The query bound excludes local computation. Differing commitments, a zero fresh commitment, other rejection cases, and the full extraction work remain separate.

`ClearFile.reached_final_line` starts with a failed original row at the deployed permutation and the two bounded leaves returned by its raw scan. It locates the final query and fixes its earlier replies. Either the two leaves and saved witness already supply a checked seeded Module-SIS vector, or a uniform permutation completion admits a bounded third witness passing the original file’s row whose difference vector fails the kernel check with probability at most
`2 * ((1 + 2⁻¹⁷¹) / 5⁶⁴) * q¹⁶ / (q¹⁶ − prefixLength)` for `prefixLength < q¹⁶`. The bound also covers a different fully checked embedded file matching the original checkpoint when the two files supply no digest collision and the difference vector fails the kernel check. The replay file and third witness may depend on the entire sampled completion. The first two leaves and original file stay fixed. Replacing the final output of the pinned permutation with the finite-bit retry sampler gives the same bound plus `2^-padding`. For any fixed witness, the earlier replies and the selected output determine the original verifier row. For the specific failed-parent producer, `ClearFile.failed_parent_return` bounds the original-run contribution in the ideal model and exposes the remaining deployed transfer term. The general raw-producer case remains open.


For a raw scan returning distinct bounded openings, `ClearFile.raw_scan_residual` traces a failed original-row test to the public terminal equation, one of five fresh witness readings, the running witness reading, or a nonzero polynomial of degree at most eight that vanishes at one of 25 sumcheck challenges. This classification allows a rejected child. For a fixed file, candidate and crossing round, `CheckpointScanResidual.prefix_crossing` preserves the round polynomial when replacing its raw reply consistently with the prefix. When a clean producer run returns the target file and exhibits that crossing, `CheckpointScanResidual.sampled_crossing` locates the address and bounds the probability that the fixed polynomial vanishes at the replacement challenge by `(8/q²)·q¹⁶/(q¹⁶−N) + 2^-padding`, where the observed prefix has length at most `N < q¹⁶`. Only the finite-bit replacement coins vary in this bound. Another round can cross and a replay can fail to return a usable pair.

For a later collision on a false submission, `CheckpointCollisionPrefix.raw` identifies a positive, strictly shorter prefix with no valid application history. The canonical kind-14 file for that prefix keeps the same application and seed. It is falsely accepted exactly when its live witness passes the deployed final check for the second accumulator. This holds for every candidate witness. `CheckpointCollisionPrefix.shortest_exists` establishes existence of a shortest false submission for the same application and seed. If the checked extractor reaches a later collision there, `CheckpointCollisionPrefix.shortest_gap` proves every live witness fails that final check. Choosing a shortest submission uses existence only. `CheckpointPrefixProducer.emitted` identifies the actual shorter file produced from the opening saved during replay. `CheckpointPrefixDescent.path_calls` bounds the primitive oracle queries for producing the last file along a path of length `k` by `S + k * ∑ j < 64, attempts j * cap j`, where `S` bounds the original prover. `ClearFile.seeded_prefix_descent` follows accepted shorter files by induction on their step count. Its loss charges replay failures, keyed state-hash collisions, seeded Module-SIS reports, and reached collisions whose emitted child fails verification.

`CheckpointPrefixProducer.resume_supported` proves both saved witnesses are zero outside the submitted application's live extent. Every successful retry interpolates two checked rows at the original and replayed oracles. Both rows have zero tails, interpolation preserves those zeros, and any timeout or missing result contributes at most the zero fallback. Induction carries the property through all 64 scheduled stages. Consequently the discarded-tail reporter can never win seeded Module-SIS on any seed, prover or tape (`CheckpointPrefixOpening.never_wins`). Its contribution to the rejection bound is exactly zero, leaving the full rejection probability to account for (`CheckpointPrefixOpening.remaining_eq`).

`CheckpointPrefixOpening.rejected_child` identifies the remaining failures on a false parent's rejected child. The two accumulator commitments differ, the saved witness fails the second accumulator's stacked row equation, or a live ring coefficient exceeds 128 times the child step count. When the commitments agree, supplying a different live witness that passes the child's final check gives a seeded Module-SIS witness by subtraction from the saved opening. The frequency of these failures, the cost of finding an alternative opening, and machine time for producing and checking files remain open.

`CheckpointRestartLoss.seeded` gives a second bound for the deployed root. On a reached later accumulator collision it runs the checked extractor again on the emitted child. A child whose saved witness exceeds the shorter file's final coefficient bound can still start this replay. The original opening already satisfies `v1LaneGamma` at the child's step count. The canonical child is eligible exactly when the commitments agree and the saved witness satisfies the second accumulator's row equation (`CheckpointPrefixProducer.emitted`). A failed eligibility check is charged at one on that tape. For an eligible child with impossible endpoints, `CheckpointRestartLoss.evidence` bounds the loss by its replay failure mass and its two primitive reporter advantages. The hash reporter includes reached accumulator collisions on that second replay. `CheckpointRestartLoss.calls` charges at most `2S + 3N + 330` primitive queries per restarted reporter, where `S` bounds the original prover and `N` is the per-replay retry allowance. The public verifier still enforces its final bound.

`CheckpointRestartChain.seeded` follows every eligible intermediate restart. Each reached accumulator collision on a false file produces a positive-length child strictly shorter than its parent. At zero steps an accepted intermediate claim already has the empty history. The resulting 64-level bound charges checked replay failures, state-domain hash reports, seeded Module-SIS reports, and reached children that fail the commitment or row test. The rates of these events remain open. After a path of length `k`, `CheckpointRestartChain.calls` bounds each reporter by `2(S + kN) + N + 330` primitive queries. Machine running time remains open.

`ClearFile.seeded_failed_row_restarts` carries the failed-row classification through all 64 stages. `CheckpointRejectedBytes.restart_case` starts with a reached accumulator collision and rejection of the emitted kind-14 child by the intermediate restart check. It identifies the exact saved witnesses used to encode those child bytes. A rejected child first charges unequal running commitments or a zero fresh commitment. With equal commitments and a nonzero fresh commitment, it charges the original failed-parent return. For a decoded, checked parent with impossible endpoints, `CheckpointRejectedBytes.rejected_rate` bounds the one-step rejection probability by the mass of rejected runs with either remaining commitment condition, the signed deployed-versus-ideal test gap, and the ideal sampling bound. Its query and capacity hypotheses apply to the producer at that reached stage. Given a valid saved parent opening, equal commitments, positive iteration and zero embedded fresh commitment, `CheckpointRejectedBytes.zero_fresh_challenges` proves that the same saved witness meets the folded commitment equation and coefficient bound for every permitted challenge. The failed embedded row still needs a separate argument. `CheckpointRejectedBytes.residual_eq` proves that these charges account for the previous rejection loss on every eligible parent with impossible endpoints. The equality preserves the loss until the individual terms can be bounded.

In the zero fresh commitment case, a valid fresh opening gives checked seeded Module-SIS bytes by `ClearFile.zero_fresh_opening`. The first F′ iteration-guard row rejects an all-zero witness for every public input. For a positive embedded iteration with matching commitments, `CheckpointZeroFresh.returned_opening` compares the saved running witness with a bounded opening of the same embedded file. A difference gives a checked kernel vector. Equality makes the interpolated fresh witness zero and invalid. `CheckpointZeroFresh.reached` fixes the original embedded file and saved running witness at a clean reached collision. Across uniformly chosen permutation completions of the located prefix of length `n`, the chance that this candidate passes the initial equation is at most `27/q² + (36 + 12n)/(q⁴ − 1)` when `n + 6 ≤ q¹²`. The second term pays for reused capacity values. `CheckpointZeroReplay.reached` allows a continuation to change its file and witness. At the same logged initial address, a usable return either gives checked binding evidence or preserves the initial test value. Over all uniform completions, the probability of obtaining neither binding evidence nor an explicit final-equation, reading, or sumcheck discrepancy is at most the probability of no usable return plus the same bound. That no-return term depends on the particular prefix.

`CheckpointZeroRetry.saved_miss` averages over the original ideal permutation runs with the history tape fixed. It counts a usable saved return whose finite retry yields no distinct rate tuple at its original address. `CheckpointZeroRetry.saved_failure` also counts a returned alternate with neither checked binding evidence nor an explicit discrepancy. For `n` attempts and `padding` extra sampling bits, this second event adds at most `n(27/q² + 2^(−padding))` to the miss bound. For positive query allowance, `CheckpointZeroRetry.saved_failure_bound_floor` proves that the displayed upper bound is at least `1/q` for every retry count and padding. This limits the probability estimate from charging all attempts. `CheckpointZeroRetry.saved_stopped` bounds the same event by averaging over the original return and the first marked retry. For the guarded original program’s query allowance `N` (including scheduled history calls and both row checks), the additional charge above the retry miss bound is `capacityLoss N + N(27/q² + 2·2^(−padding))`. This removes the retry count from the projection term. A discrepancy may concern claimed readings or a nonzero sumcheck polynomial that vanishes at the sampled challenge. Recovering the original predecessor from such a discrepancy, charging the extractor’s work, and transferring the ideal bound to the deployed permutation remain open.

`CheckpointZeroRound.saved_crossing_loss` starts from a usable zero-fresh return of the original saved program under a uniform ideal permutation. If its discrepancy polynomial is nonzero but vanishes at the sampled challenge, the extractor selects the first such round and retries there. For any fixed history tape, the theorem bounds the joint probability of that event and no byte-checked digest or seeded Module-SIS report. The factor of 25 accounts for which round the original file selects. `CheckpointZeroDistribution.saved_two_stage` applies it to the first marked return of the initial retry when its rates differ from the original. At a fixed fresh capacity profile, the probability mass of a bounded statistic on selected returns is at most its original uniform mean plus `2·2^(−padding)`. Charging the original program for its choice of physical address adds a factor of `N` and a capacity loss. Both stages keep the history tape fixed and use separate retry tapes. After the two stages the remaining discrepancies concern the final equation and the fresh or running witness readings on the alternate. The bound on these experiments covers oracle probabilities. A full machine-work reduction and a deployed permutation transfer remain open.

`CheckpointParentGate.saved_accounted` rechecks the public parent equations in each replay’s permutation. Its ideal loss includes the original mass rejected by that check and charges unclean checked traces against capacity. A terminal failure after the check requires incorrect fresh or running readings. On a reached deployed accumulator collision at iteration two or later, `CheckpointParentGate.preserves_reached` retains the original saved submission under the history invariant and depth bound.

`CheckpointGatedStacking.replay_outside_root` compares an original usable row and a compatible usable return at its physical stacking address. For either side, the claimed and actual vectors agree across those returns unless the comparison yields checked binding evidence. Outside the roots of the original side’s discrepancy polynomial, the alternate therefore gives accepted report bytes or a nonzero stacked witness row. This implication requires a returned alternate that passes its own parent checks. For a side already known to differ, `CheckpointGatedStacking.silent_return_bound` bounds the fraction of unused replies admitting even one compatible checked continuation with a zero row and no accepted report. For a prefix of length at most `N < q^16`, this fraction is at most `(3/q²) q^16/(q^16−N)`. The frequency of a usable return and the link from a nonzero row to the original predecessor remain open.

`CheckpointGatedRetry.saved_extraction` adds a finite retry at the physical stacking address of the selected return. If a fresh or running reading differs while both witness rows are zero, the selected file’s stacking challenge masks that difference. A successful retry supplies bytes accepted by the digest or seeded Module-SIS checker. The loss bound starts with eligible original raw returns and includes gate rejection, dirty traces, unsuccessful selection, finite sampling and retry exhaustion. The history tape stays fixed. The three retry tapes are independent. The remaining row is on a selected file with the original embedded statement and the same saved witness. This fixes the input accumulator, fold index, fresh commitment and public state. The selected proof messages and challenges can still differ. Recovery of the original predecessor, full machine cost and the deployed permutation transfer remain open.

`CheckpointGatedRetry.rooted_parent_binding` recovers the checked outer opening on every return of the root-checked retry. The saved outer accumulator equals the embedded next accumulator or the two state preimages give a winning domain-tagged sponge collision. The producer checks the root's public output hash on the same completed scan, even when the opening was saved earlier. `CheckpointSavedRoot.preserves_accepted` proves that this check preserves every raw return on a deployed-accepted root in that world. `ClearFile.saved_root_retry_bound` includes failed alternate selections and exhaustion for this producer. `CheckpointSavedRoot.reported_row` emits collision bits from the same scan when the accumulators differ, at the same mixed-oracle call bound. In the equal-accumulator case the saved witness passes the positive-iteration embedded row at deployed challenges. `ClearFile.saved_deployed_child` proves that a positive-iteration saved return from an accepted deployed root passes the complete embedded child check at the child’s own fold index, or the same scan emits collision evidence. The proof tracks both counters and the public key through the saved state. A replay using the fully verified producer checks the child in its own permutation world. `CheckpointGatedRetry.verified_extraction` prices finite retries of that producer and proves the subsequent parent-equation gate loses zero mass. For a clean verified child with a nonzero stacked row, `ClearFile.verified_row_retry` bounds the joint ideal probability of reaching that child and returning no checked report after finitely many retries. The retry chooses the stacking or final challenge from the original return. `ClearFile.saved_zero_binding_rate` transfers this bound to the alternate selected by the outer retry. It charges dirty alternates and exhaustion, and every successful outcome supplies byte-checked evidence. The rate covers eligible verified saved returns with zero fresh commitment under an ideal permutation. `ClearFile.rejected_predecessor_gate` identifies a concrete coverage limit. At a reached deployed accumulator collision of iteration at least two, ineligibility of the emitted predecessor bytes for the inner-prefix restart forces the verified producer to return none. The verified-return failure statistic then assigns zero to that run. Covering those rejections requires a bound on the raw parent return or on a separate checked report. The local work of computing and encoding evidence also remains to be priced.

`ClearFile.seeded_verifier_target` handles reached accumulator collisions at iteration two or later on the original deployed run, including when the emitted shorter file is rejected. The reporter retains the original application header, the embedded fold statement and proof, and the outer accumulator with its opening. Its winning check recomputes the embedded verifier output under the sampled key and checks that the two different accumulators have equal digests. `CheckpointTargetCollision.program_calls` bounds the reporter’s primitive oracle calls by twice the raw producer budget plus the scan budget summed over the 64 scheduled stages. The public false-file bound also charges missed history replays, state-hash collisions and seeded Module-SIS reports. `ClearFile.verifier_target_experiment` realizes the deployed target rate with the reporter and both digest evaluations using the same permutation. `CheckpointTargetCheck.experiment_calls` adds at most 330 forward calls for these two digests. Seeded fold verification, opening verification and decoding are local computations outside this call count. `CheckpointTargetTrace.projected_collision` proves that when a common query history contains both digest traces and admits unique sponge chains, unequal accumulators with equal digests reach distinct terminal states whose first four words agree. `ClearFile.verifier_target_ideal` bounds the reporter’s success for a uniform permutation and a producer fixed independently of it. It charges capacity crossings and the chance that a fresh answer agrees on the first four words with an earlier answer. The latter uses sampling without replacement over the actual adaptive log. Fold verification uses the local deployed function in this experiment. `ClearFile.verifier_target_recheck` gives a second experiment that recomputes the fold output with 33 scheduled transcript reads through the shared permutation. At the deployed permutation it preserves original winning reports within the transcript-call allowance and identifies winning reports above it. The per-application forward-call bound for the schedule is `33 * rowCost`; the two final digest evaluations add at most 330 calls. This version uses the deployed public-parameter digest and running-accumulator digest as transcript inputs. `CheckpointSetupAddress.first_hit_bound` separately checks the first physical call of the public-parameter hash. Its first eight rate words determine the seed, so the probability that any application for a fresh seed hits one of P preselected addresses is at most P divided by the seed count. `ClearFile.setup_fold_recheck` recomputes both of those transcript inputs with the shared permutation. The allowance meters the actual calls for setup and the fold; exceeding it yields a separate deployed event. `CheckpointSetupFold.deployed_calls` bounds this cost by the key hash calls, 165 running-digest calls and 33 times the per-application row cost. `ClearFile.setup_fold_ideal` bounds the resulting ideal experiment, including both final digests. Domain-tag derivation and the opening’s matrix computation still use local SHAKE.

`CheckpointPresetReturn.setup_experiment` bounds the chance of re-entering a fixed, consistent preset during the full forward-query experiment under a uniform completion of that preset. Consecutive calls of a duplex chain preserve the previous reply’s capacity, so crossing from outside to inside requires an outside call whose reply matches a preset input capacity. The estimate counts distinct preset input capacities and charges all online calls. `CheckpointTargetBirthday.preset_match_bound` prices a match on four output words if either input is new, even when two entries already in the preset match. For programs with both forward and inverse access, `CheckpointChainOrigin.inverse_chain_bound` bounds the probability that any fully recorded duplex chain from the specified roots uses an entry outside the preset first exposed by an inverse query. The roots and consistent preset are fixed before the permutation completion is sampled. For the setup digest specifically, `CheckpointSetupProjection.seeded` averages over an independent uniform seed and permits the application to be selected after the queries. It charges a first-address preset hit, capacity collisions for all tag roots, and a fresh forward reply matching the first four rate words of a block in the fixed target set. The bound counts at most two field words of tag choices. It applies when each entry of the setup evaluation appears in the preset or the query log. `CheckpointSetupProjection.fold_start` then bounds the first physical query of the fold transcript landing in that preset. Its first four rate words are exactly the recomputed setup digest. The bound permits an adaptive application, fold, and continuation. With every fold query also recorded, `CheckpointSetupProjection.fold_order` charges the same loss for the entire fold trace failing to occur in chronological order among newly exposed forward queries. An inverse reply or a repeated query cannot supply an additional position in that list. `CheckpointRoundOrder.rate` applies this to the six sumcheck challenges at indices 2 through 7. Each challenge uses the leading two rate words of a distinct forward-first reply, in increasing log order. The intervening queries and later choice of file are allowed. For a fixed catalogue of six-pair targets, `CheckpointRoundOrder.target_rate` charges that ordering loss once. Its additional term is the catalogue size times `choose(N,6) · (q^14/(q^16−P−N))^6`, where the preset contains P distinct inputs, the complete program makes at most N queries, and P+N is below the permutation size. Every logged forward or inverse call counts toward N. `CheckpointRoundOrder.computed_slice` identifies these six pairs at word offsets 1092 through 1103 of the verifier-computed accumulator digest input in that same permutation world. If digest queries 90 and 91 both belong to the preset, the second input rate minus the first output rate recovers those same 12 words. `CheckpointDigestPreset.rate` bounds this event using at most P² fixed six-pair targets. `CheckpointSharedDigest.rate` bounds the joint event that the two recorded accumulator digest traces reach the same full terminal block and their encodings disagree in the final 874 words (offsets 1104 through 1977). It allows arbitrary consistent preset entries and charges capacity escapes for the accumulator root. `CheckpointDigestProjection.rate` proves the corresponding bound for equality of the four emitted digest words. It charges a fresh forward reply matching a prior four-word projection and allows adaptive queries in both directions. For the captured source and its eligible zero-fresh submission, the same saved witness opens both commitments. Equal commitments fix the first 90 digest queries. A mismatch that shares a terminal then forces computed queries 89 and 90 into the preset, fixing the first two challenge pairs. `CheckpointSavedCommitment.rate` bounds disagreement anywhere in those two accumulators at equal digest output. Its catalogue term uses P² targets and two ordered replies. The bound applies on eligible runs with the specified traces recorded. For the capped byte verifier, `ClearFile.checked_equal_commitment_rate` proves coverage directly from acceptance. The producer may choose its report after forward and inverse queries. The bound charges the producer, the setup-and-fold allowance and 330 digest calls. For a consistent preset, `CheckpointCheckedDigest.mass_split` splits the total accepted report probability exactly into equal and unequal commitments for the original bytes and sampled permutation. For arbitrary commitments, `CheckpointCheckedDigest.accepted_rate` bounds total accepted report probability by the six-pair query bound plus one residual. The residual counts accepted reports where the claimed and computed digest paths use distinct preset entries with equal output capacity. Its mass is zero when the preset has distinct output capacities across distinct entries. `ClearFile.checked_preset_join_rate` further requires those entries at the same index j ≤ 90. Both paths are entirely in the preset through j and coincide from j+1 onward. `CheckpointDigestProjection.joined_commitment_prefixes` places both first commitment inputs in the preset and proves that the accumulator encodings agree from word 12(j+2) onward. For j ≤ 88 the common suffix covers every field after the commitment. In this case `CheckpointJoinedRow.joined_row_or_late` proves that the report’s witness satisfies the computed row equation and opens the distinct claimed commitment. It therefore fails the computed running relation. For j = 89 or 90 some challenge words precede the common suffix. The two ordered preset prefixes determine the difference of all 1,088 commitment coefficients, even when the common suffix varies between runs. `CheckpointJoinOffset.checked_preset_opening` shows that the report’s witness opens the computed commitment plus that fixed difference. `CheckpointJoinOffset.zero_replay` compares two accepted zero-fresh reports using the same prefixes, seed, application and incoming commitment: differing witnesses yield a byte-checked chain Module-SIS report. For a fixed finite catalogue, `ClearFile.checked_zero_join_retry_rate` bounds the joint mass of marked original reports for which finite replay at the selected physical fold query misses. It averages over an independent setup seed and completions of the same preset. The bound charges unavailable sites and scales with catalogue size. Each label fixes the application, incoming commitment and ordered digest prefixes for that seed. At join index 90 the 91 entries of the computed prefix determine all 1,088 incoming coefficients. `CheckpointJoinedRetry.last_prefix_report` therefore allows the label to consist of the application and prefix pair alone for this case. At index 89 the prefix determines the first 1,080 coefficients. On a return, `CheckpointJoinedRetry.returned` identifies the two decoded witnesses as equal or gives a byte-checked Module-SIS difference. On a successful matching retry with equal witnesses, `CheckpointJoinedRetry.returned_opening` characterizes the opening of the original computed accumulator by the replay witness. The commitment offset encoded by the two digest prefixes must be zero, and the saved witness must satisfy the weighted row on the original computed accumulator. The checked report already supplies the extraction norm at that step. When the original permutation is deployed, `CheckpointJoinedRetry.original_deployed_report` proves that the original report bytes win the target digest game for any successful matching return. This uses the original report’s gate and holds even for identical witnesses. An ideal-world return requires a separate transfer to use that conclusion on the deployed permutation. For an extracted zero-fresh frame below 64 folds whose saved witness also opens the embedded incoming commitment at coefficient bound 16,384, `CheckpointJoinOffset.eligible_join_challenges` localizes a distinct preset join to index 90. The claimed and computed accumulators differ in at least one of their first two sumcheck challenges, and the computed pair belongs to the catalogue decoded from the preset. For a successful matching retry with distinct preset entries, `CheckpointJoinedRetry.original_join_cases` establishes the alternatives on the original bytes without an eligibility premise. Either the fixed offset is nonzero and the original report’s witness fails to open the computed commitment, or the same index-90 challenge discrepancy occurs. The catalogue can use any reference permutation fixed in advance that agrees with the preset. Covering reached parents and bounding failures of these two conditions remain open. Permutation-dependent preprocessing, transfer to deployed Poseidon2 and local machine work remain open.

`ClearFile.original_final_replay` starts from the original two-sided producer at a uniform seed and a uniform completion of a fixed preset. It bounds the joint probability that a nonzero-fresh file passes the metered fold check and lacks a resumable final query with the following properties. Every permutation agreeing with the saved prefix gives the same final challenge address for the **original file**, and running the saved continuation yields exactly the producer’s bytes in that permutation. If the saved history has length H, counting preset entries and repeated queries, a uniform completion yields the identical bytes passing the fold check with probability at most ((1 + 2⁻¹⁷¹)/5⁶⁴) · q¹⁶/(q¹⁶ − H). The same bound separately applies to all matching returns, including different bytes, that pass the fold check at that address with the original seed, application, incoming commitment, nonzero fresh commitment and decider witness. For two such returns, `CheckpointOriginalSite.matching_challenge` proves that their decoded final folding challenges agree. A continuation may fail the fold check. Its probability of returning a usable alternative for the same predecessor remains open. The fold check here recomputes the fold and runs its final decider. The full file verifier also checks the output-state hash.

For two matching returns at the same final address with the same decider witness, distinct decoded challenges force the original fresh commitment to be zero. Any valid fresh opening would then supply a checked seeded Module-SIS report (`CheckpointOriginalSite.equal_witness_distinct_challenges`). `CheckpointOriginalSite.equal_witness_candidate` also allows the first two returns to use different final addresses and query allowances. It proves that the saved witness opens the incoming commitment and that the interpolated pair fails the original validity predicate. Any other passing return with the same application, seed and commitments and a different decider witness yields a checked Module-SIS report by subtraction, even at a different final address. Obtaining such a return remains an extraction obligation. The positive-step kind-14 verifier checks the folded output with the decider witness. To descend, `FoldClaim.Extracted` requires an opening of the incoming running instance at the earlier depth and a satisfying witness for the original fresh instance. After extraction, the original fresh witness decodes to the embedded transition. The outer output-state check and that transition authenticate the running accumulator through its digest. `Pending.advance` compares the original hash inputs and returns the collision pair when they differ.

`ClearFile.full_file_positive_replay` checks the original output-state hash and the strict fold decider in the same replay permutation. A run that needs more than the total permutation-call allowance returns failure. The state check charges for the application key digest, the running accumulator digest (165 calls), and the hash of the step, endpoints and digests. `ClearFile.full_file_replay_calls` bounds calls for arbitrary submitted bytes. `ClearFile.full_file_replay_deployed` proves agreement with the deployed verifier model, including its zero-step case, when the decoded application's allowances suffice. These are permutation-query bounds. The probability of getting an opening of the original inputs remains open.

`CheckpointOriginalInitial.original_outcome` starts with a positive-step original file passing the full replay check, with zero fresh commitment. The producer may choose the file and witness after seeing replies. The extractor recomputes its first sumcheck address and looks for its first forward query there. If it finds that checkpoint, a uniform permutation completion preserves the producer prefix. A matching replay must pass the full file check, retain the **whole original fold statement**, and use the same first sumcheck address. The probability of obtaining neither checked seeded Module-SIS bytes nor a sumcheck discrepancy for the returned witness paired with the zero fresh witness is at most the probability of no matching return plus $27/q^2+(36+12H)/(q^4-1)$, where $H$ counts entries in the saved query history and $H+6≤q^{12}$. On the discrepancy branch the first reported polynomial differs from the candidate’s honest one. Either a nonzero difference polynomial of degree at most eight vanishes at its round challenge, or the final reduced claim differs from the candidate evaluation. In the second case, at least one of the five reported fresh readings or the last running reading differs from the candidate’s value at the replay’s own challenges. The six physical reply blocks encode the batching challenges after recomputing both statement digests in that permutation. `CheckpointOriginalInitial.locate_calls` bounds the search in permutation queries. Coverage of an absent, inverse-first, or preset address, the probability of no match, and the contributions of round roots and terminal mismatches across adaptive returns remain open.

For the same located zero-fresh retry, `ClearFile.original_first_sumcheck_retry` retains the original saved witness on the sumcheck branch. It identifies the first of the 25 rounds where the reported and honest evaluations agree after a false start. Every earlier evaluation differs. If all 25 differ, a reported fresh or running reading disagrees with the candidate. On the discrepant side either the different vectors have the same stacking projection or a candidate row is nonzero. As in the [PaperLib contributors’ sumcheck proof](https://github.com/google-deepmind/formal-papers/blob/642cfe616ff9cac7357068d0bb3f4043ef4a7be6/PaperLib/Computability/Complexity/MultilinearSumcheck.lean#L441), the degree bound applies to the difference polynomial fixed before the challenge.

`CheckpointFirstSumcheck.retry_root_bound` prices one fresh physical round address on an ideal permutation. The verifier recomputes the setup and accumulator digests in that world and absorbs the current round message before squeezing the two field elements. Given a saved history of length H and an unused reply drawn uniformly, the chance that adaptively returned, rechecked bytes have their first root there is at most $(8/q^2)q^{16}/(q^{16}-H)$ plus the mass of such hits with changed inputs. Those inputs are the statement, saved witness, early challenges, messages through that round and earlier round replies. The local root estimate concerns successful returns at the selected address. The original retry theorem counts missing matches separately. `CheckpointRoundPrefixMatch.physical_difference` proves that matching physical round addresses fix the difference polynomial when both traces are recorded in a history with unique duplex chains, the replay preserves the original prefix replies, and the two files share their statement and saved witness. For a uniform completion of a fixed history with unique chains, `CheckpointRoundPrefixMatch.changed_rate` bounds the probability that any such recorded pair changes a round input by the capacity-collision sum for the replay program’s query count. The original prefix must already be in the saved history. The alternate prefix may also use queries made on replay. `CheckpointRoundPrefixMatch.accepted_prefix_log` proves the alternate recording condition for bytes accepted by the metered fold check. For an original file that passes the full metered verifier, `ClearFile.selected_sumcheck_root_loss` applies at a located forward query of its producer. If the full verifier trace occurs in fresh forward-query order, every round-prefix call precedes that query in the saved history. Under unique chains and with space for a fresh reply, a uniform completion of this history gives a matching first root with probability at most the degree-eight root bound plus the capacity-collision sum for the producer and metered fold recheck. Matching here requires the original statement, saved witness and round address. This bound measures matching first roots, so a failed replay contributes zero to it. A full extraction bound still has to count those failures, the original runs outside the checkpoint hypotheses and terminal reading discrepancies.

`CheckpointOriginalFirstRoot.rate` lets the original checked file determine the round. On an accepted run with a first agreement, it retries at that round’s physical address under a uniform completion. For rechecked returns with the original statement, saved witness and physical round address, it charges changed polynomial inputs to the capacity-collision term, even when the replay’s first root moves. A return with a first root at the original round also incurs the degree-eight root term. For an incorrect starting sum, the same two terms bound matching returns that yield neither an incorrect starting sum with a strictly later first root nor a terminal reading discrepancy. These bounds average over original runs and charge an unavailable or ineligible checkpoint in full. At an eligible checkpoint, a replay without a matching file contributes zero to these event probabilities. `CheckpointFinalEvidence.round_return` also handles a fixed round in a zero-fresh file whose starting sum is wrong and whose earlier evaluations all differ. It requires an ordered run, a located checkpoint with unique chains, a stable running digest and a replay without capacity collisions. For a fully rechecked return at the same key and round address, it obtains a checked digest or kernel report, or recovers the original statement and witness. In the latter case the discrepancy persists through the current round unless the new reply lands on a root of the original nonzero polynomial. After all 25 rounds, `CheckpointFirstSumcheck.pending_end` forces a terminal reading mismatch. `CheckpointStatementVisit.physical` counts missing checkpoints, bounds finite retry exhaustion and prices expected attempts for each fixed round index. `CheckpointSelectionLaw.fold_retries` scans all 25 rounds, then stacking, sigma and the final challenge. Each stage locates its address afresh from the starting history in the first accepted replay of the previous stage. A file without an applicable address stops the scan with zero additional charge. When the starting history length plus the producer’s Q-query bound is below q⁵, the mean number of resumed attempts over original runs is at most 28Q. The probability charged for missing physical returns is at most the sum of the 28 unavailable-checkpoint masses and Q/(1 + trials) for each stage. This counts physical returns for the specified application filter. The extractor still needs to connect returned evidence to the original opening and pay for the work inside each attempt.

`ClearFile.selected_terminal_sigma` starts with a checked zero-fresh original file and a nonzero candidate row on a specified side. For a producer with a stated query bound and a located forward query at the physical `fold/sigma` address, the ordered original trace, unique saved chains and space for a fresh reply suffice for the following bound. A uniform completion gives a checked seeded Module-SIS report or a matching file with a nonzero final decider equation, except for the mass of missing matches, the single-challenge affine root bound and the capacity-collision sum for the producer and fold recheck. A matching file passes the metered full verifier, has the original public statement and reaches that same physical address. The replay may change the final fold message and later challenges. The two row coefficients depend on the saved witness and on inputs authenticated before sigma, including both claim vectors. For a checked zero-fresh file with a nonzero final equation, `ClearFile.selected_terminal_report` runs the continuation at its located final address. A matching replay need only pass the metered full verifier with the same public statement and final address. The chance of obtaining no checked seeded Module-SIS report is at most the probability of no match plus the final-challenge root bound and the capacity-collision sum. This uses the same order, uniqueness, space and query-budget hypotheses at the final address. `ClearFile.selected_terminal_descent` composes these two uniform completions. When the sigma replay yields a matching file with a nonzero equation, the second retry locates that file’s final query in the same producer, starting from the saved sigma history. Both stages test the kernel report against the original witness. The final checkpoint must contain the pre-final verifier calls, including calls already saved at sigma. An unavailable checkpoint, a missing call, nonunique chains or insufficient room costs one on that branch. At an eligible final checkpoint the bound charges missing matches and the root and capacity terms at its actual history length. The bound still requires a located, eligible sigma checkpoint and leaves the probability of missing matches over original runs open.

At a fixed seed, `CheckpointStatementRate.rate` averages over original runs, allowing the submitted file and application to depend on the run. Its failure event starts with a decoded fold accepted by the full metered verifier. A successful retry returns verified bytes for the original key at the same physical sigma address and either preserves the public statement or supplies two distinct running accumulators whose digest report passes in the replay permutation. The bound counts an unavailable or ineligible original checkpoint in full. At a usable checkpoint it charges the probability of missing a verified same-key, same-address return and a capacity term for the producer and fold recheck. The remaining two terms bound changes to the original digest across completions. The digest report checker reads at most 330 permutation replies. On the deployed permutation it agrees with the v1 byte checker on the emitted pair. The rate theorem uses ideal permutations.

`CheckpointStatementVisit.physical` runs up to `n` independent uniform completions from the forward query selected by the original accepted file, at sigma or at its final challenge. For a producer bounded by `Q` queries and starting history `h` with `h.length + Q < q⁵`, original-run mass exhausting the retry is at most the mass with no available forward checkpoint plus `Q/(n+1)`. Only an accepted positive-step fold admitted by the fixed filter enters the failure event. A selected address already in the starting history, first exposed by an inverse query, or absent from the producer trace contributes to unavailable mass. Expected attempts over all original runs are at most `Q`. Each success passes the full metered verifier at the original physical address and seed. The application filter is fixed before the run. Allowing every application covers adaptive choices and permits a replay to return a different application. A filter admitting only a preselected application guarantees that both files use it. These bounds count retry attempts. Sampling uniform permutation completions and running the resumed producer and verifier have separate costs.

`ClearFile.terminal_physical_retries` takes the first accepted replay at the `fold/sigma` address and then searches at that replay’s final address. It charges both unavailable-checkpoint probabilities, both finite retry bounds and the original mass with unordered verifier calls. For an ordered trace, the located final checkpoint records the earlier `fold/sigma` query, including for files chosen after observing replies. The proof averages over original runs, so selecting the first successful sigma replay introduces no multiplier on the final-stage loss. These searches match physical addresses and the application filter. Comparing the resulting openings still requires binding their statements and witnesses. `CheckpointSelectionLaw.two_cost` bounds the expected total number of attempts at both addresses by twice the original producer’s query bound. A failed first search incurs no final attempts. The bound counts each resumed trial once, irrespective of its internal cost.

`ClearFile.selected_final_physical_evidence` searches for the final checkpoint afresh from the starting history in the world of the first successful sigma retry. For an ordered replay with a located final checkpoint, `CheckpointReplayPrefix.final_keeps_sigma` proves that it retains every pair from the original saved sigma prefix. It counts a missed sigma retry, then measures final extraction failure on checked, positive-step returns with zero fresh commitment and a nonzero final equation. The final search accepts the first fully rechecked file with the same key and physical final address. The public statement and witness may change. A change of running accumulator can yield a digest report checked in the replay world. A change of witness on the same statement can yield a seeded Module-SIS report. With neither report, a stable original digest and clean recorded traces force the final reply to be a root of the original equation. The bound charges exhausted retries, unavailable or ineligible checkpoints, and the probability that replay changes the original digest. The degree and capacity losses are weighted by the expected final attempts. For a checked original with zero fresh commitment and a checked same-key, same-address sigma return preserving the public statement, `CheckpointFinalEvidence.original_evidence` ties the reports back to the original file.

`CheckpointRowEvidence.rate` starts one stage earlier. Its event is a checked original file admitted by the application filter, with zero fresh commitment and a nonzero candidate row on either side. The first successful sigma replay can furnish a checked digest or seeded kernel report directly. To continue to the final retry, it must preserve the original public statement and saved witness and have a nonzero final equation. An accepted replay failing both tests counts as failure. The bound charges missing checkpoints, exhausted searches, the two digest timing losses, changes of key at the sigma address, and the affine, final-root and capacity losses weighted by the expected attempts. The final-stage estimate averages over original runs to account for the first successful sigma selection. A preselected application makes the sigma key-change term zero (`CheckpointRowEvidence.fixed_key_excess`). The final-stage bound retains the probability of exhausting the same-key physical search. The earlier case where discrepant reading vectors have equal stacking projections still needs a replay at the stacking challenge. These bounds use ideal permutations and count no deployed machine or hash costs.

For decoded bytes that pass the full replay check, `CheckpointOriginalInitial.checked_projection` takes a reading mismatch and identifies a side whose reported and recovered vectors differ. Either their projections agree at the physical stacking reply or one of the candidate’s two ring row equations on that side fails. `CheckpointTerminalStatement.selected_stacking_rows` retries the original physical stacking address until a same-key file passes or the trials run out. Given a zero fresh commitment, a terminal reading discrepancy, stable setup and running digests, the fold verifier’s calls appearing in order among the new forward queries made by the producer and the metered fold recheck, and a located checkpoint with unique chains and unused replies, a return yields a checked digest collision, a seeded kernel report or a nonzero candidate row on that side, except for the charged root and capacity events. Exhaustion counts as failure. Both error terms are weighted by expected attempts. The prefix identifies the public statement or the digest collision even when later proof bytes change. At a fixed application and seed, `CheckpointStatementRate.original_reading_rate` averages over original runs. On checked zero-fresh files with a reading discrepancy, a missing checkpoint or unusable prefix counts as a failure. The bound charges missing checkpoints across all passing files for that application, the producer’s query bound divided by one plus the trial count, and the average charge for unusable prefixes and replay errors. `CheckpointRowEvidence.exposed_return` identifies the row in the producer’s full output on the selected permutation. For an ordered replay with a located sigma checkpoint, `CheckpointReplayPrefix.sigma_keeps_stacking` retains the selected stacking reply and its entire earlier history. `CheckpointRowEvidence.terminal_reading_rate` bounds the sum of the initial reading failures and the subsequent row-failure score on first successful stacking returns. This charges missing sigma checkpoints and exhausted retries across original runs. The sum can charge a later failure even when the stacking return already supplies evidence.

`CheckpointRowEvidence.sumcheck_scan` carries that terminal score through all 25 physical sumcheck rounds at the same application and seed. At each round with a pending discrepancy in a checked zero-fresh file, a missing or unusable checkpoint costs one. At a usable checkpoint the charge includes exhaustion plus the root and capacity bounds weighted by expected attempts. The total is bounded by the sum of those charges over original runs plus the terminal score bounded by `terminal_reading_rate`. The scan continues after a physical return even if it already supplied evidence or incurred a failure charge. At sumcheck and sigma checkpoints the evidence test uses the report bytes produced from the selected continuation. At the final checkpoint, the failure score counts runs where `CheckpointFinalEvidence.terminalOutput` returns no bytes. `terminal_output_sound` identifies the selected rechecked file and proves that the emitted bytes encode either a seeded vector satisfying the break condition of the fold entering the final retry or a digest collision checked in the selected replay’s permutation. The post-selection report check takes at most 330 permutation queries.

`CheckpointFinalEvidence.original_reports_deployed` starts from the producer’s original bytes and seed, retains that fold across the 29 checkpoints and stops at the first report that its check accepts in the original permutation. A missing address, unavailable checkpoint, inconsistent saved history or exhausted retry ends the scan without a report. At the deployed permutation every emitted report passes the deployed byte checker. The theorem holds for every choice of retry tapes on compatible histories. At each checkpoint, `stage_drift_rate` bounds the mass of selected reports changing between the two permutations by twice the original mass of a query-order or running-digest failure.

For a fixed application and seed, `CheckpointScanComparison.original_miss_rate` bounds the joint probability that an original file passes the chosen filter and the scan returns no report. The original permutation is uniform over completions of the starting history, whose length plus the producer’s query bound must be below q⁵. Each reached retry draws a fresh tape. Checking reports in the original permutation adds the stage drift charges and the mass of digest collisions checked in the preceding permutation to the comparison scan’s miss probability.

`CheckpointRowEvidence.pending_miss` bounds that comparison probability for a checked file with zero fresh commitment and a false initial sum using `sumcheck_scan`. Each continuing replay preserves the original running accumulator and saved witness through the 25 rounds. At a terminal reading discrepancy, `comparable_stacking` bounds the remaining three checks by the two terms in `terminal_reading_rate`. Missing returns and exhausted retries count as failures. `CheckpointRowEvidence.zero_fresh_scan` adds the initial challenge before these 28 checks. It bounds the joint probability that a checked zero-fresh file returns no report, including when its original sum agrees. At a usable initial checkpoint, the charge is retry exhaustion plus the expected number of attempts times the initial polynomial-root and permutation-capacity terms. A missing checkpoint or unusable prefix costs one. The producer used for replay now runs the metered fold recheck and returns its original bytes. `withFoldCheck_calls` bounds its queries by the original budget plus the fold allowance. `CheckpointScanComparison.checked_unavailable` proves that any selected, unavailable address requires a query-order failure in the original producer plus recheck. This includes addresses the producer itself never queried. `checked_missing_rate` bounds the probability that any of the 29 selected addresses is unavailable on the same original run, over independent uniform setup seeds and permutation completions, using the original query-order bound. To apply `zero_fresh_scan` to this producer, use the combined query budget and allow its verifier check to charge the fold allowance again. Retry exhaustion is charged separately.

`CheckpointScanComparison.opening_miss` bounds failure to decode a valid opening for the original fold by the probability of no report plus the probability of a digest collision checked in the original permutation. Kernel bytes decode directly with the history caller’s `readOpening`. A digest report still costs a stage miss. Applying the ideal no-report bound to the pinned Poseidon2 world requires bounding the signed difference between its no-report probability and the ideal average. This transfer, the digest probability, unusable-prefix losses, and the opening machine’s full costs remain open.

`CheckpointSelectionLaw.finite_selected_weight` follows the original producer’s adaptive queries. At a usable fresh forward query selected by the file, each retry draws unused output from finite bits and applies two swaps to a permutation fixed by that original run. For any score in [0, 1], the expected score of the first successful retry is at most the original score plus `tries / 2^slack`, both weighted by the event that the original file selects an address outside the starting history. Exhausted retries contribute zero to this success statistic. At the history boundary, `AdaptiveFoldProjection.packet` carries the setup and optional fold. The raw file check also needs the step count and the start and finish states for its public state-hash check. `Pending.Good` supplies the state-hash equality for a good pending fold. There is a separate norm obligation. At step `i`, fold acceptance uses `v1LaneGamma i`, while the deployed final check uses `128 * i`. The inequality `v1LaneGamma_ge` goes from the deployed bound to the extraction bound. Reconstructing an accepted raw file from a reached packet requires the tighter bound or a separate charge for its failure.

**Equal-witness replays.** `ClearFile.equal_witness_full_replay` starts with two files that pass their rechecks, share a fold statement and saved witness, and have distinct decoded final challenges. They establish the incoming commitment and coefficient bound. The saved witness opens the original running accumulator exactly when its weighted row equals the original target. Deriving that equality remains open, and a full fold opening also requires a satisfying fresh witness. With weaker commitment-only matching, `CheckpointDeciderLine.equal_witness_reference_target` shows why a replacement reference target can invalidate the row. The finite retry that can produce evidence once the final equation is nonzero is `CheckpointScanComparison.finite_final_retry_rate`.

For an opened original packet below depth 64 and an opened alternate with the same public fold statement and witness at distinct decoded final challenges, `CheckpointScanComparison.finite_equal_witness_entry` identifies the scan for that original packet. The two commitment equations force its fresh commitment to zero. `CheckpointScanComparison.equal_witness_scan_entry` gives the corresponding entry condition for a reached deployed fold with sufficient verification allowance.

`CheckpointScanComparison.finite_equal_witness_scan_rate` bounds the joint probability of opening a zero-fresh packet below depth 64 and returning no report over 29 checkpoints. The application, seed and stage producer are fixed. The original permutation is uniform. Each retry changes the selected reply on the current permutation using two swaps, and each reached checkpoint receives its own finite tape. The theorem takes the combined query bound N < q⁵, retry counts and sampler slack as parameters. It charges exhausted retries, unusable prefixes, masked discrepancies and digest evidence lost on the original-world recheck.

The initial challenge spans six permutation replies. Conditioning on the original query trace fixes the file and its saved witness. The first resampled reply and the next five replies can then be compared to six uniform blocks, with an explicit collision charge. In the 25 sumcheck rounds, a continuing return preserves the inputs of the current discrepancy polynomial and carries the false claim forward. A differing terminal reading leads to a nonzero stacked row, then a nonzero final equation, or to kernel or digest evidence. Both reading sides enter the bound when the side depends on the run. `CheckpointScanComparison.finite_fold_retry_rate` gives the individual round and terminal bounds.

`CheckpointScanComparison.finite_packet_scan_miss` equates the no-report probability with the mean of the tape-driven scan. `CheckpointScanComparison.finite_packet_scan_checked` proves that bytes emitted with the deployed permutation as the original pass the deployed report checker. The scan’s probability bound still needs a transfer to deployed Poseidon2. Full machine costs and the remaining history-extraction cases are open. The independent-completion experiment has its own bound in `CheckpointScanComparison.equal_witness_scan_rate`.

For two fully verified returns with the same saved witness, public statement, reading claims, fold coefficient and earlier challenges, `CheckpointDeciderLine.two_returns` separates the running and fresh weighted equations when αF agrees and c differs. Each equation is evaluated at the shared αF. For every such αF, `CheckpointDeciderLine.Equation.shared_alpha_kernel` exhibits a nonzero coefficient tuple that passes that equation for every c. This isolates a limitation of using just the final equation; reachability of the tuple in a verified file is a separate question. For one fixed nonzero decider polynomial at one fresh forward address, `CheckpointDeciderLine.Equation.fresh_root` bounds the root probability under uniform completion of the recorded history. An adaptive producer can choose among several final addresses.

`ClearFile.selected_final_row` starts at a located final query of the original producer, with a passing fold, zero fresh commitment and a nonzero candidate row on a specified side. Either the second row entry is nonzero and the original σ cancels it against the first entry, or the probability of obtaining no checked witness-difference report from a matching return is at most the full probability of no match plus the single-address root bound. The resumed producer chooses its bytes after reading the replacement reply. A match checks full verification, the final address and equality of the earlier inputs defining the row polynomial. The theorem leaves the probability of missing this match explicit.

For a reached original opening in the accumulator-digest branch, `CheckpointDeciderLine.original_aligned_file` characterizes acceptance of the re-encoded shorter file. With matching commitments, six aligned row inputs, counter-safe iterations, depth at most 64 and a witness supported on the live columns, the original predecessor passes exactly when the two accumulator targets agree and every live witness coefficient meets the shorter iteration’s bound. The deployed output-state hash and the embedded transition authenticate their respective accumulators through their digests. Different accumulator inputs with the same digest give checked evidence under `CheckpointOriginalPredecessor.accepted_or_digest`. Equal replay witnesses alone supply neither target equality nor the tighter file bound.

`CheckpointRestartAllowance.original_seeded` bounds false-file acceptance over the setup seed and producer tape. A positive accumulator collision reached during the original history extraction supplies a fold report. The verifier rechecks it with the allowance derived from the originally decoded application, held fixed during the ideal comparison. The bound adds the original history replay loss, the state-hash and seeded Module-SIS report probabilities, and the signed deployed-minus-ideal difference plus the ideal collision estimate for that recheck. It requires a producer query bound and enough permutation capacity for the full checked experiment. For each seed and producer tape, the replay term measures the probability over the extractor’s coins of returning no output. It is zero when the initial decode or header check fails. Under the accepted-file and nonzero fresh-commitment hypotheses of `CheckpointFixedStall.accepted`, this term is one for a producer that always returns those bytes. That example does not establish false-file acceptance. Recovering the predecessor on a missed extraction and pricing the signed transfer remain open.


For a reached original opening in the deployed accumulator branch, `CheckpointOriginalPredecessor.accepted_or_digest` gives an accepted shorter claim with the saved witness or a byte-checked digest collision between the original outer and computed accumulators. It assumes the counters fit the field and the outer iteration is at least two. Its conclusion includes the shorter claim’s hash, fold verification and extraction running relation at its step count. The deployed file uses a tighter norm check. For a root of at most 64 steps and a saved witness supported on the encoded live columns, `ClearFile.original_predecessor_file` characterizes acceptance of the reconstructed kind-14 file exactly. The commitments must agree, the saved witness must satisfy the computed accumulator’s weighted row, and every live witness entry must have infinity norm at most 128 times the predecessor step count. This equivalence also applies when the two accumulators differ. The actual prefix producer supplies live support through `CheckpointPrefixProducer.resume_supported` and `CheckpointReplaySupport.mask_eq`. The strict descent `CheckpointPrefixDescent.accepts` tests the byte verifier. The alternative induction `CheckpointRestartChain.bounded` uses the extraction relation. For the actual emitted child, `ClearFile.reached_restart` proves it can continue that induction exactly when commitment and row agree, including preservation of the absence of a valid execution. Among these children, the byte verifier rejects exactly when a live entry exceeds its tighter norm. Such a rejection incurs no stopped-child loss in the relaxed induction. Equality of the two replay witnesses alone leaves the original digest collision possible. For the original reached parent, `ClearFile.original_predecessor_outcome` returns one of three conclusions: strict file acceptance, a byte-checked digest collision, or relaxed predecessor acceptance with a specific oversized live entry. Pricing that deployed digest event remains necessary.

`CheckpointRestartTarget.seeded` starts with a deployed false kind-14 file and follows eligible children for up to 64 steps. At each reached stage it bounds the stopped-child probability using the actual fold-target reporter for that stage. A stopped run whose report exceeds its call allowance is charged explicitly. For the capped check the bound retains the signed difference between deployed and uniform-permutation acceptance and the uniform-permutation collision bound. `ClearFile.seeded_application_restart_targets` chooses the allowance from the original deployed application and seed. Each eligible child preserves that application, so the fold check fits the same allowance at every reached stage. The ideal comparison uses the same cap, including for producers that select a different application under the ideal permutation. A work bound for the signed transfer must also charge the distinguisher for deriving or carrying this cap. The allowance covers permutation queries for the setup hash, running digest and fold transcript. Child query bounds grow by the cost of one history run per level. Missing history returns, state-hash and seeded Module-SIS success, the deployed transfer and local work still require quantitative bounds.


For the original submitted kind-14 bytes, `CheckpointOriginalFoldTrace.accepted` recomputes the capped fold and checks the submitted witness against the recomputed output at the strict step-count bound. Every verified positive-step file passes at a sufficient allowance. This partial check omits the outer state-hash comparison. `CheckpointOriginalFoldTrace.order_rate` bounds the ideal mass on which it passes and the physical trace through the final challenge fails to occur in order among newly exposed forward calls. The experiment starts from a consistent preset, samples the seed independently, and allows an adaptive producer. Its budget is producer queries plus the fold allowance. The trace includes verifier calls after the file was submitted. For a submitted proof with nonzero fresh commitment, `CheckpointOriginalChallenge.original_fresh_rate` charges the case where the final address is still unknown after recomputing it. The prefix includes the preset, all producer queries in either direction, and the verifier calls used to locate the address. At a fixed seed, for N bounding the prefix length, the joint ideal probability of freshness, a nonzero fresh commitment and passing the strict fold check is at most `((1 + 2⁻¹⁷¹) / 5⁶⁴) · q¹⁶/(q¹⁶ − N)`. The one-site count uses the uniqueness of the decoded challenge for the fixed submitted opening. Every file passing the capped strict fold check fits the locator at that allowance. An input exposed earlier during address recomputation or by the producer belongs to a separate case. `CheckpointOriginalUnread.producer_unread` tests exposure at submission time. The exposure test includes the fixed preset and pairs revealed by producer queries in either direction. It counts a fresh prediction anywhere in the subsequent forward address search and final read. This costs at most `(allowance + 1)` times the single-reply bound, with the finite-population correction evaluated at the combined query cap. The submitted bytes may depend on forward and inverse producer queries. The theorem conditions on their full history and a fixed consistent preset.

`CheckpointOriginalOwner.rate` bounds the joint probability that a nonzero-fresh original file passes the strict fold check and the producer lacks either the ordered fold trace or the checkpoint immediately before the final forward reply. It samples the seed independently of the consistent preset and charges the combined-log order loss plus the submission-time unread bound. The ordered calls form a subsequence, so the producer may have made other calls between them. Preset entries and addresses first exposed by an inverse call cannot supply the checkpoint. The order of the separate setup and running-digest computations relative to the checkpoint, and their stability across a rewind, remain open.

`CheckpointDigestTiming.terminal_rate` bounds one timing failure for a fixed choice of setup or running digest. The first physical fold input carries the four setup words at offsets 0–3 and the four running digest words at offsets 5–8. For each fresh forward query, every previously exposed input and the current input supply at most one four-word prediction per digest. The theorem bounds a terminal reply matching such a prediction for an adaptively chosen fold. It includes preset entries and prior inverse exposures among the possible fold inputs.

`CheckpointOriginalDigest.rate` starts from the original submitted bytes passing the capped strict fold check, at a fixed seed and consistent preset. Acceptance records the full setup and running digest queries in the combined producer and verifier log. For a fixed choice of digest, the theorem bounds the probability that *any* producer prefix already containing the first fold input admits a permutation completion changing that digest on the original file. A capacity escape covers failures of rooted-chain order, including digest-chain entries outside the preset first exposed by inverse calls. A late forward terminal contributes the four-word prediction bound. Earlier results locate the producer checkpoint; replay success and the opening returned by a different submitted file remain separate obligations.

At the embedded final challenge, the projected-input hypothesis of [Zhang and Zhang, Lemma 5](https://eprint.iacr.org/2026/2936) needs an outer-parent binding argument. `CheckpointParentTarget.raw_target_ambiguity` gives equal projected submissions with different outer targets. `CheckpointParentTarget.rejects_changed_target` rules out opening both aligned parents with the same witnesses in that example. For two actual raw returns at the same logged address, `CheckpointParentTarget.raw_replay` requires a shared history with unique chains and retains the alignment failures and binding evidence. Even its equal-target outcome preserves the outer-versus-inner discrepancy. The first outer operation authenticating this target is the third absorb, `acc/digest`, as checked by `CheckpointParentTarget.target_change`. The unique ancestor partition, admissible redraw of all descendants, and compatibility of a combined child with the original failed parent remain open here. The retry estimates above keep the shared history tape fixed.

`KeyOracle.preseed_solver_success` lets the ideal-word solver preprocess the same independent table that the post-seed simulator reads. Its one-sided success loss is the expected number of preseed reads divided by the seed-space size, plus the matrix sampler error. For work accounting, add preprocessing and its reads to the post-seed costs in `KeyOracle.programmed_solver_exact_calls`. The deployed SHAKE comparison remains a separate hypothesis.

`KeyOracle.preset_solver_mixture` covers the bit-fixing experiment of [Coretti et al., §§2.2 and 6.1](https://eprint.iacr.org/2017/937). A joint draw fixes an advice string and its preset list before the independent uniform target matrix, raw table and seed. The online program receives the advice and sees preset replies through its oracle. For every such pair the uniform hardness bound must cover the patched solver. A preset hit takes zero source calls. A miss reads one stream and, for a matching matrix address, one matrix entry. The raw list takes 757 bytes per record, or at most `S + 6056P` bits together with the advice when the list boundary is available. The framed lookup list occupies `758 × length + 1` bytes. The retained lookup machine charges `10 × length + 10` transitions per query. For the separate finite-tape cache routine, at most `q` executed reads from a loaded cache with at most `P` records and at most `q` fresh streams take at most `q(12(P+q)+34)` transitions. For an advice string of length `S` and `l` preset entries, the standalone bit emitter has exactly `S + 6056l + 14` control, uses zero random bits and takes at most the input length plus two transitions. `KeyOracle.preset_matrix_input` loads those bits before the uniform matrix adapter’s output in one additional transition, with combined control `S + 6056l + 3255`. Its input tail is padding. Feeding the fresh seed and tape, decoding these bits into the cache, and linking the online solver and challenger still require a machine bound.

Transferring this result to unbounded classical preprocessing with bounded output requires the paper’s multiplicative presampling theorem and a worst-case bound on the combined online attacker and challenger calls. A full pass over the rank-17 matrix reads 8,912,896 streams. The attacker’s own raw-query bound leaves those challenger reads unpriced. The deployed SHAKE transfer is also open.

`CheckpointRestartReporter.seeded` packages the state-hash and Module-SIS terms as the success probabilities of two oracle programs. Each follows one sequence of fresh replay tapes. It continues on the accumulator tag and returns the first other report in the chosen encoding. The remaining term charges checked replay failures and reached children that fail the commitment or row test. For any tape, `ClearFile.restart_reporter_total_calls` charges the entire program at most `d(2S + dN + 330)` primitive queries through `d` levels, including reruns of every shorter-file producer. The deployed bound uses `d = 64`.

`ClearFile.restart_retry_tail` bounds the probability that all 64 stages finish without returning a terminal result. A replay that recovers after an exhausted batch incurs zero replay loss. For a file of length `n`, returning no result requires at least `65 − n` exhausted batches. If a single probe at stage `j` misses with probability at most `r(j)` on each reached prefix, the bound is the upper tail for 64 independent Bernoulli variables with probabilities `q(j) = r(j)^attempts(j)`. The proof conditions on each actual prefix, allowing the real stages to be dependent. For a one-step file all 64 batches must miss, giving the product of the `q(j)`. For a 64-step file the bound is one minus the product of `1 − q(j)`. Numerical bounds on the deployed probe rates and on child eligibility remain open.

`ClearFile.fixed_file_stall` gives an obstruction to a uniform retry rate below one. At a fixed seed, consider a producer that always returns the same accepted bytes and whose parsed proof has a nonzero fresh commitment. Every checked retry preserves its pending fold in every permutation world, and the deployed 64-stage replay returns no terminal evidence with probability one for every retry schedule. The theorem applies to honest files as well. Its contribution to false acceptance depends on whether those endpoints have a valid history.

A copied fold separates the deployed and ideal replay experiments. Given a deployed-accepted file with a nonzero fresh commitment, `ClearFile.copied_fold_separation` shows that returning its fixed row yields acceptance without a compatible second branch on deployed Poseidon2. The same event has probability below 2⁻¹³² over ideal permutations. For soundness, `CheckpointRestartReporter.seeded_false_residual` charges replay loss only on seeds and tapes producing a false accepted statement, capped at one per run. Both primitive reporters still run on their original inputs. Falsity selects the loss in the proof and requires no decision by the extractor.

On deployed Poseidon2, `ClearFile.cross_seed_restart` first reruns the producer with independent setup seeds and the same private tape, looking for a checked hash collision. If all references miss, it runs the 64-stage history reporter. For each tag and final digest, let h be the probability that a reference verifies with that label. After n references the unresolved false-file loss for the label is at most its original loss times min(1, 1 − h + 2⁻²⁵⁶)ⁿ. Both true and false verified references contribute to h. Labels that occur at only one seed can retain the full loss. `CheckpointResidualBuckets.mean_calls` counts forward and inverse permutation queries through the oracle interface. Checking a reference also requires local computation.

The clocked witness search in `HistoryBaseOpening.matched_reference_retries` revalidates each emitted message pair. Its stopping check requires distinct prefixes of eight seed words for parameter reports or four public-parameter words for state reports. This ensures the first padded rate blocks differ even for an arbitrary machine output. Genuine reports at distinct seeds with matching verified labels pass this check. `HistoryBaseOpening.reference_validation_calls` accounts for the two message hashes through the first validated report or exhaustion. The reader accepts a witness only when re-encoding it reproduces the entire emitted tape (`HistoryBaseOpening.reference_witness_canonical`). If the tape has L bits, the validator uses at most ⌊L/768⌋ + 2 forward permutation calls. `HistoryBaseOpening.reference_validation_profile` applies that bound over the retry search using the witness machine’s certified output-size budget. The physical parser in `HistoryBaseOpening.reference_frame_parser` checks both frame boundaries, the single-bit branch tag, and 64-bit alignment of each message in affine time on arbitrary input. `HistoryBaseOpening.reference_range_parser` also checks that every little-endian word in both messages lies below the v1 modulus in polynomial time. `HistoryBaseOpening.reference_retry_validation_cost` charges the prefix test and the two message comparisons under the original parameter tag and the state tag through the first success or exhaustion. It starts with checked original arguments and arbitrary emitted witness tapes. Its polynomial bounds one physical machine for validation. `HistoryBaseOpening.reference_queue_cost` runs the emitter and validator on a supplied queue and returns the first accepted witness. Its transition bound includes queue copying and termination. `HistoryBaseOpening.generated_queue_cutoff` bounds the probability that a transition cutoff changes the result on a checked original when the same producer coins generate the original and all reference tapes. The proof accounts for their encoded lengths and the time spent in producer calls. `HistoryBaseOpening.generated_reference_search` builds the queue on the physical machine from a list of seeds and shared coins, then runs the driver. It charges assembly, copying, transfer, and validation. Its disagreement bound adds producer timeouts and driver cutoffs on checked original arguments. `HistoryBaseOpening.generated_reference_failure` adds the probability of exhausting the search at the label observed in the original run. This residual can equal one for a label unique to its seed.

Under a uniformly sampled permutation, `ClearFile.ideal_catalogue_queries` instead bounds how often a producer can return a checked row from a preselected finite set with nonzero fresh commitments. More generally, `CheckpointFixedAcceptance.commitment_class` covers every row with the same nonzero fresh commitment and the same difference between the committed response and the running commitment. These two values determine the decoded final challenge in every accepting world. The witness, running commitment, and proof bytes may vary within that class. In `CheckpointFixedAcceptance.online_prediction`, a predictor can choose a different class at each first query using its input and every earlier reply. The bound counts runs where that prediction matches the eventual checked row. The verifier queries the corresponding permutation input on its checked trace. The proof prices that event over all fresh queries, allowing the input address and the producer's choice within the set to depend on earlier replies. With one preselected row and success probability at least one half, `ClearFile.ideal_fixed_row_half` gives a lower bound of 2¹⁴⁷ on the sum of the producer's query allowance and verifier overhead. For arbitrary adaptive rows, `CheckpointFixedAcceptance.missing_branch` bounds the probability of acceptance without any compatible second branch by the sum of the capacity-collision loss and the final-challenge guessing loss. The second branch accepts at the same protocol checkpoint, agrees on the earlier query history and preserves every word outside the final challenge. For acceptance without such a branch on at least half of ideal permutations, `ClearFile.ideal_missing_branch_half` proves a worst-case checked-program query count of at least 2¹²⁷. The deployed Poseidon2 transfer and the cost of recovering a full history remain open.

On the framed clear statement, the header carries the application, count and endpoints. The canonical tagged proof follows. Each positive-step submission must carry at least 2,147,728,008 proof bits. When the attacker’s maximum possible output is shorter, witness-only extraction has zero loss at every depth with the 14-unit empty-history extractor. For every budget its loss is at most the mean output capacity divided by that bit count. For a registered compressed kind-15 file, the outer file takes 21,419 bytes in a single one-step run or 42,427 bytes in a single 64-step run, plus the final opening payload. A separate Akita root-verifier theorem requires at least 256 payload bytes. `Security.kind15_output_cutoff` and `kind15_output_budget` use the outer length for any registered schedule and query count. Both clear and compressed bounds constrain the ability to submit a file.

For Module-SIS, `PrimitiveSecurity.msis_seed_coverage` bounds adaptive success by the fraction of 32-byte DR-011 seeds covered by the candidate family. On a full uniform matrix with 17 rows, a fixed family of M nonzero vectors has kernel probability at most M/q⁵⁴⁴. For one nonzero vector within the v1 chain norm bound, the probability is exactly q⁻¹⁰⁸⁸ because at least one coordinate is a unit. The union bound for M eligible candidates is M/q¹⁰⁸⁸. `msis_short_seed_comparison` adds the excess coverage of this same event under DR-011. `msis_seed_family_separation` exhibits an offline family of at most 2²⁵⁶ vectors covering every deployed seed and at most 2²⁵⁶/q¹⁰⁸⁸ of full uniform matrices. The construction chooses a solution for each seed by counting. Bounding coverage for a particular resource-limited attacker remains open. A single fixed framed vector covers at least one seed at its constant-output budget (`msis_single_seed_floor`). More generally, `PrimitiveSecurity.msis_seed_prefix_floor` gives a floor of 256ⁿ/2²⁵⁶ at an explicit control budget for a table indexed by the first n bytes. For each prefix, the machine stores a short solution for the full seed obtained by appending zeros. The construction charges the storage of those outputs. At n = 16 the floor is 2⁻¹²⁸, and at n = 32 it is one.

DR-011 queries one SHAKE input per seed, row and column. `PrimitiveSecurity.msis_ideal_oracle_queries` proves that the actual encoding maps these triples to distinct byte strings, so a single uniform oracle gives jointly independent 84-word streams. For a fixed seed and **any event on the full coefficient matrix**, `PrimitiveSecurity.msis_ideal_oracle_key` bounds the absolute difference from uniform coefficients by 2⁻¹¹³². The coupling preserves the rejection positions and takes the first 64 accepted words in order. Its only possible mismatch occurs when at least one entry needs padding.

For the deployed SHAKE128 function, `PrimitiveSecurity.msis_word_budget` bounds A3 at the chosen machine profile if the target covers M/q¹⁰⁸⁸ + 2⁻¹¹³² + δ. Here M counts eligible vectors decoded from outputs within the profile’s cap. The assumption on δ bounds the excess probability that the actual seeded matrix annihilates a vector in that family, relative to the same test on ideal word streams. On the framed wire, once one complete vector fits the output cap for a fitting application, the profile-wide family covers every seed (`PrimitiveSecurity.msis_framed_candidate_coverage`). That coverage bound is then exactly one. A tighter argument can use `PrimitiveSecurity.msis_word_family` with a smaller family covering the successful outputs of an individual solver across all seeds and tapes. A family containing a solution for every seed forces δ above 1 − 2²⁵⁶/q¹⁰⁸⁸ − 2⁻¹¹³² (`PrimitiveSecurity.msis_word_discrepancy_floor`).

The DR-011 key and its public seed can be checked together. For every seed, recomputing entry (0, 0) gives the exact deployed element. An independent uniform matrix agrees on this check with probability q⁻⁶⁴. `PrimitiveSecurity.msis_public_seed_entry` thus distinguishes the joint distribution of the seed and deployed matrix from the distribution with the same seed and an independent uniform matrix. The test checks seed consistency through one entry. The Module-SIS game asks for a short nonzero kernel vector.

In the framed state-hash evidence game, the two supplied hash inputs include their public-parameter words. For every fixed frame the verdict is independent of the seed. The attacker still receives the sampled seed and may use it to select the frame. With input length plus two transitions, the explicit constant-output reporter can succeed on all setups exactly when its control covers an application's evidence width plus fourteen. `PrimitiveSecurity.framed_state_hash_seed` and `state_hash_constant_threshold` state these facts for the evidence verifier.

The probability over setup seeds and the probability at one registered setup have different quantifiers. For one fixed admitted machine with mean success at most δ, `PrimitiveSecurity.evidence_seed_conditioning` bounds the fraction of seeds with conditional success at least τ by δ/τ for τ > 0. The pointwise upper bound is 2²⁵⁶ δ. The exceptional seeds may depend on the machine. `PrimitiveSecurity.msis_preselected_seed` gives a framed Module-SIS example: for every preselected seed there exists a constant zero-coin machine that succeeds on that seed at its stated control budget.

The terminal-table budget can also make a conditional witness statement vacuous. `Security.adaptive_history_break_only` uses a table that emits the empty history at step zero and a valid setup-specific Module-SIS solution for positive decoded claims. `Security.break_only_framed_limit` proves that once a positive statement for one application fits the framed input cap, the same reporter budget can solve Module-SIS for every seed. Its advantage upper bound must then be at least one. The positive statement need only decode.

For the A2 ideal-function comparison, state and accumulator inputs belong to separate 17-word and 1,978-word domains. Each fresh query receives four uniform field words. Checking a pair selected after Q queries takes at most two additional calls to the same function. `state_hash_uniform_table` proves that memoizing the replies gives exactly the same success probability as sampling a full function table before the first query. `PrimitiveSecurity.state_hash_ideal_queries` bounds success by (Q+2)(Q+1)/(2q⁴). For a fitting application, Lean also proves there exist two distinct 17-word messages with equal digests under the deployed state tag. A uniform function collides on those same two fixed messages with probability exactly 1/q⁴. `state_hash_fixed_pair` is an existence proof. The deployed A2 bound still depends on the machine budget and the concrete sponge.

For any supplied finite reverse-extraction chain, `finite_chain_profile` bounds every stage, pending-fold projection, parent tape and extractor output by the same profile. If the chain's maximum encoded input and output lengths are N and M, the control bound is 10 + (M + 5)(2^(N + 1) − 1), with zero extra coins and input length plus one transitions. Uniform recursive closure requires a suitable budget before the chain is chosen.

For the compressed opening transfer, [Claims/Security/Reductions.lean](ProtogaLattice/Claims/Security/Reductions.lean) exposes the losses on accepted kind-15 files:

- `kind15_one_step_loss` bounds the probability of a false history for a selected one-step run, including in a mixed batch. It charges three events on the same file and tape. The three opening evaluations can disagree with the supplied tables, the fixed transcript can hit a listed bad draw, or the split can return two distinct in-range state-hash inputs with equal digests.
- `kind15_one_step_transfer` proves the original transfer inequality for that one-step run if, for every budgeted prover, the three event bounds sum to at most the requested loss.
- `kind15_history_loss` covers every admitted run length through 64. It assumes fixed-setup fold extraction with loss below one and enough machine control and time for the specified singleton claims. After correct openings and good draws, a false history has a path of at most 63 earlier fold responses whose terminal bytes certify a state-hash collision or a Module-SIS solution. The theorem establishes existence. A computational advantage bound requires a budgeted procedure that produces those bytes.

For the native Akita root, [Claims/Security/Deployed.lean](ProtogaLattice/Claims/Security/Deployed.lean) exposes the ordered key, witness and inverse openings. The decoder checks all three commitments and point widths against the selected row, then reads the 32 canonical coefficients of the shared opening payload. The relation witness contains the packed partials. `kind15_packed_file` derives the three requested evaluations from binding of those partials, the root batch equation and avoidance of cancellation at the supplied weights. For a fixed false triple, `kind15_uniform_root_batch` bounds cancellation under uniform weights by 1/q². For the deployed transcript, `kind15_akita_weights` derives the three weights from the selected descriptor, Akita session, three canonical commitment digests, their points and values, the shared payload, and the proof nonce. On the 64-step fixture the resulting weights and proof cursor match native Akita. The six serialized descriptors are checked byte for byte by Rust.

The one-step `Security.kind15_akita_transfer` charges four events on that checked file: the supplied partial extractor misses the relation witness for a wrong opening, a nonzero discrepancy cancels under the actual root weights, the outer transcript hits its bad draws, or the split returns an in-range collision. For longer runs through 64 steps, `Security.kind15_akita_history_loss` replaces the last event by a certified path to state-hash collision or Module-SIS evidence under the fixed-setup fold and machine assumptions. The numerical bounds and computational extraction from the remaining Akita proof are open.

For eight independent uniform 64-bit words, `kind15_pool_distribution` gives the exact conditional law of the three weights on successful decoding. `kind15_pool_rejection` bounds rejection by 2⁻¹⁶⁸. With a separate uniform word for the two-bit work check, `kind15_uniform_queries` bounds the probability of cancellation at any of Q adaptive, memoized queries by Q/(4q²), for q the v1 field order. The discrepancy at a query key must be fixed before its reply. For a one-step run, `kind15_query_transfer` uses a coupling that preserves the admitted prover’s coin distribution and the comparison log’s law. For incorrect openings it charges the probability that the log lacks the deployed key and its exact 72-byte reply, or that the predicted discrepancy differs from the one recovered on the file. Bounding those events for the deployed Keccak transcript remains open, along with physical-partial recovery, outer transcript and state-hash losses.

`Security.kind15_query_match_limit` proves a limit of this comparison for the deployed hash. Every absorb string determines one 72-byte reply. Among Q adaptive queries to the uniform log, the probability that any reply equals that string’s deployed reply is at most Q/2⁵⁷⁶. For any selected set of accepted files, its probability is therefore at most its unmatched share plus Q/2⁵⁷⁶. In particular, using the log to certify incorrect openings already requires bounding almost their entire probability by another argument.

After the root weights, `Deployed.kind15_akita_fold_challenges` decodes the response and work nonces and checks ten low sponge bits. It derives the signed challenges in key, witness and inverse order. `kind15_akita_sparse_challenge` proves that the 2¹²⁹ codes give distinct signed supports, each with 31 unit coefficients in 128 positions. `kind15_akita_fold_cursor` gives the exact proof suffix, sponge cursor and three message widths on all six rows. The 64-step test compares the native subring and ambient-ring supports of all 1,280 blocks and both 200-byte sponge states.

`Deployed.kind15_akita_successor` reads the successor commitment and ring-switch work nonce, checks twelve low bits and derives the first ring-switch challenge. The public right-hand side contains the inverse, key, witness and shared opening images in that order. On the 64-step fixture all 10,112 field words and the derived challenge match native Akita. `kind15_akita_successor_openings` states exactly what the rest of the proof must supply to recover the three evaluations.

`Deployed.kind15_akita_ring_switch` replays the two point draws following alpha. `kind15_akita_relation_scalar` evaluates 32 coefficients from each terminal image at alpha and combines the four results at tau1. With distinct images fixed before independent uniform draws, the collision probability is at most 37/q² on every pinned row (`kind15_uniform_relation`). The 64-step fixture reproduces both native point vectors, the resulting scalar and the 75,112 remaining proof bytes. The deployed fixed-hash probability, later sum-checks and recovery of physical partials remain open.

`Deployed.kind15_akita_stage_one` replays the root digit-range check. The 64-step fixture matches all 28 native round messages, work nonces, challenges and the terminal value. Changing the range image by one causes rejection. The remaining verifier receives the suffix starting at byte 2,355 of the opening proof and the sponge state before the compression and Stage 2 mixing draws.

The balanced digits are −4 through 3 (`kind15_akita_balanced_digit`). For an accepted transcript, `kind15_akita_digit_trace` identifies three possibilities for a proposed digit table. The initial equality point can hide its nonzero digit constraints, an actual round can hit a root of its discrepancy polynomial, or the transmitted range image can disagree with the table opening. For a fixed invalid table and the true terminal opening, `kind15_uniform_digit_check` bounds acceptance by 145/q² when the initial point and subsequent challenges are drawn uniformly. Binding the transmitted image to the committed witness and bounding loss under the deployed hash remain open.

`Deployed.kind15_akita_stage_two_input` batches the range image, the public relation scalar and the three opening requests. `kind15_akita_stage_two` checks the terminal cubic against the late witness evaluation and the two weights returned by the remaining verifier. On the 64-step fixture, Lean reproduces the native input scalar, all 28 cubic rounds, the witness evaluation and both sponge states. The terminal equation accepts the weights independently computed by the production Rust verifier and rejects adding one to either weight or the witness evaluation. The suffix starts at byte 3,745. `kind15_akita_digit_binding_trace` identifies the possible failures for the same digit table across both stages.

On the six registered key30 layouts, `Deployed.kind15_akita_registered_weights` derives three parts of the terminal equation. It evaluates the negative-binary selector over its two support intervals, evaluates the three packing groups at the replayed points, and computes the compression-linear term from the root's fixed public setup. The setup uses SHAKE256 with 4,096 accepted field words per page. Lean reproduces the native checksum of all 65,536 coefficients used here and fails if a page exhausts its supplied words. The fixture checks all six binary selectors on native test points and all three derived contributions on the accepted 64-step recording. The layout constants are pinned from the native setup files. General Lean-to-Rust layout correspondence remains open.

For the ordinary root, `Deployed.kind15_akita_ordinary_matrix` computes the fourth weight from the structured and quotient rows and the Stage 3 input. The reader selects the commitment from the trusted key, absorbs its public slot descriptor, and checks 23 or 24 quadratic rounds. On the 64-step recording it consumes 791 more opening bytes and matches the native claims and all 23 challenges. The endpoint takes a singleton query-weight evaluator and a child verifier for the setup and witness openings. For the registered schedules, `Deployed.kind15_registered_setup_binding` derives the query from the registered geometry, the ring-switch challenges and the Stage 2 point. Lean proves it evaluates one fixed Boolean table at every accepted Stage 3 point. Only a round collision or an incorrect setup-prefix evaluation remains in that classification.

`Deployed.kind15_akita_child_openings` traces the setup and witness openings into the first recursive child. The child takes the setup opening first and the witness opening second. Its relation takes the witness commitment first. The 64-step fixture matches both commitments, both weights, the new batch target and its 257 consumed proof bytes. `Deployed.kind15_akita_child_response` follows the same child through its two response nonces, work test and signed challenge groups. On the 64-step recording it reaches byte 4,795 of the inner opening. The same reader reproduces all seven recorded response sites when supplied their individual starting states and unread bytes. The root replay also reaches the second site on the singleton coefficient-packing route described below. `Deployed.kind15_akita_second_switch_file` checks the level-two payload, scalar and point draws on both dispatched branches before invoking the supplied continuation. `Deployed.kind15_akita_second_range_file` continues through the level-two range sumchecks and both subsequent work-checked challenge draws. On row (27, 28) the committed fixture reaches byte 11,277 with 64,354 bytes left. `Deployed.kind15_akita_second_cubic_file` checks the level-two cubic with opening, matrix and compression weights derived from the registered setup and the exact batch selected by this file’s replay. For the 64-step proof the cubic reaches inner byte 12,322. All five packed schedules use the coefficient-packing formula. Row (30,30) uses the evaluation-trace formula. `Deployed.kind15_akita_child_switch` follows the first of these sites through the next commitment, the ring-switch scalar and both evaluation points. It consumes another 260 bytes and reaches byte 5,055. The other five nonterminal transitions match their individually supplied checkpoints. `Deployed.kind15_akita_child_cubic_input` continues through the first child’s digit-range check and its two Stage 2 challenges. Four registered rows use a product check and a quartic check, and two use a direct quartic check. On the 64-step proof Lean matches all 48 round challenges, the terminal range value, the public cubic input and the unread bytes from offset 7,458. The product route charges at most 1/q² for confusing two distinct fixed pairs under a uniform interstage challenge. `Deployed.kind15_akita_child_cubic` replays the next cubic sumcheck, derives the binary selector and checks the terminal equation against a supplied linear weight. This reaches byte 8,650. Its failure theorem distinguishes interstage cancellation, a sumcheck discrepancy and incorrect terminal witness or linear values.

`Deployed.kind15_akita_terminal_suffix` verifies the other end of the opening. Starting at the supplied level-seven predecessor and transcript cursor, it checks the extension opening, the signed response, the squared norm, both commitment digests, the final source evaluation and EOF. The final challenge inverse is computed in the v1 ring. `AkitaTerminalPower.challengeInverse_correct` proves the calculation for every unit. The terminal regression starts from a native checkpoint of the same 64-step proof. For two accepted terminal responses with the same carried T prefix, T digest and signed fold challenges, `Deployed.kind15_akita_terminal_binding` proves that different decoded integer responses give either two different T encodings with the same tagged SHA3-256 digest or a nonzero kernel vector of the registered 8 × 256 terminal ring matrix. The vector is the coordinatewise response difference. Its squared Euclidean norm is at most 9,668,374,844. Any computational bound obtained this way needs hardness at those Akita parameters and the ability to obtain two runs with the stipulated common data. The clear lane’s DR-011 Module-SIS assumption concerns a different matrix.

For a pair of accepted responses differing at one challenge coordinate, `Deployed.kind15_akita_terminal_fork` proves the source-block equations in [Akita Proposition 10.29](https://eprint.iacr.org/2026/1983). The responses must share the carried T and revealed E prefixes, both digests and the terminal position weights. Each decoded challenge coefficient has magnitude at most two, so distinct challenges have a unit difference in the v1 ring. The inverse-scaled response difference opens the selected block in all eight matrix rows and yields its claimed evaluation, unless the two runs give distinct encodings with the same E or T digest. For two such forks of the same carried block, `Deployed.kind15_akita_terminal_comparison` proves that they give the same extracted opening, distinct E or T encodings with the same tagged digest, or a nonzero kernel vector for the registered terminal matrix. The vector has maximum centered coefficient at most 13,893,632 and squared Euclidean norm at most 64 × 53² × 2,417,093,711. These bounds use the signed support’s maximum coefficient sum of 53 and the Rice decoder’s maximum coefficient magnitude of 32,768. The support alone gives a squared radius of 434,535,438,988,736.

`Deployed.kind15_akita_terminal_registered_radius` uses the level-seven frequency filter to give a squared radius of 61,877,599,001,600. All six registered key30 rows select 70,368,744,177,664. Lean checks the Gram matrix and multiplication errors of Lean’s reconstruction of Akita’s 48-bit integer frequency table. The profile check compares all 128 pairs with the pinned Rust table through a digest of their little-endian encoding. These estimates convert the configured threshold of 18 into a Euclidean operator bound of 20 for every accepted terminal challenge. The resulting kernel vector falls within the selected radius. Translating the reduction into a security probability requires SHA3 collision resistance and hardness of finding a kernel vector for the registered Akita terminal matrix at the attacker’s budget. Given five checked coordinate forks, `Deployed.kind15_akita_terminal_source_blocks` binds all five extracted blocks to the same carried commitment rows and partial evaluations. Those evaluations satisfy the checked terminal trace equation, unless two distinct encodings in the family share a tagged digest. The five pairs may have different left children. Across tensor-reduction leaves with the same carried commitment, `Deployed.kind15_akita_tensor_source_binding` gives a single set of five blocks satisfying each leaf’s own evaluations and trace, or exhibits a digest collision or a kernel vector inside the registered squared radius. Each leaf may draw fresh later challenges. Obtaining the required family, backward interpolation for the tensor prefix and the digit checks for the incoming opening remain open. General acceptance coverage still needs the intervening folds to produce that predecessor, cursor, and remaining grinding schedule from the submitted bytes.

Five registered rows open a singleton coefficient-packing claim at the next level. For those rows, `Deployed.kind15_akita_second_response` carries forward the previous successor commitment, absorbs the first child’s cubic opening and checks the second response and its work. On the 64-step recording this reaches byte 8,908. On row (30, 30), `Deployed.kind15_akita_extension_handoff` checks the 23-round extension opening reduction and passes the reduced claim, factor and inherited commitment to the second response. `Deployed.kind15_akita_extension_reduction` bounds the masking set by 1/q² when the reported and reference partials are fixed before a uniform extension challenge. The native fixture for this row is a synthetic segment. The 64-step recording follows the ordinary route. For the first child, `Deployed.kind15_akita_child_compression` derives the quotient-lift contribution to its linear weight from the fixed setup matrix and earlier ring-switch challenges. The six row layouts match native evaluations, including the compression value on the 64-step proof. `Deployed.kind15_akita_child_packing` derives the coefficient-packing term from the same child’s two signed groups, public opening points and weights. The 64-step fixture checks both derived terms against native Akita. `Deployed.kind15_akita_child_linear_table` also derives the ordinary relation-matrix term. All three terms evaluate one table fixed before the cubic challenges. The verifier derives 2,097,152 coefficients from 512 setup pages. On the accepted recording it reproduces the native linear weight. `Deployed.kind15_akita_child_checked_failure` charges a false range image to the batch challenge, a cubic-round discrepancy or the witness opening. Authentication of the subsequent commitment openings remains open.

For any proposed setup and query tables, `Deployed.kind15_akita_setup_product` traces an accepted false inner product to an actual quadratic round collision or a wrong terminal evaluation. When both evaluations are correct and each round challenge is drawn independently and uniformly, `Deployed.kind15_uniform_setup_product` bounds success at 48/q² across the four registered slots. The deployed transcript uses fixed Keccak challenges.

`Deployed.kind15_public_setup_binding` instantiates the setup table with its fixed-seed SHAKE pages. Every sufficiently long sampling window that fills the pages yields the same opening value. The registered v30 slot extends past its natural length using additional field words. The fixture checks the first three such words against native output. On the 64-step recording, an independent native calculation from the seed and all 23 challenges reproduced the transmitted prefix evaluation. General child commitment binding remains open.

In the uniform two-stage experiment, a fixed invalid witness passes with probability at most (1 + 8n)/q², hence at most 233/q² for the registered rows (`kind15_uniform_digit_binding`). The prover may choose the range image, scalar claims and weight tables after the first n rounds and before the Stage 2 batching coefficient. The terminal check uses the true evaluations of those tables and the fixed witness. The deployed proof still needs to authenticate the remaining matrix term, bind the late witness opening and justify the probability bound for its actual hash.

PGL uses VCVio for adaptive queries to the DR-011 matrix. `KeyOracle.deployed` proves that a game querying the public seeded key gets exactly the coefficients computed by the deployed SHAKE128 derivation. `KeyOracle.ideal` compares two experiments that cache their answers: expanding ideal uniform words at the DR-011 addresses, and drawing uniform matrix entries. Their success probabilities differ by less than 2⁻¹¹³² for every fixed public seed and every game whose queries request matrix entries. `KeyOracle.query_log` proves one word-stream query per entry request, including repeated requests. The deployed-to-ideal SHAKE assumption and the cost of executing those queries remain separate. VCVio is pinned in the Lake manifest. [VCVio random-oracle semantics](https://github.com/Verified-zkEVM/VCVio/blob/ddb5a3464276d888da1f4809e93132f0f89007f0/VCVio/OracleComp/QueryTracking/RandomOracle/EagerTable.lean#L138-L153)

Paper 2, *Approximate search SVP reduces to SIS and SIVP and, quantumly, to LWE and GapSVP*, uses integer coefficient vectors. `PrimitiveSecurity.msis_coefficient_report` lifts every winning v1 primitive report to that coefficient form, preserving its decoded vector and the actual seed-derived matrix. There are 2²⁵ coefficients of magnitude at most 2²⁴, so their squared Euclidean norm is at most 2⁷³. The formal proof of Theorem 10.2 takes C = 256. `PrimitiveSecurity.msis_reduction_modulus` checks its modulus inequality at lattice dimension 64 · 17 = 1088. The separate Paper 2 checker specializes the reduction to the uniform-matrix experiment in `KeyOracle.msis_paper2`. Given an oracle with uniform success at least δ, the reduction returns independent vectors solving approximate SIVP on the same module lattice with probability at least 1 − 2⁻¹⁰⁸⁸. A shortest member of that output solves approximate SVP. In v1 the adversary receives the seed itself. Matrix pseudorandomness against an observer who sees only the matrix would not establish this transfer. [Definition 10.1](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/PaperDefs/P02.lean#L152-L157) · [Theorem 10.2](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/PaperDefs/P02.lean#L437-L447) · [Value of C](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/proof/QLStatement/P02/Text/One.lean#L86-L87) · [Use in the proof](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/proof/QL/Papers/P02.lean#L181-L191)

`KeyOracle.solver_uniform_encoded_answers` uses the bits emitted by one budgeted machine on uniform matrices and fresh fair tapes. Its lower bound on Paper 2 oracle success charges both the modeled report cutoff and the witness-encoding cutoff. The pinned checker applies Theorem 10.2 to this same decoded answer law for any success threshold it meets. The physical reduction charges conversion of the fixed-width matrix queries and replies. For the deployed driver, `KeyOracle.seeded_derived_clocks` prices clocks that preserve every winning report and states the remaining SHAKE and worst-case hardness assumptions.

#### Paper correspondence

| Paper obligation | What Lean establishes for v1 | Outstanding work |
| --- | --- | --- |
| Fold perfect completeness and non-interactivity (Definitions 7 and 9, Lemma 14) | Honest openings give an accepted Fiat–Shamir fold and the next accumulator opening. Byte verification agrees with transcript replay. [Deployed](ProtogaLattice/Claims/Security/Deployed.lean) | The fixed-hash evidence guarantee and its finite-table budget appear in `adaptive_fold_evidence`. Witness recovery at a deployable budget remains open. |
| Adaptive fold knowledge, public coins and expected time (Definitions 7 and 10, Lemmas 1 and 15) | A single pre-setup extractor has loss below 2⁻¹¹⁹ on uniform public paths with independent private bits. The full precomputed tape uses more than 2¹⁴⁰ private bits. A second extractor achieves the same loss bound with fewer than 2²⁷ private bits across all retries. A sequential scan that reuses the original and second transcripts returns the same evidence bytes and averages at most 29,772 transcript reads in total. Its finite search checks at most 121 · 2¹²² retry indices. For every fixed setup, statement and prover strategy, it inspects at most 29,770 retry candidates on average, including the first usable break or the full search on exhaustion. For each encoded input, one admitted prover machine answers the exact query trace within its replay budget times the maximum call count. Over the original path and extractor coins, its transitions average at most 29,772 single-replay budgets. A separate finite table implements the same extractor on all inputs in the original experiment. Its profile fixes the table size before the prover is chosen, charges its entire control and supplies fewer than 2²⁷ private bits. Each input takes at most its length plus the private tape length plus two transitions. A practical implementation of the replay algorithm still requires costs for query construction, decoding and evidence checks. On a fixed prefix the cyclic base-five final-challenge scan averages at most two prover calls, including the original call, with at most one accepted miss out of the 5⁶⁴ starts. The typed rewind game has fewer than 365 mean prover calls. Both experiments decode extractor outputs as canonical ring-vector bytes. The public-coin and fixed-Poseidon2 experiments quantify over setup-dependent provers with shared prover tapes and independent extractor randomness. [Retry](ProtogaLattice/Claims/Fold/Retry.lean) · [OpenSecurity](ProtogaLattice/Claims/Security/Open/Security.lean) | The public-coin theorem holds at this finite table profile. A practical replay implementation and fixed-hash extraction at smaller budgets remain open. Lemma 1 assumes a random oracle. DR-018 A1 is the additional assumption for the concrete hash. |
| Circuit equivalence, partial encoders, monotonicity and default instances (Definition 12, Lemmas 3 and 16) | The sparse CCS accepts exactly the claimed execution. Every satisfying assignment for the expected structure and public words yields source advice. The encoder preserves the program syntax and has four rows per gate plus ten. The field-word instance encoder and decoder each take one TM2 transition. Both complete decoders run in polynomial time on every typed shape and assignment and return the canonical rejection tag or source or trace bytes. The full shape encoder writes all four ordered sparse matrices from the source, including repeated operands, zero coefficients and all four output rows. The full trace writer evaluates every gate and emits the canonical assignment even when the trace claims an incorrect output. All encoders and inverses meet their polynomial-time bounds for one encoding. The default accumulator passes its check. [Compiler](ProtogaLattice/Claims/Compiler/Compatibility.lean) | The circuit equivalence, partial encodings, row monotonicity and compatible compiler are proved for this source language. Lane packaging requires layout fit. [OpenCompiler](ProtogaLattice/Claims/Security/Open/Compiler.lean) |
| Augmented circuit and accepted-prefix completeness (Construction 2, Lemma 17) | F′ reads and writes valid transitions under the layout assumptions. Every accepted clear proof below the cap extends on valid advice for a fitting block. [FPrime](ProtogaLattice/Claims/FPrime.lean) · [Compiler](ProtogaLattice/Claims/Compiler/Compatibility.lean) | One finite machine writes the complete tagged next proof for every accepted original request in affine time. This v1 bound counts the full input in bytes. HyperNova Definition 11(iv) requires per-step prover time linear in the size of the applied function and the total number of functions. |
| Recursive witness knowledge (Definition 29, Lemma 18) | At a fixed setup, fold extraction and stage closure give a depth-dependent bound. Requiring the actual witnesses adds the share of tapes producing valid break evidence. Successful reverse steps preserve the counter range for hash binding. The state and accumulator sponge domains use 17 and 1,978 words respectively. For the framed state-hash game, the expected output capacity divided by 254,849 bounds success. If the budget admits fourteen control units plus one per evidence bit and input length plus two transitions, a single hardwired string succeeds for every seed with zero random bits. Given the projection budgets, a state-hash collision yields a collision under a deployed Poseidon2 tag, and a Module-SIS solution projects to the same seed-derived rank-17 key. For framed evidence Lean proves the projection cost, including on malformed outputs and every attacker tape. Framed solutions require at least 2³¹ + 1 output bits, giving an unconditional bound when the attacker’s mean output capacity is small. [PrimitiveSecurity](ProtogaLattice/Claims/Security/Primitives.lean) A uniform evidence reduction and the two hardness bounds imply witness recovery with loss at most nε + δhash + δmsis. [IVC](ProtogaLattice/Claims/IVC.lean) · [Security](ProtogaLattice/Claims/Security/Reductions.lean) | At depth zero the adaptive history experiment has zero loss for every attack profile, with a 14-unit erasing machine on the empty-history wire. A framed stage projects its fold with a proved finite-machine cost. For arbitrary attacker and extractor randomness, both evidence reporters replay the same extractor with the original joint distribution. Given at most K attacker bits at setup, repacking adds 2K + 274 control units and at most 2n + K + 2 transitions on n public bits. With no private attacker bits, prepending the fixed header costs 259 units and one transition. A subunit framed A2 bound requires the total reporter control to stay below the bound for the constant-output machine that hardwires the common evidence. Replaying a terminal machine on the combined attacker and extractor tape preserves the two evidence probabilities. For the fixed-hash fold, a charged finite table attains exactly the probability that the attacker submits an accepted claim for which no valid opening pair or Module-SIS evidence exists. Every extractor has at least this loss. Existence of a fixed-key Module-SIS solution makes that probability zero. Through depth 64, the finite-table reduction returns a reachable history, state collision or Module-SIS evidence. The residual error is zero. Witness-only security charges both reporters. The table reporter has at least 2²⁵⁶ control units. On the framed A2 wire its advantage bound must be at least one whenever a fixed application’s evidence and fourteen units of overhead fit that limit. `RecursiveUpdate.adaptive_runtime`, `RecursiveUpdate.adaptive_expected_bounded`, `RecursiveUpdate.adaptive_child_bounded`, and `RecursiveUpdate.closure` construct table-free polynomial recursive updates and bounded child-tape composition without the finite table in legacy `Security.canonical_recursive_closure`. `Security.recursive_closure_fixed_wire` refutes closure under arbitrary typed-coin relabeling at incompatible fixed budgets on any chosen stage wire. Under a framed product encoding, a separate machine replays the parent stage with one extra transition per extractor coin plus one. [OpenSecurity](ProtogaLattice/Claims/Security/Open/Security.lean) |
| Compressed final verification | Honest claim values satisfy the compressed checks under the table and sum-check hypotheses. False-history probability is bounded given an Akita real-to-ideal transfer and final break term. [Deployed](ProtogaLattice/Claims/Security/Deployed.lean) | For kind-15, the canonical run-prefix parser preserves the caller’s step counts and endpoints and reconstructs the final four public hash words. This covers four-word endpoints and keys derived from a common seed and exponent. The complete kind-15 decoder enforces canonical words, declared lengths and end of input. It checks the pinned seed, selects a key30 row and enforces its two round counts. Up to 32 one-step runs fit, or at most 31 claims including at most eight longer runs. The row gate checks both 471-byte Akita commitments against their role-specific headers and canonical field entries. The reference verifier replays the fixed Poseidon2 transcript from the registered key parts, run statements and canonical file. Its opening callback receives the row, the derived session, three requests and the opening bytes. Under the registered batch layout, three correct opening evaluations and avoidance of the listed bad sets imply that one table supplies the fresh and running witnesses of every accepted run. Akita table extraction, fixed-hash bad-event probabilities and general agreement of the supplied layout and scalar computation with Rust remain open. For a fixed false caller statement, bounding real acceptance by ideal recovery of its count and endpoints plus ε suffices for transfer. On coupled tapes, the real-to-ideal transfer loses at most the share of accepted statements whose step count or endpoints the ideal opening fails to recover. Construct this coupling for the deployed byte verifier and bound the remaining computational losses. The prefix updater uses the clear decider witness. [OpenSecurity](ProtogaLattice/Claims/Security/Open/Security.lean) |
| Communication, verifier and prover costs (Definitions 7, 8 and 29, Lemma 2) | A finite prover computes the honest proof, next accumulator, opening and unbounded successor index in polynomial time from every typed request. It keeps the original digest and normalizes the circuit to 25 column bits, preserving the complete honest claim producer. The eight transcript index bytes determine the proof, accumulator and opening. The table used for those outputs has at least 256^878201930055182790 control labels. The v1 fold message is 5,952 bytes. For every fitting application, polynomial preprocessing computes its 32-byte parameter digest even when the column exponent is unbounded. The first 31,048 bytes of the typed verifier request determine the exact output for indices 0 through 64 and any proof message. A finite table gives an online verifier taking at most 31,048 transitions plus one per proof byte beyond 5,952. The table contributes at least 2^248384 control units. This is an existence bound for the fixed v1 parameters. A deployable verifier budget remains open. Truncating the proof message at 5,953 bytes preserves the verifier output. A finite machine retains that prefix in at most 11,909 transitions plus one per excess byte. The compact request cannot support polynomial full-key generation for unbounded column exponents. With Rust’s limit of 30, dimension conversion takes at most 37 transitions. For unbounded exponents, a machine computes the eight-byte digest residue in one transition per binary digit plus one for the delimiter, with an explicit table of 2q + 271 finite-control units. Under that cap, a single finite machine computes the entire serialized key in time polynomial in the compact request length. It enumerates 143,712,053,855,518,720 candidate cell positions across the four matrices. This establishes polynomial existence with a very large fixed cost. A practical key-generation budget remains to be measured. From one entry’s 672 SHAKE bytes the key sampler writes its 512 serialized bytes in at most 662 transitions. The complete 24-round Keccak-f[1600] permutation takes 25 TM2 transitions. A machine with 11,660,901 units of finite control computes any 512-byte entry from its 32-byte seed and 12-byte address in at most 788 transitions. From the ordinary request, a machine writes the full 4,563,402,752-byte matrix in at most the request length plus 11,613,503,498 transitions. Another computes its layout words in quadratic time. The seed determines the first 80 digest-input bytes in one transition. All 30 Poseidon2 rounds on the 1,024 state bits take 91 transitions, with the compiled circuit sizes charged as finite control. From the pre-squeeze block the machine produces the actual 32-byte public-parameter digest in at most 94 transitions. From the tagged initial state and padded rate blocks, the complete digest costs at most 1,188 transitions per block plus six. A finite machine computes the 32-byte parameter digest from the two counts and canonical unpadded bytes of the setup, CCS and layout in at most 22 transitions per input byte plus 3,200. [Cost](ProtogaLattice/Claims/Cost/Bounds.lean) · [Deployed](ProtogaLattice/Claims/Security/Deployed.lean) | The prefix update runs in affine time on the full accepted request. Its finite lookup table has at least 256^287424109959450640 control units. Practical update, prover and verifier budgets remain open. Extending an accepted prefix writes exactly 268,466,001 bytes in the tagged clear format. For every honest prover state, the encoded fold output fits in its input length. [OpenCost](ProtogaLattice/Claims/Security/Open/Cost.lean) |

The multi-function dispatch and per-function cost in Definition 11 and Theorem 3, zero knowledge and blinding, CycleFold, and nlookup require constructions outside the single-function lattice lane. The fixed-profile targets use PGL's field, commitment and size limits. Their resource profiles count finite machine control, random bits and expected transitions. Concrete advantage estimates require specified budgets and serializers. [DR-018](../paper/decisions/DR-018-recursive-verifier.md)

### Module index

<details>
<summary>Browse all Lean modules by directory</summary>

<!-- module-index -->
`ProtogaLattice/`

* [Claims.lean](ProtogaLattice/Claims.lean): Public protocol claims
* [Foundations.lean](ProtogaLattice/Foundations.lean): Algebraic foundations
* [Implementation.lean](ProtogaLattice/Implementation.lean): Executable constructions
* [Proofs.lean](ProtogaLattice/Proofs.lean): Correctness and security proofs
* [Spec.lean](ProtogaLattice/Spec.lean): Protocol specifications and parameters

`ProtogaLattice/Claims/`

* [CCS.lean](ProtogaLattice/Claims/CCS.lean): Cyclo-style CCS linearization
* [Compiler.lean](ProtogaLattice/Claims/Compiler.lean): Compiler compatibility
* [Compression.lean](ProtogaLattice/Claims/Compression.lean): Compressed history and terminal verification
* [Cost.lean](ProtogaLattice/Claims/Cost.lean): Resource bounds
* [FPrime.lean](ProtogaLattice/Claims/FPrime.lean): The augmented step F′ on the lane cube (DR-018 and DR-030)
* [Fold.lean](ProtogaLattice/Claims/Fold.lean): PGL-Fold and the DR-001 repair
* [History.lean](ProtogaLattice/Claims/History.lean): History extraction and replay
* [IVC.lean](ProtogaLattice/Claims/IVC.lean): IVC for one step function
* [Nebula.lean](ProtogaLattice/Claims/Nebula.lean): Nebula memory checking
* [Security.lean](ProtogaLattice/Claims/Security.lean): Deployed security, reductions and open obligations
* [TwoAccumulator.lean](ProtogaLattice/Claims/TwoAccumulator.lean): Two-accumulator refresh: step, run, scheme, instance, one fold, long runs, the certificate log, variant R, step circuits and the earlier reader

`ProtogaLattice/Claims/CCS/`

* [Encoding.lean](ProtogaLattice/Claims/CCS/Encoding.lean): Encoding satisfying assignments
* [Linearization.lean](ProtogaLattice/Claims/CCS/Linearization.lean): Linearization on the field and the Boolean cube
* [MergedStep.lean](ProtogaLattice/Claims/CCS/MergedStep.lean): Acceptance and extraction for the merged step

`ProtogaLattice/Claims/Compiler/`

* [Compatibility.lean](ProtogaLattice/Claims/Compiler/Compatibility.lean): HyperNova Definitions 12 and 29 for the uniform clear-witness lane

`ProtogaLattice/Claims/Compression/`

* [History.lean](ProtogaLattice/Claims/Compression/History.lean): Compressed reference-verifier histories under admitted opening transfer
* [TerminalCubic.lean](ProtogaLattice/Claims/Compression/TerminalCubic.lean): Raw terminal cubic guarantees for the deployed kind-15 verifier

`ProtogaLattice/Claims/Cost/`

* [Bounds.lean](ProtogaLattice/Claims/Cost/Bounds.lean): HyperNova Definitions 7–8 and preprocessing the serialized v1 key

`ProtogaLattice/Claims/FPrime/`

* [Transition.lean](ProtogaLattice/Claims/FPrime/Transition.lean): Soundness and completeness of the augmented transition
* [V1.lean](ProtogaLattice/Claims/FPrime/V1.lean): The augmented step at the v1 parameters

`ProtogaLattice/Claims/Fold/`

* [Paper.lean](ProtogaLattice/Claims/Fold/Paper.lean): The Figure 2 fold and its opening extractor
* [Repaired.lean](ProtogaLattice/Claims/Fold/Repaired.lean): The DR-001 fold and its witness extractor
* [Retry.lean](ProtogaLattice/Claims/Fold/Retry.lean): Extractor retry cost and success

`ProtogaLattice/Claims/History/`

* [BaseOpening.lean](ProtogaLattice/Claims/History/BaseOpening.lean): Direct history recovery from a clear base fold
* [CheckpointLookup.lean](ProtogaLattice/Claims/History/CheckpointLookup.lean): Lookup and replay at a recorded checkpoint
* [ClearFile.lean](ProtogaLattice/Claims/History/ClearFile.lean): Kind-14 clear proof files
* [Extraction.lean](ProtogaLattice/Claims/History/Extraction.lean): History extraction on the original claim and nested finite coin tapes
* [FinalFork.lean](ProtogaLattice/Claims/History/FinalFork.lean): Extracting checked final challenge pairs from a prover run
* [FoldRows.lean](ProtogaLattice/Claims/History/FoldRows.lean): Predecessor rows, terminal readings, and the starting sum of the accepted fold
* [PhysicalFold.lean](ProtogaLattice/Claims/History/PhysicalFold.lean): Extracting both predecessors from one accepted v1 fold under a uniform permutation
* [PhysicalReplay.lean](ProtogaLattice/Claims/History/PhysicalReplay.lean): History recovery under a shared uniform permutation and the cost of recursive replay
* [Replay.lean](ProtogaLattice/Claims/History/Replay.lean): Transcript replay and checked submissions
* [TerminalRecovery.lean](ProtogaLattice/Claims/History/TerminalRecovery.lean): Terminal reports and nested extractor tapes

`ProtogaLattice/Claims/History/Extraction/`

* [CheckpointPayload.lean](ProtogaLattice/Claims/History/Extraction/CheckpointPayload.lean): Checkpoint payloads, rows and addresses
* [ChosenFile.lean](ProtogaLattice/Claims/History/Extraction/ChosenFile.lean): Replay of a chosen file
* [FinalEntry.lean](ProtogaLattice/Claims/History/Extraction/FinalEntry.lean): Final entries and commitment equations
* [FoldOpenings.lean](ProtogaLattice/Claims/History/Extraction/FoldOpenings.lean): Forks, openings and commitment breaks
* [FoldRecovery.lean](ProtogaLattice/Claims/History/Extraction/FoldRecovery.lean): Deployed fold acceptance and recovery from forked files
* [GammaFork.lean](ProtogaLattice/Claims/History/Extraction/GammaFork.lean): Gamma branches and their replay
* [GammaSubmission.lean](ProtogaLattice/Claims/History/Extraction/GammaSubmission.lean): Fixed and sampled gamma submissions
* [Kind14.lean](ProtogaLattice/Claims/History/Extraction/Kind14.lean): Kind-14 extraction and work
* [ProgrammedReplay.lean](ProtogaLattice/Claims/History/Extraction/ProgrammedReplay.lean): Programmed queries and gamma replay
* [RawReplay.lean](ProtogaLattice/Claims/History/Extraction/RawReplay.lean): Raw replay tapes and retry costs
* [RoundTree.lean](ProtogaLattice/Claims/History/Extraction/RoundTree.lean): Round prefixes, retries and readback
* [StageRetry.lean](ProtogaLattice/Claims/History/Extraction/StageRetry.lean): Stage support and adaptive retries
* [Submission.lean](ProtogaLattice/Claims/History/Extraction/Submission.lean): Extraction from submitted bytes

`ProtogaLattice/Claims/History/FinalFork/`

* [Extraction.lean](ProtogaLattice/Claims/History/FinalFork/Extraction.lean): One-fold extraction and its cost
* [FinalRows.lean](ProtogaLattice/Claims/History/FinalFork/FinalRows.lean): Final challenge rows and round trees
* [InitialSum.lean](ProtogaLattice/Claims/History/FinalFork/InitialSum.lean): Initial sums, stacking and row loss
* [Permutation.lean](ProtogaLattice/Claims/History/FinalFork/Permutation.lean): Final replies on the deployed permutation
* [Predecessor.lean](ProtogaLattice/Claims/History/FinalFork/Predecessor.lean): Predecessor recovery and evidence
* [Retry.lean](ProtogaLattice/Claims/History/FinalFork/Retry.lean): Fixed-block retries and adaptive openings
* [RoundStrategy.lean](ProtogaLattice/Claims/History/FinalFork/RoundStrategy.lean): Round strategies and adaptive roots

`ProtogaLattice/Claims/IVC/`

* [AdaptiveChoice.lean](ProtogaLattice/Claims/IVC/AdaptiveChoice.lean): Adaptive choice after setup
* [Completeness.lean](ProtogaLattice/Claims/IVC/Completeness.lean): Completeness and nonvacuity at v1
* [KnowledgeSoundness.lean](ProtogaLattice/Claims/IVC/KnowledgeSoundness.lean): Reverse extraction for the single-function IVC
* [RecursiveUpdate.lean](ProtogaLattice/Claims/IVC/RecursiveUpdate.lean): Running time of the recursive update in HyperNova Appendix H.3
* [V1KnowledgeSoundness.lean](ProtogaLattice/Claims/IVC/V1KnowledgeSoundness.lean): Reverse extraction at the v1 parameters

`ProtogaLattice/Claims/Nebula/`

* [BadSlots.lean](ProtogaLattice/Claims/Nebula/BadSlots.lean): Frequency of unbalanced whole runs
* [EventBinding.lean](ProtogaLattice/Claims/Nebula/EventBinding.lean): Binding memory accesses to catalog events
* [Memory.lean](ProtogaLattice/Claims/Nebula/Memory.lean): Soundness and completeness of memory checking

`ProtogaLattice/Claims/Security/`

* [Deployed.lean](ProtogaLattice/Claims/Security/Deployed.lean): Executable lane verifier, interactive fold and compressed final proof
* [KeyOracle.lean](ProtogaLattice/Claims/Security/KeyOracle.lean): Public-seed DR-011 games in VCVio
* [Open.lean](ProtogaLattice/Claims/Security/Open.lean): Open security, compiler and cost propositions
* [Primitives.lean](ProtogaLattice/Claims/Security/Primitives.lean): DR-018 A2 and A3 at the primitive boundary
* [Reductions.lean](ProtogaLattice/Claims/Security/Reductions.lean): Witness-only extraction bounds

`ProtogaLattice/Claims/Security/Deployed/`

* [CompressedHistory.lean](ProtogaLattice/Claims/Security/Deployed/CompressedHistory.lean): Compressed verification and history extraction
* [Verifier.lean](ProtogaLattice/Claims/Security/Deployed/Verifier.lean): Deployed verifier and fold bindings

`ProtogaLattice/Claims/Security/Deployed/Akita/`

* [Child.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Child.lean): Child openings and their reduction
* [Extension.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Extension.lean): Extension handoff and reduction
* [Folding.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Folding.lean): Opening and folding the fixed file
* [Setup.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Setup.lean): Registered setup and matrix binding

`ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/`

* [Nonce.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/Nonce.lean): Receipt counts and nonce selection
* [Opening.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/Opening.lean): Terminal suffixes, opening and extraction
* [Recovery.lean](ProtogaLattice/Claims/Security/Deployed/Akita/Terminal/Recovery.lean): File search, recovery and binding evidence

`ProtogaLattice/Claims/Security/Open/`

* [Compiler.lean](ProtogaLattice/Claims/Security/Open/Compiler.lean): Cost propositions for the single-function compiler
* [Cost.lean](ProtogaLattice/Claims/Security/Open/Cost.lean): Cost propositions for the single-function v1 lane and for the extractors of variants L and R
* [Security.lean](ProtogaLattice/Claims/Security/Open/Security.lean): Open computational security obligations for the v1 fold

`ProtogaLattice/Claims/Security/Reductions/`

* [AdaptiveFold.lean](ProtogaLattice/Claims/Security/Reductions/AdaptiveFold.lean): From stage extraction to adaptive folding
* [ChainMachines.lean](ProtogaLattice/Claims/Security/Reductions/ChainMachines.lean): Recursive closure and physical chain machines
* [ClearHistory.lean](ProtogaLattice/Claims/Security/Reductions/ClearHistory.lean): Clear history and fixed-setup evidence
* [CompressedTransfer.lean](ProtogaLattice/Claims/Security/Reductions/CompressedTransfer.lean): Transfer to compressed verification
* [Evidence.lean](ProtogaLattice/Claims/Security/Reductions/Evidence.lean): Adaptive extraction and its evidence
* [InteractiveFold.lean](ProtogaLattice/Claims/Security/Reductions/InteractiveFold.lean): Rewinding and interactive fold extraction
* [KeyedHistory.lean](ProtogaLattice/Claims/Security/Reductions/KeyedHistory.lean): Keyed extraction and history budgets
* [Kind15.lean](ProtogaLattice/Claims/Security/Reductions/Kind15.lean): Kind-15 file budgets and history loss
* [QueryTransfer.lean](ProtogaLattice/Claims/Security/Reductions/QueryTransfer.lean): Sampling and query transfer
* [RecursiveUpdate.lean](ProtogaLattice/Claims/Security/Reductions/RecursiveUpdate.lean): Recursive record updates and closure

`ProtogaLattice/Claims/TwoAccumulator/`

* [AccumulationStep.lean](ProtogaLattice/Claims/TwoAccumulator/AccumulationStep.lean): Hash accumulation step: knowledge soundness as a game and compiled over one permutation
* [Certificate.lean](ProtogaLattice/Claims/TwoAccumulator/Certificate.lean): Two-slot IVC with a hash certificate log, variant L: long runs, the final check's calls and completeness
* [Chain.lean](ProtogaLattice/Claims/TwoAccumulator/Chain.lean): The two-slot run on the lane cube: extraction over light and refresh folds, and the honest tree
* [Classes.lean](ProtogaLattice/Claims/TwoAccumulator/Classes.lean): Machine classes at which the class hypotheses of the two-slot knowledge claims hold
* [CompressionRuns.lean](ProtogaLattice/Claims/TwoAccumulator/CompressionRuns.lean): Two-slot IVC, variant R: the compression games as runs, with the oracle sampled
* [Coverage.lean](ProtogaLattice/Claims/TwoAccumulator/Coverage.lean): Trace coverage: its two limits and the reverse walk's loss under it
* [DirectClose.lean](ProtogaLattice/Claims/TwoAccumulator/DirectClose.lean): Two-slot IVC, variant R: the direct close, a final proof with no tail certificate and no lattice witness
* [DirectCloseAccHonest.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseAccHonest.lean): Two-slot IVC, variant R: the honest prover of the direct close past the first refresh
* [DirectCloseAccSetup.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseAccSetup.lean): Two-slot IVC, variant R: the constructed setup of the direct close past the first refresh
* [DirectCloseCoin.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCoin.lean): Two-slot IVC, variant R: the compact game of the direct close with drawn positions
* [DirectCloseCoinEvery.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCoinEvery.lean): Two-slot IVC, variant R: the game of the direct close with drawn positions, for every prover
* [DirectCloseCompact.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCompact.lean): Two-slot IVC, variant R: the compact compression game of the direct close
* [DirectCloseCompression.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseCompression.lean): Two-slot IVC, variant R: the compression game of the direct close
* [DirectCloseSetup.lean](ProtogaLattice/Claims/TwoAccumulator/DirectCloseSetup.lean): Two-slot IVC, variant R: the constructed setup of the direct close with drawn positions
* [FoldKnowledge.lean](ProtogaLattice/Claims/TwoAccumulator/FoldKnowledge.lean): One fold of the two-slot IVC: extraction from trees and the open step to `Assumption1`
* [Instance.lean](ProtogaLattice/Claims/TwoAccumulator/Instance.lean): The two-slot IVC over the lane steps: state hash, knowledge soundness and completeness
* [LongRun.lean](ProtogaLattice/Claims/TwoAccumulator/LongRun.lean): Long runs of the two-slot IVC from the additive knowledge assumption on one fold
* [OpenLimits.lean](ProtogaLattice/Claims/TwoAccumulator/OpenLimits.lean): The open propositions of variant R and of the fixed sponges: where each holds trivially and what refutes it
* [Parameters.lean](ProtogaLattice/Claims/TwoAccumulator/Parameters.lean): Norm bounds of the two-slot schedule at `T = 128` and cap `64`
* [Reader.lean](ProtogaLattice/Claims/TwoAccumulator/Reader.lean): Two-slot reader: inversion, acceptance, round trip and the light lane step
* [Refresh.lean](ProtogaLattice/Claims/TwoAccumulator/Refresh.lean): The refresh step on the lane cube: counting, completeness and extraction from a tree
* [RefreshVerifier.lean](ProtogaLattice/Claims/TwoAccumulator/RefreshVerifier.lean): The executable refresh verifier: its specification, the honest step and proofs of the other kind
* [ReverseWalk.lean](ProtogaLattice/Claims/TwoAccumulator/ReverseWalk.lean): Reverse walk: read cost, loss, stage comparison and predecessor openings
* [Schedule.lean](ProtogaLattice/Claims/TwoAccumulator/Schedule.lean): Two-slot schedule: depth bounds and the refresh of the refresh slot
* [Scheme.lean](ProtogaLattice/Claims/TwoAccumulator/Scheme.lean): The two-slot IVC scheme: what its fold verifier accepts and the schedule it enforces
* [SlotCompression.lean](ProtogaLattice/Claims/TwoAccumulator/SlotCompression.lean): Two-slot IVC, variant R: the compression argument in place of the two lattice slot witnesses
* [StepCircuit.lean](ProtogaLattice/Claims/TwoAccumulator/StepCircuit.lean): The two step circuits of the two-slot IVC at v1: soundness, completeness and sizes
* [VariantR.lean](ProtogaLattice/Claims/TwoAccumulator/VariantR.lean): Two-slot IVC with a certificate at each refresh, variant R: the ideal scheme's knowledge soundness, and what is proved of the deployed scheme
* [Work.lean](ProtogaLattice/Claims/TwoAccumulator/Work.lean): Two-slot reader and recorder: linear work bounds

`ProtogaLattice/Foundations/Commitments/`

* [Ajtai.lean](ProtogaLattice/Foundations/Commitments/Ajtai.lean): Ajtai commitments, binding and relaxed binding
* [ConstantColumnSIS.lean](ProtogaLattice/Foundations/Commitments/ConstantColumnSIS.lean): Embedding scalar SIS solutions as constant module columns
* [Defs.lean](ProtogaLattice/Foundations/Commitments/Defs.lean): The relations of Definitions 4, 5 and 6
* [Homog.lean](ProtogaLattice/Foundations/Commitments/Homog.lean): The homogenized accumulator relation of DR-001

`ProtogaLattice/Foundations/Field/Fq2/`

* [Basic.lean](ProtogaLattice/Foundations/Field/Fq2/Basic.lean): The executable field `F_{q^2} = ℤ_q[u]/(u^2 − r)`
* [Field.lean](ProtogaLattice/Foundations/Field/Fq2/Field.lean): The executable field computes `F_{q^2}`
* [Wide.lean](ProtogaLattice/Foundations/Field/Fq2/Wide.lean): Wide reduction and carries for extension-field products

`ProtogaLattice/Foundations/Field/Fq4/`

* [Basic.lean](ProtogaLattice/Foundations/Field/Fq4/Basic.lean): The executable field `F_{q^4} = F_{q^2}[v]/(v^2 − u)`
* [Field.lean](ProtogaLattice/Foundations/Field/Fq4/Field.lean): The executable field computes `F_{q^4}`
* [Tower.lean](ProtogaLattice/Foundations/Field/Fq4/Tower.lean): `F_{q^4}` as a quadratic extension of `F_{q^2}`

`ProtogaLattice/Foundations/Norms/`

* [BasisDigits.lean](ProtogaLattice/Foundations/Norms/BasisDigits.lean): Signed and balanced digits in a ring with a coefficient basis
* [BasisNorm.lean](ProtogaLattice/Foundations/Norms/BasisNorm.lean): The centred norms of a `ℤ_q`-algebra with a coefficient basis: a `NormModel`
* [Norm.lean](ProtogaLattice/Foundations/Norms/Norm.lean): The norm model of Sections 2.1, 2.4 and 2.7

`ProtogaLattice/Foundations/Polynomials/`

* [Division.lean](ProtogaLattice/Foundations/Polynomials/Division.lean): Division by the generators `Z_rs` with a degree bound
* [Homog.lean](ProtogaLattice/Foundations/Polynomials/Homog.lean): Homogenization and affine substitution
* [Ideal.lean](ProtogaLattice/Foundations/Polynomials/Ideal.lean): The vanishing ideal of Definition 9
* [Interpolation.lean](ProtogaLattice/Foundations/Polynomials/Interpolation.lean): Theorem 1: polynomial maps are linear modulo the vanishing ideal
* [Lemma4.lean](ProtogaLattice/Foundations/Polynomials/Lemma4.lean): Lemma 4: the recursive accumulator and its closed form
* [NormalForm.lean](ProtogaLattice/Foundations/Polynomials/NormalForm.lean): Normal forms modulo the vanishing ideal (Proposition 1 without Gröbner theory)
* [Slice.lean](ProtogaLattice/Foundations/Polynomials/Slice.lean): The slice `Y_0 = 1`: decomposition of polynomials that vanish at `(1, …, 1)`
* [SliceBasis.lean](ProtogaLattice/Foundations/Polynomials/SliceBasis.lean): A basis of the polynomials that vanish at `(1, …, 1)`

`ProtogaLattice/Foundations/Polynomials/Computation/`

* [MPoly.lean](ProtogaLattice/Foundations/Polynomials/Computation/MPoly.lean): Multivariate polynomials in few variables
* [Tabulate.lean](ProtogaLattice/Foundations/Polynomials/Computation/Tabulate.lean): Sharing a vector's values in compiled code
* [UPoly.lean](ProtogaLattice/Foundations/Polynomials/Computation/UPoly.lean): Dense univariate polynomials as coefficient lists

`ProtogaLattice/Foundations/Ring/Nega/`

* [Challenges.lean](ProtogaLattice/Foundations/Ring/Nega/Challenges.lean): The challenge set `[−a, a]^N` in `ℤ_q[X]/(X^N + 1)`
* [Norm.lean](ProtogaLattice/Foundations/Ring/Nega/Norm.lean): The centred norms of `ℤ_q[X]/(X^N + 1)`, and its expansion factor
* [Ring.lean](ProtogaLattice/Foundations/Ring/Nega/Ring.lean): The ring `K[X]/(X^N + 1)` in coefficients
* [Twist.lean](ProtogaLattice/Foundations/Ring/Nega/Twist.lean): The constant-term identity in `E[X]/(X^N + 1)`
* [Units.lean](ProtogaLattice/Foundations/Ring/Nega/Units.lean): Short elements of `ℤ_q[X]/(X^N + 1)` are units when `X^N + 1` has two factors

`ProtogaLattice/Foundations/Ring/Rq/`

* [Ajtai.lean](ProtogaLattice/Foundations/Ring/Rq/Ajtai.lean): Ajtai commitments over the executable ring
* [Basic.lean](ProtogaLattice/Foundations/Ring/Rq/Basic.lean): The executable ring `R_q = ℤ_q[X]/(X^N + 1)`
* [Batch8.lean](ProtogaLattice/Foundations/Ring/Rq/Batch8.lean): Eight-column prepared evaluation batches
* [Crt.lean](ProtogaLattice/Foundations/Ring/Rq/Crt.lean): The ring product through the two factors of `X^64 + 1`, with Karatsuba on each half
* [Digits.lean](ProtogaLattice/Foundations/Ring/Rq/Digits.lean): Signed and balanced digits of the executable ring
* [Evaluations.lean](ProtogaLattice/Foundations/Ring/Rq/Evaluations.lean): Prepared evaluations for the masked Ajtai dot product
* [Native.lean](ProtogaLattice/Foundations/Ring/Rq/Native.lean): Arithmetic modulo `2^64 − 59` on 64-bit words
* [Norm.lean](ProtogaLattice/Foundations/Ring/Rq/Norm.lean): Norms and challenges of the executable ring
* [Orbit63.lean](ProtogaLattice/Foundations/Ring/Rq/Orbit63.lean): Scaled dyadic evaluation orbits for prepared commitments
* [Ring.lean](ProtogaLattice/Foundations/Ring/Rq/Ring.lean): The executable ring computes `R_q`
* [Setup.lean](ProtogaLattice/Foundations/Ring/Rq/Setup.lean): The setup: the commitment key from a seed, and the public-parameter digest
* [SharedKey.lean](ProtogaLattice/Foundations/Ring/Rq/SharedKey.lean): Seed-derived commitment key reads from shared storage

`ProtogaLattice/Foundations/Sumcheck/`

* [Count.lean](ProtogaLattice/Foundations/Sumcheck/Count.lean): The sumcheck on a fixed claim, counted
* [Protocol.lean](ProtogaLattice/Foundations/Sumcheck/Protocol.lean): The sumcheck protocol over a commutative ring
* [Rounds.lean](ProtogaLattice/Foundations/Sumcheck/Rounds.lean): The sumcheck with a degree bound per round
* [Tree.lean](ProtogaLattice/Foundations/Sumcheck/Tree.lean): Trees of challenges for many rounds, and the sumcheck on a tree

`ProtogaLattice/Foundations/Sumcheck/Computation/`

* [SumCheck.lean](ProtogaLattice/Foundations/Sumcheck/Computation/SumCheck.lean): The sumcheck protocol, executable
* [SumCheckTab.lean](ProtogaLattice/Foundations/Sumcheck/Computation/SumCheckTab.lean): The sum-check prover on stored tables

`ProtogaLattice/Implementation/CCS/Computation/`

* [Field.lean](ProtogaLattice/Implementation/CCS/Computation/Field.lean): A CCS over `ℤ_q` and DR-010's digit encoding, executable
* [Poseidon2.lean](ProtogaLattice/Implementation/CCS/Computation/Poseidon2.lean): Poseidon2 as a CCS over `ℤ_q`
* [Prover.lean](ProtogaLattice/Implementation/CCS/Computation/Prover.lean): A CCS over `ℤ_q`, executable: its tables, the claims' values and the public term

`ProtogaLattice/Implementation/Circuits/Assembly/`

* [Assembly.lean](ProtogaLattice/Implementation/Circuits/Assembly/Assembly.lean): Rust's assembly on cells
* [Block.lean](ProtogaLattice/Implementation/Circuits/Assembly/Block.lean): An application as a block of rows
* [Canonical.lean](ProtogaLattice/Implementation/Circuits/Assembly/Canonical.lean): The canonical 64-bit decomposition of an element of `F_q`, `q = 2^64 − 59`

`ProtogaLattice/Implementation/Circuits/Gadgets/`

* [CompactAssembly.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactAssembly.lean): Soundness and completeness of the assembled compact verifier
* [CompactComplete.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactComplete.lean): Witness completeness for the compact fold circuit
* [CompactDigest.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactDigest.lean): Poseidon2 binding and circuit projection for the compact accumulator
* [CompactFPrime.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactFPrime.lean): The compact recursive fold verifier
* [CompactLayout.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactLayout.lean): Input slots and CCS geometry for the compact fold verifier
* [CompactPackage.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactPackage.lean): Sparse package assembly for the compact lane
* [CompactSampler.lean](ProtogaLattice/Implementation/Circuits/Gadgets/CompactSampler.lean): Seventh-power digit checks for the compact recursive verifier
* [Ext.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Ext.lean): Arithmetic in `E = F_q[u]/(u² − r)` as a formal circuit
* [Field.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Field.lean): Field gadgets: a bit, an equality, a zero test, a nonzero test and a selection
* [Gadgets.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Gadgets.lean): One circuit per index, and scaling by a bit
* [KExpr.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KExpr.lean): Formulas over `K` as formal circuits
* [KaratsubaBasis.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KaratsubaBasis.lean): Change of basis for Karatsuba witness coordinates
* [KaratsubaFill.lean](ProtogaLattice/Implementation/Circuits/Gadgets/KaratsubaFill.lean): Witness construction in Karatsuba coordinates
* [LaneBaseDot.lean](ProtogaLattice/Implementation/Circuits/Gadgets/LaneBaseDot.lean): Inner products of extension-field and base-field coordinates
* [LanePublic.lean](ProtogaLattice/Implementation/Circuits/Gadgets/LanePublic.lean): The public matrix evaluations on the lane cube
* [Poseidon2.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Poseidon2.lean): Poseidon2's permutation as a formal circuit over rows `a · b + s⁷ = c`
* [Range.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Range.lean): A range check over v1's prime
* [RingMul.lean](ProtogaLattice/Implementation/Circuits/Gadgets/RingMul.lean): Products in `R_q = F_q[X]/(X^N + 1)` as a formal circuit
* [Sampler.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Sampler.lean): The sampler of `C`: SuperNeo's wide reduction
* [Sponge.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Sponge.lean): DR-008's duplex sponge as a formal circuit
* [SpongeGen.lean](ProtogaLattice/Implementation/Circuits/Gadgets/SpongeGen.lean): The duplex sponge's gadgets against the specification's sponge on Poseidon2
* [SumCheck.lean](ProtogaLattice/Implementation/Circuits/Gadgets/SumCheck.lean): The sum-check verifier over `E` as formal circuits
* [Ternary.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Ternary.lean): A squeezed element as a position of a hash tree
* [Tower4.lean](ProtogaLattice/Implementation/Circuits/Gadgets/Tower4.lean): Arithmetic in `K = F_{q^2}[v]/(v² − u)` as formal circuits
* [TreePath.lean](ProtogaLattice/Implementation/Circuits/Gadgets/TreePath.lean): An authentication path of a sponge tree as a formal circuit

`ProtogaLattice/Implementation/Circuits/Lane/`

* [Final.lean](ProtogaLattice/Implementation/Circuits/Lane/Final.lean): DR-030's checks over `E` on the lane cube, as a formal circuit
* [OutputColumns.lean](ProtogaLattice/Implementation/Circuits/Lane/OutputColumns.lean): The output columns holding the recursive successor accumulator
* [Package.lean](ProtogaLattice/Implementation/Circuits/Lane/Package.lean): `F'`'s package on the lane cube: its CCS and `pp` from the rows' own terms
* [Transcript.lean](ProtogaLattice/Implementation/Circuits/Lane/Transcript.lean): DR-030's step's transcript on the lane cube, as a formal circuit
* [Verifier.lean](ProtogaLattice/Implementation/Circuits/Lane/Verifier.lean): The step on the lane cube: its verifier as a formal circuit
* [Weights.lean](ProtogaLattice/Implementation/Circuits/Lane/Weights.lean): DR-030: the accumulator's multipliers on the lane cube, as formal circuits

`ProtogaLattice/Implementation/Circuits/Rows/`

* [Basic.lean](ProtogaLattice/Implementation/Circuits/Rows/Basic.lean): Circuits with proved meanings, over rows `a · b + s⁷ = c`
* [Cells.lean](ProtogaLattice/Implementation/Circuits/Rows/Cells.lean): A compiled CCS's cells from the forms' own terms
* [Columns.lean](ProtogaLattice/Implementation/Circuits/Rows/Columns.lean): Values on columns, and the link rows' public cells
* [FinalParts.lean](ProtogaLattice/Implementation/Circuits/Rows/FinalParts.lean): The final check's circuit: the parts that do not depend on the claims
* [FoldParts.lean](ProtogaLattice/Implementation/Circuits/Rows/FoldParts.lean): DR-001's fold at `d = 1` as a formal circuit
* [Rows.lean](ProtogaLattice/Implementation/Circuits/Rows/Rows.lean): The rows the gadgets write
* [TranscriptParts.lean](ProtogaLattice/Implementation/Circuits/Rows/TranscriptParts.lean): The step's transcript as a formal circuit: the parts that do not depend on the step

`ProtogaLattice/Implementation/Circuits/Stack/`

* [Final.lean](ProtogaLattice/Implementation/Circuits/Stack/Final.lean): Agreement of forms below a column, and the product in `E`
* [Transcript.lean](ProtogaLattice/Implementation/Circuits/Stack/Transcript.lean): The step's transcript pieces as formal circuits
* [Weights.lean](ProtogaLattice/Implementation/Circuits/Stack/Weights.lean): The multipliers' twist and the output's weights, as formal circuits

`ProtogaLattice/Implementation/Compression/Akita/Cubic/`

* [CompressionLinear.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/CompressionLinear.lean): Linear compression term of the quotient-lift root
* [EvaluationCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/EvaluationCubic.lean): Evaluation-trace cubic verification for the key30 middle folds
* [FifthCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/FifthCubic.lean): Linking the fifth raw fold to the terminal cubic
* [MiddleCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/MiddleCubic.lean): Middle cubics for the two coefficient-packed third-fold schedules
* [MiddlePhysicalRange.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/MiddlePhysicalRange.lean): Physical response checks in the middle folds of key30 v29
* [V29MiddleCubic.lean](ProtogaLattice/Implementation/Compression/Akita/Cubic/V29MiddleCubic.lean): Evaluation-trace cubics in the two key30 v29 schedules

`ProtogaLattice/Implementation/Compression/Akita/Digits/`

* [Binding.lean](ProtogaLattice/Implementation/Compression/Akita/Digits/Binding.lean): Soundness of the two root digit checks with a bound witness opening
* [Range.lean](ProtogaLattice/Implementation/Compression/Akita/Digits/Range.lean): The balanced base-eight digit check in Akita Stage 1

`ProtogaLattice/Implementation/Compression/Akita/Fold/`

* [ChallengeVerifier.lean](ProtogaLattice/Implementation/Compression/Akita/Fold/ChallengeVerifier.lean): Standard Akita verification through the root's three sparse fold challenges
* [Response.lean](ProtogaLattice/Implementation/Compression/Akita/Fold/Response.lean): Akita's root fold response, proof of work and three sparse challenge messages

`ProtogaLattice/Implementation/Compression/Akita/Frequency/`

* [Table.lean](ProtogaLattice/Implementation/Compression/Akita/Frequency/Table.lean): Finite certificates for Akita's 48-bit frequency table at dimension 64

`ProtogaLattice/Implementation/Compression/Akita/Fresh/`

* [Instances.lean](ProtogaLattice/Implementation/Compression/Akita/Fresh/Instances.lean): Module-SIS parameters of the registered key30 direct-fresh schedules

`ProtogaLattice/Implementation/Compression/Akita/Ordinary/`

* [Child.lean](ProtogaLattice/Implementation/Compression/Akita/Ordinary/Child.lean): First recursive child of the ordinary key30 root
* [Root.lean](ProtogaLattice/Implementation/Compression/Akita/Ordinary/Root.lean): Ordinary root verification through the recursive setup sumcheck
* [Setup.lean](ProtogaLattice/Implementation/Compression/Akita/Ordinary/Setup.lean): Registered setup query and recursive child opening

`ProtogaLattice/Implementation/Compression/Akita/Packing/`

* [BinaryWeight.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/BinaryWeight.lean): The root Stage 2 negative-binary selector
* [CoefficientPacking.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/CoefficientPacking.lean): Akita's root coefficient-packing scalar opening
* [PackedOpening.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/PackedOpening.lean): From Akita's packed root relation to the three kind-15 table evaluations
* [PackingShapes.lean](ProtogaLattice/Implementation/Compression/Akita/Packing/PackingShapes.lean): Coefficient-packing axes on the six standard key30 rows

`ProtogaLattice/Implementation/Compression/Akita/Physical/`

* [RoundRoots.lean](ProtogaLattice/Implementation/Compression/Akita/Physical/RoundRoots.lean): Permutation output targets for false norms on the terminal trace

`ProtogaLattice/Implementation/Compression/Akita/Pool/`

* [Candidate.lean](ProtogaLattice/Implementation/Compression/Akita/Pool/Candidate.lean): Recovering the code of a signed sparse challenge
* [Count.lean](ProtogaLattice/Implementation/Compression/Akita/Pool/Count.lean): Counting the fibres of Akita's three-coefficient challenge codec

`ProtogaLattice/Implementation/Compression/Akita/Pool/Shared/`

* [Reader.lean](ProtogaLattice/Implementation/Compression/Akita/Pool/Shared/Reader.lean): The native group reader selects the first matching codes

`ProtogaLattice/Implementation/Compression/Akita/Recursive/`

* [Compression.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Compression.lean): Quotient-lift compression at the first recursive cubic endpoint
* [Cubic.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Cubic.lean): The first recursive child's cubic sumcheck and endpoint
* [Extension.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Extension.lean): The (30,30) evaluation-trace opening at the second recursive fold
* [Fold.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Fold.lean): Fold response and sparse draws at the registered recursive levels
* [Groups.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Groups.lean): Sparse group messages at the recursive Akita folds
* [Linear.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Linear.lean): The fixed linear table for the first child's cubic sumcheck
* [Norm.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Norm.lean): Fixed-point rejection in Akita's recursive sparse challenge pools
* [Opening.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Opening.lean): First recursive fold response after the ordinary root
* [Packing.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Packing.lean): First recursive child's coefficient-packing weight
* [Scan.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Scan.lean): Direct public matrix scan at the first recursive cubic endpoint
* [Switch.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Switch.lean): Successor payload and ring-switch draws at the recursive key30 folds

`ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/`

* [Cubic.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/Cubic.lean): Public input and transcript of the second recursive cubic sumcheck
* [Range.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/Range.lean): Checking the second recursive fold's range subproof
* [Switch.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/SecondStage/Switch.lean): Replaying the second recursive fold through its ring switch

`ProtogaLattice/Implementation/Compression/Akita/Recursive/Stages/`

* [StageOne.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Stages/StageOne.lean): Level-one digit-range replay at the six key30 registrations
* [StageTwo.lean](ProtogaLattice/Implementation/Compression/Akita/Recursive/Stages/StageTwo.lean): First recursive child's public cubic sumcheck input

`ProtogaLattice/Implementation/Compression/Akita/Registered/`

* [Cubic.lean](ProtogaLattice/Implementation/Compression/Akita/Registered/Cubic.lean): Complete kind-15 opening replay for the six registered key30 schedules
* [Weights.lean](ProtogaLattice/Implementation/Compression/Akita/Registered/Weights.lean): Registered compression and packing weights at Akita's root endpoint

`ProtogaLattice/Implementation/Compression/Akita/Relation/`

* [Images.lean](ProtogaLattice/Implementation/Compression/Akita/Relation/Images.lean): Public terminal images in the standard Akita root relation
* [Matrix.lean](ProtogaLattice/Implementation/Compression/Akita/Relation/Matrix.lean): Quotient-lift relation-matrix weight for the ordinary Akita root

`ProtogaLattice/Implementation/Compression/Akita/RingSwitch/`

* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/RingSwitch/Verifier.lean): Standard opening verifier through the root ring-switch points

`ProtogaLattice/Implementation/Compression/Akita/Root/`

* [Descriptor.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Descriptor.lean): Pinned Akita root instance descriptor for each of the six key30 opening schedules
* [Key30Instances.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Key30Instances.lean): Registered Module-SIS instances across the six Akita key30 schedules
* [KeyView.lean](ProtogaLattice/Implementation/Compression/Akita/Root/KeyView.lean): Reading the three opening points and values from an Akita root query
* [Queries.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Queries.lean): Adaptive queries for the root check word and the eight candidate words
* [ReplayedRoot.lean](ProtogaLattice/Implementation/Compression/Akita/Root/ReplayedRoot.lean): Replay through Akita's root evaluation batch for a standard kind-15 file
* [ScalarTree.lean](ProtogaLattice/Implementation/Compression/Akita/Root/ScalarTree.lean): Quadratic sumcheck messages from a causal strategy
* [Sponge.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Sponge.lean): Akita's first root evaluation-batch draw
* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/Root/Verifier.lean): Kind-15 verification through the first Akita proof message

`ProtogaLattice/Implementation/Compression/Akita/Setup/`

* [Key30Bytes.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/Key30Bytes.lean): Pinned bytes of the registered v1 verification key
* [Page.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/Page.lean): Akita's paged public matrix
* [PrefixTable.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/PrefixTable.lean): The public setup table opened at Akita Stage 3
* [Query.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/Query.lean): Ordinary Akita Stage 3 setup-query weight
* [QueryPlan.lean](ProtogaLattice/Implementation/Compression/Akita/Setup/QueryPlan.lean): Registered ordinary Akita Stage 3 setup layout

`ProtogaLattice/Implementation/Compression/Akita/StageOne/`

* [Rounds.lean](ProtogaLattice/Implementation/Compression/Akita/StageOne/Rounds.lean): Root Stage 1 round messages
* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/StageOne/Verifier.lean): Standard opening verifier through Stage 1

`ProtogaLattice/Implementation/Compression/Akita/StageThree/`

* [Rounds.lean](ProtogaLattice/Implementation/Compression/Akita/StageThree/Rounds.lean): Root setup-product sumcheck rounds
* [Slot.lean](ProtogaLattice/Implementation/Compression/Akita/StageThree/Slot.lean): Registered Stage 3 setup-prefix slots in the key30 verification key

`ProtogaLattice/Implementation/Compression/Akita/StageTwo/`

* [Input.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Input.lean): Public root Stage 2 sumcheck input
* [InputDraws.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/InputDraws.lean): Root compression and Stage 2 mixing challenges
* [InputVerifier.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/InputVerifier.lean): Standard verifier through the public Stage 2 input
* [Packing.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Packing.lean): Stage 2 coefficient-packing linear weight
* [PackingLayout.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/PackingLayout.lean): Registered key30 Stage 2 packing layouts
* [Replay.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Replay.lean): Parsing the root Stage 2 sumcheck and its late witness evaluation
* [ReplayVerifier.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/ReplayVerifier.lean): Standard opening verifier through the late Stage 2 witness evaluation
* [Rounds.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Rounds.lean): Cubic messages in Akita Stage 2
* [Validator.lean](ProtogaLattice/Implementation/Compression/Akita/StageTwo/Validator.lean): Checking the replayed cubic endpoint

`ProtogaLattice/Implementation/Compression/Akita/Successor/`

* [Verifier.lean](ProtogaLattice/Implementation/Compression/Akita/Successor/Verifier.lean): Standard Akita verification through the first ring-switch challenge

`ProtogaLattice/Implementation/Compression/Akita/Tensor/`

* [Sources.lean](ProtogaLattice/Implementation/Compression/Akita/Tensor/Sources.lean): Agreement of terminal source blocks across tensor-reduction leaves

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/`

* [Family.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/Family.lean): Terminal continuations indexed by one reference permutation and the five challenge symbols
* [Replay.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/Replay.lean): Akita level-seven EOR replay and registered grinding suffix
* [Trials.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Fork/Trials.lean): Capped single-coordinate retries in the ideal terminal permutation game

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/`

* [CubicOutput.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/CubicOutput.lean): Raw level-six Stage 2 output check
* [Predecessor.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/Predecessor.lean): Level-six cubic replay and the terminal predecessor
* [Witness.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Handoff/Witness.lean): The carried T witness at the level-six ring-switch alpha input

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Nonce/`

* [Inputs.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Nonce/Inputs.lean): Cardinality of the permutation inputs allowed by the terminal work nonce

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Observation/`

* [Group.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Observation/Group.lean): Failure mass for five terminal coordinate forks from one accepted permutation

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Openings/`

* [Check.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Openings/Check.lean): Akita's registered level-seven terminal response and direct checks

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Physical/`

* [Range.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Physical/Range.lean): Direct physical-L2 range check at the last recursive fold

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/`

* [AdaptivePool.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/AdaptivePool.lean): Terminal nonce grinding after adaptive queries to the ideal permutation
* [ChallengeLaw.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/ChallengeLaw.lean): Conditional law of the registered five terminal ring challenges
* [Fields.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Fields.lean): Reading work, pool and remaining bytes from one permutation trajectory
* [Orbit.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Orbit.lean): Ideal permutation completions for the 38 terminal squeeze blocks
* [Patch.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Patch.lean): Replacing terminal rate bytes while preserving every earlier permutation pair
* [Simulation.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Pool/Simulation.lean): Simulating both directions of a retargeted terminal permutation

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Range/`

* [Integer.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Range/Integer.lean): Classification of the reported integer norm on the terminal radix-64 path

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Relation/`

* [Matrix.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Relation/Matrix.lean): Reduced relation-matrix evaluation of the raw terminal cubic
* [Sources.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Relation/Sources.lean): The five terminal source blocks and the checked trace equation

`ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/`

* [FixedKeccak.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/FixedKeccak.lean): A public fixed Keccak permutation and a uniformly sampled permutation
* [SuffixOracle.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/SuffixOracle.lean): Running the terminal direct-opening equations on the group drawn from the queried permutation
* [WorldMap.lean](ProtogaLattice/Implementation/Compression/Akita/Terminal/Transcript/WorldMap.lean): A bijection on full permutation completions for any two admissible terminal tuples

`ProtogaLattice/Implementation/Compression/Akita/Transcript/`

* [CommitmentDigest.lean](ProtogaLattice/Implementation/Compression/Akita/Transcript/CommitmentDigest.lean): SHA3-256 of an Akita group's canonical commitment bytes
* [GrindingSchedule.lean](ProtogaLattice/Implementation/Compression/Akita/Transcript/GrindingSchedule.lean): Grinding requests for the six registered Akita key30 rows
* [SumcheckWire.lean](ProtogaLattice/Implementation/Compression/Akita/Transcript/SumcheckWire.lean): Canonical root sumcheck message and challenge replay

`ProtogaLattice/Implementation/Compression/Algebra/`

* [Key.lean](ProtogaLattice/Implementation/Compression/Algebra/Key.lean): The committed Ajtai key and the key reduction

`ProtogaLattice/Implementation/Compression/Argument/`

* [Clear.lean](ProtogaLattice/Implementation/Compression/Argument/Clear.lean): Witnesses for the registered runs in a decoded kind-15 argument
* [Codec.lean](ProtogaLattice/Implementation/Compression/Argument/Codec.lean): Canonical length-prefixed fields in the kind-15 aggregate argument
* [Final.lean](ProtogaLattice/Implementation/Compression/Argument/Final.lean): Kind-15 terminal evaluations and the joint opening
* [Fresh.lean](ProtogaLattice/Implementation/Compression/Argument/Fresh.lean): Fresh kind-15 sum-checks at their replayed challenges

`ProtogaLattice/Implementation/Compression/Files/`

* [Direct.lean](ProtogaLattice/Implementation/Compression/Files/Direct.lean): Canonical kind-17 v1 files for one-step joint lanes
* [DirectReplay.lean](ProtogaLattice/Implementation/Compression/Files/DirectReplay.lean): Poseidon2 replay of the DR-034 factored one-step sum-checks
* [ScheduledFile.lean](ProtogaLattice/Implementation/Compression/Files/ScheduledFile.lean): Kind-15 files under the registered v1 key30 schedule
* [VerifiedFile.lean](ProtogaLattice/Implementation/Compression/Files/VerifiedFile.lean): From the registered kind-15 file to its running and fresh witnesses

`ProtogaLattice/Implementation/Compression/Game/`

* [CheckpointOpening.lean](ProtogaLattice/Implementation/Compression/Game/CheckpointOpening.lean): Opening knowledge under a checkpoint coupling

`ProtogaLattice/Implementation/Compression/Piecewise/`

* [Inner.lean](ProtogaLattice/Implementation/Compression/Piecewise/Inner.lean): Concrete inner fields of the experimental piecewise envelope
* [Metadata.lean](ProtogaLattice/Implementation/Compression/Piecewise/Metadata.lean): Canonical create metadata for the piecewise envelope
* [RunWire.lean](ProtogaLattice/Implementation/Compression/Piecewise/RunWire.lean): The whole-run claim on the wire
* [Wire.lean](ProtogaLattice/Implementation/Compression/Piecewise/Wire.lean): The linked create's proof envelope

`ProtogaLattice/Implementation/Compression/Run/`

* [Prefix.lean](ProtogaLattice/Implementation/Compression/Run/Prefix.lean): Kind-15 run parts before the aggregate argument

`ProtogaLattice/Implementation/Compression/Transcript/`

* [Draws.lean](ProtogaLattice/Implementation/Compression/Transcript/Draws.lean): Reading the challenges and opening session of a kind-15 transcript
* [Ops.lean](ProtogaLattice/Implementation/Compression/Transcript/Ops.lean): The standard kind-15 compression transcript on the v1 Poseidon2 duplex
* [Replay.lean](ProtogaLattice/Implementation/Compression/Transcript/Replay.lean): Fixed Poseidon2 replay of the kind-15 verifier

`ProtogaLattice/Implementation/Compression/Verifier/`

* [Matrices.lean](ProtogaLattice/Implementation/Compression/Verifier/Matrices.lean): The CCS matrices of a relation and the matrix weights they give
* [Pass.lean](ProtogaLattice/Implementation/Compression/Verifier/Pass.lean): The verifier's one pass over the rows of each relation
* [Slice.lean](ProtogaLattice/Implementation/Compression/Verifier/Slice.lean): Slices of a committed table
* [Weights.lean](ProtogaLattice/Implementation/Compression/Verifier/Weights.lean): The values of the public tables at the point of the first sum-check

`ProtogaLattice/Implementation/Export/Circuits/`

* [BlockPackage.lean](ProtogaLattice/Implementation/Export/Circuits/BlockPackage.lean): A memory block's package files
* [CircuitVectors.lean](ProtogaLattice/Implementation/Export/Circuits/CircuitVectors.lean): `vectors/circuit/`: one vector per gadget of DR-018's circuits
* [CircuitVectorsMain.lean](ProtogaLattice/Implementation/Export/Circuits/CircuitVectorsMain.lean): `pgl-circuit-vectors`
* [LanePackageVectors.lean](ProtogaLattice/Implementation/Export/Circuits/LanePackageVectors.lean): `vectors/lane_package/`: `F'` on the lane cube and its golden base step at v1
* [LanePackageVectorsMain.lean](ProtogaLattice/Implementation/Export/Circuits/LanePackageVectorsMain.lean): `pgl-lane-package`
* [MemoryRunVectors.lean](ProtogaLattice/Implementation/Export/Circuits/MemoryRunVectors.lean): `vectors/memory_run/`: the whole-run step and close blocks, and the first plan's honest run
* [MemoryRunVectorsMain.lean](ProtogaLattice/Implementation/Export/Circuits/MemoryRunVectorsMain.lean): `lake exe pgl-memory-run`
* [PackageCommon.lean](ProtogaLattice/Implementation/Export/Circuits/PackageCommon.lean): The package exporter's generic parts: the golden seed and start, words, `pp` folded and the rendering

`ProtogaLattice/Implementation/Export/Parameters/`

* [Vectors.lean](ProtogaLattice/Implementation/Export/Parameters/Vectors.lean): v1's parameters as data, for the Python checks

`ProtogaLattice/Implementation/Export/Vectors/`

* [Common.lean](ProtogaLattice/Implementation/Export/Vectors/Common.lean): What the exporters share: v1's applications, a step's inputs and the JSON rendering
* [Fill.lean](ProtogaLattice/Implementation/Export/Vectors/Fill.lean): The prover's assignment as an array
* [GoldenVectors.lean](ProtogaLattice/Implementation/Export/Vectors/GoldenVectors.lean): The Poseidon2 golden circuit and its setup
* [LaneFsVectors.lean](ProtogaLattice/Implementation/Export/Vectors/LaneFsVectors.lean): Test vectors for DR-030's step on the lane cube
* [LaneFsVectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/LaneFsVectorsMain.lean): `pgl-lane-fs-vectors`
* [LaneGoldenVectors.lean](ProtogaLattice/Implementation/Export/Vectors/LaneGoldenVectors.lean): The Poseidon2 golden vector on DR-030's step on the lane cube
* [LaneGoldenVectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/LaneGoldenVectorsMain.lean): `pgl-lane-golden`
* [LaneRunVectors.lean](ProtogaLattice/Implementation/Export/Vectors/LaneRunVectors.lean): Test vectors for honest runs of DR-030's step on the lane cube and its final check
* [LaneRunVectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/LaneRunVectorsMain.lean): `pgl-lane-run-vectors`
* [Vectors.lean](ProtogaLattice/Implementation/Export/Vectors/Vectors.lean): Test vectors for `R_q` at v1
* [VectorsMain.lean](ProtogaLattice/Implementation/Export/Vectors/VectorsMain.lean): `pgl-vectors`
* [VectorsSpec.lean](ProtogaLattice/Implementation/Export/Vectors/VectorsSpec.lean): The vector emitter's constants are v1's

`ProtogaLattice/Implementation/FPrime/`

* [CCS.lean](ProtogaLattice/Implementation/FPrime/CCS.lean): `F'`'s CCS on the lane cube and its layout
* [Transition.lean](ProtogaLattice/Implementation/FPrime/Transition.lean): `F'` over the step on the lane cube in one slot, as a formal circuit

`ProtogaLattice/Implementation/FPrime/Stack/`

* [Transition.lean](ProtogaLattice/Implementation/FPrime/Stack/Transition.lean): `F'`'s scalings, its guard and its state forms

`ProtogaLattice/Implementation/FPrime/TwoSlot/`

* [AccVerifier.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/AccVerifier.lean): The compiled accumulation verifier as a formal circuit
* [CCS.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/CCS.lean): The two-slot step circuits' CCS reads through its link rows
* [CloseLane.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/CloseLane.lean): The closing lane of variant R, as a formal circuit
* [Layout.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/Layout.lean): The two-slot step circuits as CCS data, and their layouts
* [Light.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/Light.lean): The light fold verifier of the two-slot step circuit
* [RLayout.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RLayout.lean): The step circuits of variant R as CCS data, and their layouts
* [RStep.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RStep.lean): The step circuit of variant R over a fold verifier of its kind, as a formal circuit
* [RStepIdeal.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RStepIdeal.lean): The refresh kind's update of the ideal step circuit of variant R
* [RefreshCheck.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshCheck.lean): The refresh step's checks on the lane cube, as formal circuits
* [RefreshFold.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshFold.lean): The refresh step's fold of `K + 1` instances, as a formal circuit
* [RefreshGadget.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshGadget.lean): The refresh fold verifier of the two-slot step circuit
* [RefreshTranscript.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshTranscript.lean): The refresh step's transcript on the lane cube, as a formal circuit
* [RefreshVerifier.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/RefreshVerifier.lean): The refresh step on the lane cube: its verifier as a formal circuit
* [Transition.lean](ProtogaLattice/Implementation/FPrime/TwoSlot/Transition.lean): The two-slot step circuit over a fold verifier of its kind, as a formal circuit

`ProtogaLattice/Implementation/Folding/Boot/Computation/`

* [Basic.lean](ProtogaLattice/Implementation/Folding/Boot/Computation/Basic.lean): PGL-Boot on the homogenized accumulator, executable
* [Divide.lean](ProtogaLattice/Implementation/Folding/Boot/Computation/Divide.lean): Division by the generators `Z_rs`, executable
* [Repair.lean](ProtogaLattice/Implementation/Folding/Boot/Computation/Repair.lean): DR-004's repaired boot, executable

`ProtogaLattice/Implementation/Folding/Lane/Computation/`

* [ChunkDigits.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/ChunkDigits.lean): Chunked balanced-ternary digits
* [Claims.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Claims.lean): DR-030: the claims and the twisted reads on the lane cube, by element
* [Compact.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Compact.lean): The lane accumulator projected onto its folded constant term
* [Compress.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Compress.lean): The claims of the compression argument on the lane cube
* [CompressError.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/CompressError.lean): The compression argument's error at v1's shapes on the lane cube
* [Decide.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Decide.lean): DR-030: the accumulator's relation on the lane cube, decided
* [Encode.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Encode.lean): DR-030: Rust's encoding on the lane cube, its digits and its count
* [Extend.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Extend.lean): DR-030: the range term extended, and `F` on the elements with a row
* [FinalFork.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/FinalFork.lean): Replaying a v1 lane transcript with one programmed final request
* [Fresh.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Fresh.lean): Π_CCS on a run's last fresh instance, on the lane cube, as a public-coin game
* [GammaFork.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/GammaFork.lean): Programming the pre-message gamma at its exact verifier address
* [Gate.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Gate.lean): Four-point recovery for sparse seventh-power gates
* [Layout.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Layout.lean): DR-030: the layout, its decoding and encoding, and the ring entries, executable
* [Prover.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Prover.lean): DR-030: the honest prover on the lane cube, executable
* [RefreshStep.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/RefreshStep.lean): The refresh step on the lane cube, non-interactive: the transcript, the proof and the verifier
* [RefreshStepSpec.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/RefreshStepSpec.lean): The refresh step on the lane cube, non-interactive: what its verifier accepts, and its prover
* [ReplyFork.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/ReplyFork.lean): Prefix-consistent byte replies at one lane transcript request
* [Rounds.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Rounds.lean): DR-030: the accumulator's term on the lane cube, in the coefficient and the position rounds
* [Run.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Run.lean): DR-030: the honest run on the lane cube, steps through DR-008's transcript
* [RunSpec.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/RunSpec.lean): DR-030: the honest run on the lane cube is accepted and passes the final check
* [Step.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Step.lean): DR-030: the step on the lane cube, non-interactive: the transcript, the proof and the verifier
* [StepSpec.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/StepSpec.lean): DR-030: the step on the lane cube, non-interactive: what its verifier accepts, and its prover
* [Verifier.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/Verifier.lean): DR-030: the accumulator, the readings and the verifier on the lane cube, executable
* [ZeroFresh.lean](ProtogaLattice/Implementation/Folding/Lane/Computation/ZeroFresh.lean): Lane claims for a zero witness

`ProtogaLattice/Implementation/Folding/Lane/Prover/`

* [BodyTable.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/BodyTable.lean): Finite-table implementation of the normalized honest prover for the fixed v1 parameters
* [Machine.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Machine.lean): Polynomial-time existence of an honest fold prover on the original compact request

`ProtogaLattice/Implementation/Folding/Lane/Prover/Context/`

* [Codec.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Context/Codec.lean): Recovering the normalized circuit and layout from their framed words
* [Encoding.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Context/Encoding.lean): Uniform size and polynomial-time construction of the normalized fold circuit and layout

`ProtogaLattice/Implementation/Folding/Lane/Prover/Input/`

* [Encoding.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/Encoding.lean): Separating the setup request from the honest prover state
* [Index.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/Index.lean): Reading the run index and writing its full successor
* [IndexBytes.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/IndexBytes.lean): Serializing the honest fold index for the Fiat–Shamir transcript
* [IndexSemantics.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Input/IndexSemantics.lean): How the run index determines the honest fold output

`ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/`

* [Claims.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Claims.lean): Honest claim polynomials under zero padding of the circuit columns
* [ClaimsBody.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/ClaimsBody.lean): Agreement of the full honest prover body on normalized snapshots
* [Clip.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Clip.lean): The original and normalized circuits produce the same honest claims
* [Digest.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Digest.lean): Computing the honest fold's public parameters from its original binary request
* [Layout.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Layout.lean): Preservation of column reads across v1 span layouts
* [Preparation.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Setup/Preparation.lean): The sparse CCS used by an honest fold at an arbitrary v1 column exponent

`ProtogaLattice/Implementation/Folding/Lane/Prover/Snapshot/`

* [Encoding.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Snapshot/Encoding.lean): A bounded input for the fixed part of the honest prover output
* [Read.lean](ProtogaLattice/Implementation/Folding/Lane/Prover/Snapshot/Read.lean): Recovering the bounded data that determine an honest fold

`ProtogaLattice/Implementation/Folding/Lane/Verifier/`

* [Prefix.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Prefix.lean): Bounded reads of adversarial v1 fold messages (HyperNova Definition 8)
* [PrefixTable.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/PrefixTable.lean): Cost of evaluating a verifier determined by a bounded wire prefix
* [SuccinctFold.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/SuccinctFold.lean): Succinct online verification with polynomial digest preprocessing for the fixed v1 lane
* [SuccinctFoldCost.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/SuccinctFoldCost.lean): Preprocessing, proof size and online work for HyperNova Definition 8
* [TableCost.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/TableCost.lean): Charging the finite verifier table and all excess proof bytes
* [WireSize.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/WireSize.lean): Header length of the online v1 verifier with a digest verification key

`ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/`

* [Codec.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/Codec.lean): Injectivity of the typed v1 verifier fields
* [Prefix.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/Prefix.lean): Agreement of the v1 verifier on the first 31,048 wire bytes
* [Verifier.lean](ProtogaLattice/Implementation/Folding/Lane/Verifier/Compact/Verifier.lean): The online fold verifier on a fixed CCS and the original parameter digest

`ProtogaLattice/Implementation/Folding/Merged/Computation/`

* [BindLinear.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/BindLinear.lean): DR-015's merged sum-check: the ring tables bound to `E` through the matrices
* [CoeffRounds.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/CoeffRounds.lean): DR-015's merged sum-check: the coefficient rounds from the accumulator's claims
* [ColumnPrefix.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/ColumnPrefix.lean): Column weights from the populated row prefix
* [Columns.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/Columns.lean): DR-015's claims at a point, summed by column
* [NextWitness.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/NextWitness.lean): DR-027's fold: the next witness's product in small integers
* [PositionRound.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/PositionRound.lean): DR-015's merged sum-check: the position rounds, stepped and factored
* [Prover.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/Prover.lean): DR-015's merged front end: the executable prover
* [RoundZero.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/RoundZero.lean): DR-015's merged sum-check: round 0's range term in small integers
* [Verifier.lean](ProtogaLattice/Implementation/Folding/Merged/Computation/Verifier.lean): DR-015's merged verifier, executable: the final check by its closed forms

`ProtogaLattice/Implementation/Folding/Range/Computation/`

* [NC.lean](ProtogaLattice/Implementation/Folding/Range/Computation/NC.lean): Π_NC's sumcheck polynomial and verifier, executable
* [Rq.lean](ProtogaLattice/Implementation/Folding/Range/Computation/Rq.lean): DR-003's range proof over `R_q`, executable

`ProtogaLattice/Implementation/Folding/SlackFold/Computation/`

* [Basic.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/Basic.lean): DR-001's fold at `k = 1`, executable
* [CCS.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/CCS.lean): Constraint systems in CCS form
* [Rows.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/Rows.lean): Executable constraint rows for the fold
* [Transcript.lean](ProtogaLattice/Implementation/Folding/SlackFold/Computation/Transcript.lean): The transcript order of v1's fold

`ProtogaLattice/Implementation/Folding/Stack/`

* [Nega.lean](ProtogaLattice/Implementation/Folding/Stack/Nega.lean): The ring twist of `ℤ_q[X]/(X^N + 1)`
* [Twist.lean](ProtogaLattice/Implementation/Folding/Stack/Twist.lean): The ring twist: a multiplier in `R ⊗ E` whose constant term is a coefficient functional

`ProtogaLattice/Implementation/Folding/Stack/Computation/`

* [Acc.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Acc.lean): The coefficients of a twisted product
* [Prover.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Prover.lean): A prover of the step's front end, executable
* [Reads.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Reads.lean): The step's readings and stacked claims, executable
* [Step.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Step.lean): The step's proof, its bytes and its pattern
* [StepSpec.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/StepSpec.lean): The step's proof decodes from its encoding, and the prover it denotes
* [Twist.lean](ProtogaLattice/Implementation/Folding/Stack/Computation/Twist.lean): The stacked step's ring twist, executable

`ProtogaLattice/Implementation/Folding/TwoSlot/`

* [Blocks.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Blocks.lean): Materialized v1 openings and balanced reset of the selected slot
* [Capture.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Capture.lean): Recording post-fold openings and recovering every honest input
* [History.lean](ProtogaLattice/Implementation/Folding/TwoSlot/History.lean): Forward extraction from private mixed openings and separate public frames
* [Inverse.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Inverse.lean): Executable inversion of nonzero v1 challenges
* [Step.lean](ProtogaLattice/Implementation/Folding/TwoSlot/Step.lean): Recovering and checking an opening from one mixed output

`ProtogaLattice/Implementation/Folding/V1/`

* [RepairedSchedule.lean](ProtogaLattice/Implementation/Folding/V1/RepairedSchedule.lean): Schedules with DR-004's repaired boot

`ProtogaLattice/Implementation/IVC/Compiler/`

* [Cutoff.lean](ProtogaLattice/Implementation/IVC/Compiler/Cutoff.lean): Computing the metadata row cutoff from the binary CCS row count
* [RegisterProgram.lean](ProtogaLattice/Implementation/IVC/Compiler/RegisterProgram.lean): Straight-line byte-register assignments on a finite stack machine

`ProtogaLattice/Implementation/IVC/Compiler/Assignment/`

* [Time.lean](ProtogaLattice/Implementation/IVC/Compiler/Assignment/Time.lean): Polynomial-time evaluation and serialization of the complete v1 assignment

`ProtogaLattice/Implementation/IVC/Compiler/Cells/`

* [Writer.lean](ProtogaLattice/Implementation/IVC/Compiler/Cells/Writer.lean): Writing the binary column and coefficient of one recovered metadata cell

`ProtogaLattice/Implementation/IVC/Compiler/Dimensions/`

* [Equations.lean](ProtogaLattice/Implementation/IVC/Compiler/Dimensions/Equations.lean): Checking the binary row and column equations of the reversible CCS compiler
* [Reader.lean](ProtogaLattice/Implementation/IVC/Compiler/Dimensions/Reader.lean): Reading and validating the four binary dimension fields of a CCS source

`ProtogaLattice/Implementation/IVC/Compiler/Field/`

* [Arithmetic.lean](ProtogaLattice/Implementation/IVC/Compiler/Field/Arithmetic.lean): Source-gate field arithmetic on the compiler's canonical wire encoding
* [Circuit.lean](ProtogaLattice/Implementation/IVC/Compiler/Field/Circuit.lean): Bit circuits for the source compiler's v1 field addition and multiplication

`ProtogaLattice/Implementation/IVC/Compiler/Framing/`

* [WriterHeader.lean](ProtogaLattice/Implementation/IVC/Compiler/Framing/WriterHeader.lean): Deriving metadata dimensions and rows from a serialized source program

`ProtogaLattice/Implementation/IVC/Compiler/Gates/`

* [AigMachine.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/AigMachine.lean): Executing a bitblasted circuit on a byte-stack machine
* [Loop.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/Loop.lean): Sequential source-gate evaluation on the serialized wire table
* [Operands.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/Operands.lean): Resolving both absolute wire indices of a source gate on the current assignment
* [PrepareGates.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/PrepareGates.lean): Preparing a dimension-checked source for the gate and output scanner
* [Step.lean](ProtogaLattice/Implementation/IVC/Compiler/Gates/Step.lean): Evaluating a source gate against the current wire table on a finite byte machine

`ProtogaLattice/Implementation/IVC/Compiler/Rows/`

* [Compare.lean](ProtogaLattice/Implementation/IVC/Compiler/Rows/Compare.lean): Comparing binary row indices for the source metadata of HyperNova Definition 12
* [Writer.lean](ProtogaLattice/Implementation/IVC/Compiler/Rows/Writer.lean): Serializing the ordered coefficients of a single arithmetic row

`ProtogaLattice/Implementation/IVC/Compiler/Shape/`

* [Matrix.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/Matrix.lean): Isolating the first CCS matrix from a binary shape tape
* [ReadShape.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/ReadShape.lean): Applying source validation to CCS metadata and returning the decoded source
* [SortWords.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/SortWords.lean): Sorting binary word operands with an equality tag
* [Writer.lean](ProtogaLattice/Implementation/IVC/Compiler/Shape/Writer.lean): Serializing the v1 compiler's four sparse matrices and shape header

`ProtogaLattice/Implementation/IVC/Compiler/Structure/`

* [Time.lean](ProtogaLattice/Implementation/IVC/Compiler/Structure/Time.lean): Polynomial-time structure decoding for the reversible v1 CCS compiler

`ProtogaLattice/Implementation/IVC/Compiler/Wires/`

* [Column.lean](ProtogaLattice/Implementation/IVC/Compiler/Wires/Column.lean): Converting a source wire index to its CCS column

`ProtogaLattice/Implementation/IVC/Compiler/Writers/`

* [AdviceCarry.lean](ProtogaLattice/Implementation/IVC/Compiler/Writers/AdviceCarry.lean): Adding the four state wires to the source advice count
* [FactorWriter.lean](ProtogaLattice/Implementation/IVC/Compiler/Writers/FactorWriter.lean): Writing both sparse factor matrices from program bytes
* [OutputReader.lean](ProtogaLattice/Implementation/IVC/Compiler/Writers/OutputReader.lean): Checking recovered program operands and outputs against their wire bound

`ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/`

* [Expand.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Expand.lean): Building the checkpoint address table from successive encoded transcript segments
* [Match.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Match.lean): Fixed-checkpoint transcript comparison and reply selection
* [Observed.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Observed.lean): Reconstructing the replay oracle from the observed final challenge request
* [Parser.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Parser.lean): Serving a checkpoint lookup directly from encoded transcript operations
* [Payload.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Payload.lean): Machine costs for writing and reading a fixed checkpoint’s raw reply payload
* [RawRoute.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/RawRoute.lean): Selecting a checkpoint reply by transcript depth and exact address
* [RawRow.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/RawRow.lean): A single byte machine for indexed reads of checkpoint reply rows
* [Scan.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Scan.lean): Scanning prepared checkpoint addresses on one finite byte machine
* [Uniform.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Lookup/Uniform.lean): One lookup machine for every complete 33-read checkpoint

`ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/`

* [ArgumentKeyRequest.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/ArgumentKeyRequest.lean): Computing the deployed key-request bytes from the seed and kind-14 arguments
* [Cell.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Cell.lean): Serializing a kind-14 sparse cell on its requested row
* [Cursor.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Cursor.lean): Reading a sparse matrix cursor on the kind-14 argument tape
* [Descriptor.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Descriptor.lean): Reading the application descriptor from kind-14 experiment arguments
* [Exponent.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Exponent.lean): Encoding the kind-14 key-request header
* [FourForms.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/FourForms.lean): Serializing all four forms at the current matrix row
* [KeyBytes.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/KeyBytes.lean): Reassembling the deployed key request from its checked argument fields
* [MatrixMachine.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/MatrixMachine.lean): Iterating the sparse matrices on the physical verifier tape
* [MatrixScan.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/MatrixScan.lean): Assembling the verifier key bytes by scanning the four encoded matrices
* [MatrixTime.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/MatrixTime.lean): Bounding the four-matrix traversal from its initial cursor
* [ReverseWriter.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/ReverseWriter.lean): Writing one fixed bit string per symbol in reverse input order
* [RowMachine.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/RowMachine.lean): Running the sparse-row cursor on a single bit-tape machine
* [RowScan.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/RowScan.lean): Reading a complete sparse row by inspecting the encoded matrix suffix
* [Rows.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Rows.lean): Serializing ordered sparse matrices for the kind-14 key request
* [Spans.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Spans.lean): Serializing the full span layout from kind-14 verifier arguments
* [Word.lean](ProtogaLattice/Implementation/IVC/History/Checkpoint/Reference/Parameters/Word.lean): Streaming canonical argument words onto the key-request tape

`ProtogaLattice/Implementation/IVC/Scheme/`

* [FoldProjectionMachine.lean](ProtogaLattice/Implementation/IVC/Scheme/FoldProjectionMachine.lean): Removing a framed stage prefix after a DR-018 stage machine halts

`ProtogaLattice/Implementation/IVC/Scheme/Update/`

* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Machine.lean): One affine-time machine for the complete accepted v1 update
* [PriorVerifier.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/PriorVerifier.lean): Replay of the prior clear fold at the original update configuration
* [Seeded.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Seeded.lean): Running the recursive successor from the public 32-byte setup seed
* [SnapshotMachine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/SnapshotMachine.lean): The affine lookup machine on bounded update snapshots

`ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/`

* [Fields.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/Fields.lean): Shared F′ field readers for applications selected after setup
* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/Machine.lean): Computing a recursive successor from one setup request, parent stage and opening
* [Stage.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Adaptive/Stage.lean): Expected time for a recursive update after a finite-tape record producer

`ProtogaLattice/Implementation/IVC/Scheme/Update/Cost/`

* [Input.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Cost/Input.lean): Locating row records on the accepted update wire
* [Select.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Cost/Select.lean): Selecting a linear form from an accepted update

`ProtogaLattice/Implementation/IVC/Scheme/Update/Encoding/`

* [AccumulatorBytes.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Encoding/AccumulatorBytes.lean): Canonical decoder for the running accumulator in v1 fold and update requests
* [OpeningBytes.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Encoding/OpeningBytes.lean): Canonical machine encodings for lane openings and Module-SIS evidence

`ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/`

* [Branches.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/Branches.lean): Case analysis of the accepted clear-prefix update on its original prior proof
* [Output.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/Output.lean): The tagged clear update at the final fold
* [State.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fold/State.lean): The base and resumed prover states consumed by a clear-prefix update

`ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/`

* [CoefficientRead.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/CoefficientRead.lean): Reading a DR-033 digit directly from a serialized recursive opening
* [ColumnBatch.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/ColumnBatch.lean): Reading a list of recursive field columns from a successful opening
* [ColumnMachine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/ColumnMachine.lean): Computing one recursive column from a canonical successful opening
* [ColumnRead.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/ColumnRead.lean): Single-scan DR-033 column input for the recursive update
* [Counter.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/Counter.lean): Canonical iteration counters from recursive field words
* [DigitArithmetic.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/DigitArithmetic.lean): Horner evaluation of little-endian DR-033 column digits
* [HashInput.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/HashInput.lean): The next recursive hash input from the canonical opening
* [PriorFields.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/PriorFields.lean): The predecessor proof from recursive CCS columns and the inherited decider witness
* [SpanPrefix.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/SpanPrefix.lean): Fresh witness elements used by the v1 recursive update
* [StateWitness.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Fresh/StateWitness.lean): Canonical state and application witness fields in the recursive successor

`ProtogaLattice/Implementation/IVC/Scheme/Update/Input/`

* [Dynamic.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Dynamic.lean): Removing the counted span list from an update request
* [Encoding.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Encoding.lean): Recovering the canonical key request and dynamic update fields
* [Layout.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Layout.lean): Equality of packed update witnesses across column exponents
* [Prior.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Prior.lean): Scanning the update wire for its tagged prior proof
* [Seed.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Seed.lean): Reformatting the seed on the original update wire
* [Snapshot.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Snapshot.lean): Bounds and canonical readback for dynamic update fields

`ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/`

* [Fill.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/Fill.lean): Public columns and the fresh opening after writing the update
* [Ops.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/Ops.lean): The fixed F′ operation sequence across accepted v1 setups
* [Prior.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/Prior.lean): Canonical components of the prior clear proof
* [State.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Input/Fresh/State.lean): Agreement of the base and resumed fresh prover states

`ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/`

* [CanonicalUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/CanonicalUpdate.lean): Affine-time advancement of the canonical v1 extraction record
* [Fields.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/Fields.lean): Bounded field extraction for the physical pending-stage update
* [FreshRead.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/FreshRead.lean): Reading fresh openings into bounded canonical stage fields
* [InheritedUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/InheritedUpdate.lean): Updating the canonical recursive record while forwarding its inherited witness
* [OpeningParts.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/OpeningParts.lean): Splitting the canonical opening and copying the inherited witness bits
* [PendingUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/PendingUpdate.lean): Computing the successor of a physical extraction stage
* [Prefix.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/Prefix.lean): Reading the running accumulator prefix for the recursive successor
* [PriorBytes.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/PriorBytes.lean): Reattaching the inherited witness to the predecessor proof
* [SpanUpdate.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/SpanUpdate.lean): Recursive successor using the occupied part of the fresh opening
* [Tape.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Physical/Tape.lean): Composing a stage machine with a linear-time record update

`ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/`

* [Driver.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/Driver.lean): A byte machine for a linked sequence of registered updates
* [Header.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/Header.lean): Computing the next recursive request header from the serialized fields
* [Sequence.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Registered/Sequence.lean): Total transitions for successive registered recursive updates

`ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/`

* [CanonicalWitness.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/CanonicalWitness.lean): Computing every canonical F′ witness field from the opening and setup request
* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Machine.lean): Computing application witness fields from the opening and DR-011 request
* [RecordAssembly.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/RecordAssembly.lean): Assembling a recursive record from a derived key, canonical witness, parent stage and opening
* [Stream.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Stream.lean): Reading the recursive application witness from the DR-033 spans in order

`ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/`

* [Decode.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Decode.lean): Matching serialized DR-033 slices to the canonical F′ witness fields
* [Machine.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Machine.lean): Decoding either DR-033 span with a single tagged byte machine
* [Stream.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Stream.lean): A common machine for a stream of variable-width F′ fields
* [Tape.lean](ProtogaLattice/Implementation/IVC/Scheme/Update/Witness/Spans/Tape.lean): Reading serialized DR-033 tags and taking the associated coefficient bytes

`ProtogaLattice/Implementation/IVC/Verifier/`

* [Final.lean](ProtogaLattice/Implementation/IVC/Verifier/Final.lean): The compressed final verifier for the runs of a transaction on the lane cube

`ProtogaLattice/Implementation/IVC/Verifier/Clear/`

* [HistoryBudget.lean](ProtogaLattice/Implementation/IVC/Verifier/Clear/HistoryBudget.lean): Witness extraction at budgets below the clear proof length
* [ProofBytes.lean](ProtogaLattice/Implementation/IVC/Verifier/Clear/ProofBytes.lean): Reading the prior clear proof in the ordinary v1 update request

`ProtogaLattice/Implementation/IVC/Verifier/ClearFile/`

* [Arguments.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/Arguments.lean): Encoding caller-supplied clear verifier arguments in the history experiment
* [File.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/File.lean): Canonical kind-14 clear proof files
* [Submission.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/Submission.lean): Reading the arguments to the clear v1 verifier
* [Verifier.lean](ProtogaLattice/Implementation/IVC/Verifier/ClearFile/Verifier.lean): Acceptance of a kind-14 submission under its supplied application key

`ProtogaLattice/Implementation/IVC/Verifier/Key/`

* [DeciderKey.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/DeciderKey.lean): DR-014's decider key
* [FieldProgram.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/FieldProgram.lean): Compiling arithmetic on the 16 v1 digest lanes to a finite bit-circuit machine
* [Sampler.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Sampler.lean): DR-011 key coefficient rejection on a finite byte machine

`ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/`

* [Assembly.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/Assembly.lean): Sparse assembly of the v1 decider CCS for arbitrary selected application blocks
* [Header.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/Header.lean): Writing the actual v1 decider CCS dimensions and term list from the key request
* [Writer.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/CCS/Writer.lean): Framing the pinned package and the selected application's sparse cells into a full key

`ProtogaLattice/Implementation/IVC/Verifier/Key/Cells/`

* [Output.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Cells/Output.lean): Emission of nonzero sparse cells in the v1 key

`ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/`

* [Coefficient.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/Coefficient.lean): Selecting a coefficient from a serialized sparse matrix term by its column
* [ColumnTerms.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/ColumnTerms.lean): Streaming every coefficient on one sparse column into the field adder
* [TermHeader.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Columns/TermHeader.lean): Replacing a linear form's term count with a column-zero term for its constant

`ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/`

* [Chunks.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Chunks.lean): Chunking the DR-011 digest preimage into Poseidon2's 12-element rate
* [Hash.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Hash.lean): Hashing the tagged rate blocks to the actual DR-011 parameter digest
* [Prepared.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Prepared.lean): Computing DR-011's tag and digest together from counts and padded field words
* [Rate.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Rate.lean): Absorbing a 12-element DR-011 rate block before the Poseidon2 permutation
* [Wire.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Digest/Wire.lean): Converting little-endian preimage bytes to fixed-rate Poseidon2 input bits

`ProtogaLattice/Implementation/IVC/Verifier/Key/Input/`

* [Column.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Input/Column.lean): Checking the application's declared column width from the original v1 setup request

`ProtogaLattice/Implementation/IVC/Verifier/Key/Layout/`

* [Dimension.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Layout/Dimension.lean): Reading a deployed CCS column exponent
* [LayoutReader.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Layout/LayoutReader.lean): Reading the v1 layout from the serialized application

`ProtogaLattice/Implementation/IVC/Verifier/Key/Oracle/`

* [Solution.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Oracle/Solution.lean): Module-SIS evidence after adaptive DR-011 matrix queries
* [WordSolver.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Oracle/WordSolver.lean): Public-seed Module-SIS solvers with access to raw DR-011 words

`ProtogaLattice/Implementation/IVC/Verifier/Key/Poseidon/`

* [Round.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Poseidon/Round.lean): Arithmetic circuits for the Poseidon2 layer used by the DR-011 public-parameter digest

`ProtogaLattice/Implementation/IVC/Verifier/Key/Rows/`

* [At.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Rows/At.lean): Selecting a fixed row or the zero form from a serialized v1 setup request
* [Parser.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Rows/Parser.lean): Reading the selected matrix forms from a serialized v1 setup request

`ProtogaLattice/Implementation/IVC/Verifier/Key/Tag/`

* [Frames.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Tag/Frames.lean): The two framed and padded SHAKE256 blocks of the DR-011 parameter-set tag
* [Keccak.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Tag/Keccak.lean): Absorbing a SHAKE256 rate block into a 25-lane Keccak state

`ProtogaLattice/Implementation/IVC/Verifier/Key/Words/`

* [Count.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Words/Count.lean): Computing the DR-007 length field from a stream of comma-terminated binary words
* [Stream.lean](ProtogaLattice/Implementation/IVC/Verifier/Key/Words/Stream.lean): Transcoding comma-delimited field words into the canonical DR-011 preimage

`ProtogaLattice/Implementation/Machines/Bits/`

* [AffineProgram.lean](ProtogaLattice/Implementation/Machines/Bits/AffineProgram.lean): Pointwise affine composition on canonical bit strings
* [Filter.lean](ProtogaLattice/Implementation/Machines/Bits/Filter.lean): Scanning canonical records with a finite bit transducer
* [Polynomial.lean](ProtogaLattice/Implementation/Machines/Bits/Polynomial.lean): Polynomial-time composition on the canonical physical bit tapes
* [Program.lean](ProtogaLattice/Implementation/Machines/Bits/Program.lean): Affine programs on framed bit strings
* [Select.lean](ProtogaLattice/Implementation/Machines/Bits/Select.lean): Selecting one of two canonical record fields on a physical tape

`ProtogaLattice/Implementation/Machines/Bytecode/`

* [AfterBytePrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/AfterBytePrefix.lean): Running a byte machine on the suffix after a fixed-width prefix
* [BitByteCall.lean](ProtogaLattice/Implementation/Machines/Bytecode/BitByteCall.lean): Calling a byte program on a canonical bit tape
* [ByteAppend.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteAppend.lean): Concatenating the outputs of two finite byte programs on a common input
* [ByteBlockFold.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteBlockFold.lean): Iterating a finite byte routine over fixed-width blocks with a persistent accumulator
* [ByteBlockMap.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteBlockMap.lean): Reusing one finite byte program on a stream of fixed-size blocks
* [ByteChoice.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteChoice.lean): Choosing between two finite byte machines using a leading flag byte
* [ByteChoiceCost.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteChoiceCost.lean): Finite control of a byte-flag branch
* [ByteFixedPrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteFixedPrefix.lean): Transforming one fixed-size prefix while preserving an arbitrary byte suffix
* [BytePipeline.lean](ProtogaLattice/Implementation/Machines/Bytecode/BytePipeline.lean): Sequential composition of finite machines sharing their byte input and output stack
* [BytePolynomial.lean](ProtogaLattice/Implementation/Machines/Bytecode/BytePolynomial.lean): Composing polynomial-time byte encoders with explicit finite control
* [BytePrefixMap.lean](ProtogaLattice/Implementation/Machines/Bytecode/BytePrefixMap.lean): Mapping variable-size input records with a prefix-preserving child machine
* [ByteReplyCall.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteReplyCall.lean): Linking a stateful raw reply routine to a stateful programmed reply routine
* [ByteSegments.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteSegments.lean): Streaming delimited byte segments into fixed slots and emitting them in a new order
* [ByteSubroutine.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteSubroutine.lean): Calling a finite byte-stack machine inside another TM2 computation
* [ByteTime.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteTime.lean): Input-dependent running times for finite byte programs in the v1 cost model
* [ByteTransducer.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteTransducer.lean): Time bounds for finite transducers that emit byte lists
* [ByteTransfer.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteTransfer.lean): Fixed-length transfers between two stacks in a finite byte program
* [ByteWindow.lean](ProtogaLattice/Implementation/Machines/Bytecode/ByteWindow.lean): Copying fixed byte ranges in finite key-preparation pipelines
* [ClockedOutput.lean](ProtogaLattice/Implementation/Machines/Bytecode/ClockedOutput.lean): Total binary output under a physical transition cutoff
* [CompiledByteProgram.lean](ProtogaLattice/Implementation/Machines/Bytecode/CompiledByteProgram.lean): Packaging the finite types of a compiled byte program for use inside other machines
* [CountedWindow.lean](ProtogaLattice/Implementation/Machines/Bytecode/CountedWindow.lean): Reading a fixed byte window in blocks of 1,024
* [DropSeparator.lean](ProtogaLattice/Implementation/Machines/Bytecode/DropSeparator.lean): Removing a delimiter between two finite byte-machine outputs
* [FanoutScan.lean](ProtogaLattice/Implementation/Machines/Bytecode/FanoutScan.lean): Copying and framing finite stack inputs
* [KeepHeader.lean](ProtogaLattice/Implementation/Machines/Bytecode/KeepHeader.lean): Preserving a delimited byte prefix through a finite machine call
* [MachineOutput.lean](ProtogaLattice/Implementation/Machines/Bytecode/MachineOutput.lean): Output length for the finite-control machine of DR-018
* [MapBytePrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/MapBytePrefix.lean): Mapping the prefix of a delimited byte tape and preserving the entire suffix
* [OutputCleanup.lean](ProtogaLattice/Implementation/Machines/Bytecode/OutputCleanup.lean): Clearing auxiliary stacks after a returning finite-machine computation
* [OutputStatus.lean](ProtogaLattice/Implementation/Machines/Bytecode/OutputStatus.lean): Recording terminal status on the output stack before canonical cleanup
* [PrefixOutput.lean](ProtogaLattice/Implementation/Machines/Bytecode/PrefixOutput.lean): Charging a fixed binary prefix on a machine's canonical output
* [PrivateInput.lean](ProtogaLattice/Implementation/Machines/Bytecode/PrivateInput.lean): Passing a public bit string and a private tape to a producer machine
* [ReadPrefix.lean](ProtogaLattice/Implementation/Machines/Bytecode/ReadPrefix.lean): Reading a bounded message prefix on the DR-018 finite machine
* [RetainByteRecords.lean](ProtogaLattice/Implementation/Machines/Bytecode/RetainByteRecords.lean): Calling a byte program on fixed-width records while retaining their framed encoding
* [StackRouting.lean](ProtogaLattice/Implementation/Machines/Bytecode/StackRouting.lean): Executing a TM2 subroutine on renamed physical stacks
* [TabulatedControl.lean](ProtogaLattice/Implementation/Machines/Bytecode/TabulatedControl.lean): Finite control with explicit instruction tables
* [TransitionClock.lean](ProtogaLattice/Implementation/Machines/Bytecode/TransitionClock.lean): Enforcing a parameterized physical-transition limit on a finite machine
* [TypedControl.lean](ProtogaLattice/Implementation/Machines/Bytecode/TypedControl.lean): Finite-control cost of a TM2 statement under a change of stack indices
* [TypedSubroutine.lean](ProtogaLattice/Implementation/Machines/Bytecode/TypedSubroutine.lean): Calling a TM2 computation with dependent stack alphabets
* [ValidatePayload.lean](ProtogaLattice/Implementation/Machines/Bytecode/ValidatePayload.lean): Returning the original payload when the byte validator accepts

`ProtogaLattice/Implementation/Machines/Cost/`

* [BytePipelineCost.lean](ProtogaLattice/Implementation/Machines/Cost/BytePipelineCost.lean): Resource bounds for composing finite byte-stack programs
* [Lane.lean](ProtogaLattice/Implementation/Machines/Cost/Lane.lean): Machine inputs and cost bounds for the v1 lane
* [MapBytePrefixTime.lean](ProtogaLattice/Implementation/Machines/Cost/MapBytePrefixTime.lean): Polynomial running time for transforming a delimited byte prefix
* [ProfileSequence.lean](ProtogaLattice/Implementation/Machines/Cost/ProfileSequence.lean): Sequential composition and pairing of machines within profiles
* [RandomizedTime.lean](ProtogaLattice/Implementation/Machines/Cost/RandomizedTime.lean): Expected Turing-machine time on finite random tapes
* [TM2Trace.lean](ProtogaLattice/Implementation/Machines/Cost/TM2Trace.lean): Compositional `StateTransition.EvalsToInTime` trace helpers for `FinTM2`

`ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/`

* [BytePlanes.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/BytePlanes.lean): Translating finite-alphabet TM2 instructions to the oracle driver's byte stacks
* [Cutoff.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Cutoff.lean): Finite cutoffs for every profile-admitted attacker on the deployed seed distribution
* [Driver.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Driver.lean): An oracle driver for the complete execution of a seeded machine
* [IdealMatrix.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/IdealMatrix.lean): Ideal matrix success for a seeded driver that makes no oracle queries
* [Input.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Input.lean): Loading a public seed and random bits into the simulated attacker's input stack
* [Output.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Output.lean): Exporting a simulated machine's output bits from a distinguishing byte plane
* [Profile.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Attacker/Profile.lean): Seeded Module-SIS reduction for every profile-admitted machine

`ProtogaLattice/Implementation/Machines/Security/Oracle/Keys/`

* [IdealKeySampler.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Keys/IdealKeySampler.lean): Ideal-word padding bound for DR-011
* [KeyOracleSimulator.lean](ProtogaLattice/Implementation/Machines/Security/Oracle/Keys/KeyOracleSimulator.lean): Answering DR-011 programmed word queries from a supplied matrix

`ProtogaLattice/Implementation/Machines/Security/StateHash/`

* [Machine.lean](ProtogaLattice/Implementation/Machines/Security/StateHash/Machine.lean): Computing both fixed DR-008 hashes from canonical little-endian field bytes

`ProtogaLattice/Implementation/Machines/Tapes/`

* [ConstantOutput.lean](ProtogaLattice/Implementation/Machines/Tapes/ConstantOutput.lean): Finite-control and transition costs of a constant binary output
* [FanoutCost.lean](ProtogaLattice/Implementation/Machines/Tapes/FanoutCost.lean): Expected cost of two computations on the same tape
* [FramedEqual.lean](ProtogaLattice/Implementation/Machines/Tapes/FramedEqual.lean): Comparing two framed bit strings on a finite machine
* [PhysicalTapeFanout.lean](ProtogaLattice/Implementation/Machines/Tapes/PhysicalTapeFanout.lean): Running two machines on one tape and framing their outputs
* [PhysicalTapeLoop.lean](ProtogaLattice/Implementation/Machines/Tapes/PhysicalTapeLoop.lean): Repeating a bit-tape subroutine until its output tag signals completion
* [PhysicalTapeSequence.lean](ProtogaLattice/Implementation/Machines/Tapes/PhysicalTapeSequence.lean): Running a second machine on the first output
* [TapeTable.lean](ProtogaLattice/Implementation/Machines/Tapes/TapeTable.lean): A bounded table over binary inputs and fixed-width random tapes

`ProtogaLattice/Implementation/Nebula/Circuit/`

* [Basic.lean](ProtogaLattice/Implementation/Nebula/Circuit/Basic.lean): The memory circuit's field, sponge and constraint language
* [BlockCells.lean](ProtogaLattice/Implementation/Nebula/Circuit/BlockCells.lean): The cells of a block
* [BlockProgram.lean](ProtogaLattice/Implementation/Nebula/Circuit/BlockProgram.lean): The memory blocks' word expressions and their checks' lemmas
* [CellJoin.lean](ProtogaLattice/Implementation/Nebula/Circuit/CellJoin.lean): Cells joined to a block, and copies of an application's cells
* [Compile.lean](ProtogaLattice/Implementation/Nebula/Circuit/Compile.lean): The memory rows on rows `a · b + s⁷ = c`
* [FactorWords.lean](ProtogaLattice/Implementation/Nebula/Circuit/FactorWords.lean): The auxiliary words of a memory step
* [Field.lean](ProtogaLattice/Implementation/Nebula/Circuit/Field.lean): The memory fingerprint bound at v1's field
* [FirstPlan.lean](ProtogaLattice/Implementation/Nebula/Circuit/FirstPlan.lean): The first test geometry and its program
* [FixedColumn.lean](ProtogaLattice/Implementation/Nebula/Circuit/FixedColumn.lean): Pinning an application column to a constant
* [Framing.lean](ProtogaLattice/Implementation/Nebula/Circuit/Framing.lean): The memory phase's Poseidon2 framing
* [FreeApp.lean](ProtogaLattice/Implementation/Nebula/Circuit/FreeApp.lean): The application with no rows
* [HashChecks.lean](ProtogaLattice/Implementation/Nebula/Circuit/HashChecks.lean): The memory circuit's hash checks
* [Joint.lean](ProtogaLattice/Implementation/Nebula/Circuit/Joint.lean): Joint application and memory state digest
* [JointBlock.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointBlock.lean): Compiled joint memory block
* [JointBundle.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointBundle.lean): A block of joint memory equations and authenticated openings
* [JointColumns.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointColumns.lean): Encoding the joint witness prefix
* [JointDigest.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointDigest.lean): Domain-separated opening checks for the joint state
* [JointEncoding.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointEncoding.lean): From a joint memory step to circuit inputs
* [JointImage.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointImage.lean): Joint memory rows and exact routing
* [JointInputs.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointInputs.lean): Application inputs and memory columns
* [JointLayout.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointLayout.lean): Witness layout of the DR-038 routing network
* [JointMask.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointMask.lean): Live outputs of a Waksman merge
* [JointOperations.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointOperations.lean): Ordered ports and packed records
* [JointPrune.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointPrune.lean): Joint routing with discarded terminal ROM outputs
* [JointRom.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointRom.lean): Compiling a fixed ROM into the joint witness layout
* [JointRouting.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointRouting.lean): Circuit equations for recursive Waksman routing
* [JointSlots.lean](ProtogaLattice/Implementation/Nebula/Circuit/JointSlots.lean): Joint memory slot equations
* [Machine.lean](ProtogaLattice/Implementation/Nebula/Circuit/Machine.lean): A two-word machine as a memory application
* [MachineApp.lean](ProtogaLattice/Implementation/Nebula/Circuit/MachineApp.lean): The two-word machine as a port application
* [MemorySize.lean](ProtogaLattice/Implementation/Nebula/Circuit/MemorySize.lean): The memory block's size
* [PaddingZero.lean](ProtogaLattice/Implementation/Nebula/Circuit/PaddingZero.lean): Row O7: the padding rows of an inactive slot
* [PortApp.lean](ProtogaLattice/Implementation/Nebula/Circuit/PortApp.lean): A memory application's rows and what they must mean
* [RowExprs.lean](ProtogaLattice/Implementation/Nebula/Circuit/RowExprs.lean): The symbolic step witness over the witness words
* [RowList.lean](ProtogaLattice/Implementation/Nebula/Circuit/RowList.lean): The memory application's polynomial rows
* [RowMeaning.lean](ProtogaLattice/Implementation/Nebula/Circuit/RowMeaning.lean): What the polynomial rows of a memory step mean
* [SpongeCircuit.lean](ProtogaLattice/Implementation/Nebula/Circuit/SpongeCircuit.lean): The memory transcript as a formal circuit
* [StepDecode.lean](ProtogaLattice/Implementation/Nebula/Circuit/StepDecode.lean): Decoding a step's field bits into the model's records
* [StepRefinement.lean](ProtogaLattice/Implementation/Nebula/Circuit/StepRefinement.lean): The refinement of one memory step's rows to the model
* [StepRows.lean](ProtogaLattice/Implementation/Nebula/Circuit/StepRows.lean): One memory step's witness and the field equations its rows check
* [WitnessEncoding.lean](ProtogaLattice/Implementation/Nebula/Circuit/WitnessEncoding.lean): The word vector of a memory step witness
* [WitnessWords.lean](ProtogaLattice/Implementation/Nebula/Circuit/WitnessWords.lean): The word layout of one memory step's witness

`ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/`

* [Block.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Block.lean): The whole-run step as a block of rows, for `n` chained steps
* [BlockComplete.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/BlockComplete.lean): Completeness of the whole-run block
* [Claim.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Claim.lean): DR-037's claim check on a step run and its one-step close
* [Close.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Close.lean): The whole-run close as a block of rows
* [CloseComplete.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/CloseComplete.lean): The honest close witness
* [CloseRun.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/CloseRun.lean): The whole run on v1's IVC and its close
* [CloseSize.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/CloseSize.lean): The whole-run close's size
* [FirstPlan.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/FirstPlan.lean): The whole-run block on the first test plan
* [Joined.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Joined.lean): The whole-run block joined to `n` copies of an application's cells
* [Next.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Next.lean): The next state's forms of the whole-run blocks
* [Rows.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Rows.lean): The whole-run step's rows, its relation and what its rows mean
* [Size.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Size.lean): The whole-run block's size
* [Spans.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Spans.lean): The spans of the whole-run step and close blocks
* [Step.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Step.lean): One whole-run step's rows refine `WholeRun.step`
* [Words.lean](ProtogaLattice/Implementation/Nebula/Circuit/WholeRun/Words.lean): The whole-run step's words and its 23-word carry

`ProtogaLattice/Implementation/Transcript/`

* [HashTree.lean](ProtogaLattice/Implementation/Transcript/HashTree.lean): The hash tree's tags on DR-008's sponge over `F_q`

`ProtogaLattice/Implementation/Transcript/Encoding/`

* [Bytes.lean](ProtogaLattice/Implementation/Transcript/Encoding/Bytes.lean): Byte interfaces of the executable ring: codecs and challenges from field elements

`ProtogaLattice/Implementation/Transcript/FiatShamir/`

* [Duplex.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/Duplex.lean): DR-008's duplex sponge over `F_q`, executable
* [Rounds.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/Rounds.lean): The step's hashes and sum-check rounds in the transcript
* [Seeded.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/Seeded.lean): DR-011's setup: `pgl/pp` binds the seed and the CCS
* [StepParts.lean](ProtogaLattice/Implementation/Transcript/FiatShamir/StepParts.lean): The non-interactive step's parts that do not depend on its claims

`ProtogaLattice/Implementation/Transcript/Hash/`

* [Keccak.lean](ProtogaLattice/Implementation/Transcript/Hash/Keccak.lean): SHAKE128 and SHAKE256 (FIPS 202), executable
* [Poseidon2.lean](ProtogaLattice/Implementation/Transcript/Hash/Poseidon2.lean): Poseidon2 over a prime field, executable
* [Poseidon2Fast.lean](ProtogaLattice/Implementation/Transcript/Hash/Poseidon2Fast.lean): Poseidon2 over `2^64 − 59` on machine words
* [Poseidon2Rounds.lean](ProtogaLattice/Implementation/Transcript/Hash/Poseidon2Rounds.lean): Poseidon2's rounds over any scalar action, and the run that records each S-box's input

`ProtogaLattice/Implementation/Transcript/Keccak/Machine/`

* [ByteMachine.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/ByteMachine.lean): Finite byte-register programs for the DR-011 Keccak permutation
* [Chi.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/Chi.lean): The nonlinear layer of the DR-011 SHAKE128 permutation
* [KeyPadding.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/KeyPadding.lean): Absorbing the single SHAKE128 input block in DR-011
* [PermutationMachine.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/PermutationMachine.lean): Finite byte machine for the SHAKE128 permutation
* [Rotation.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/Rotation.lean): Rotating a Keccak lane with eight byte registers (FIPS 202 Algorithms 1–2)
* [RoundMachine.lean](ProtogaLattice/Implementation/Transcript/Keccak/Machine/RoundMachine.lean): Byte machine for Keccak-f[1600] rounds

`ProtogaLattice/Proofs/Accumulation/Hash/`

* [Agreement.lean](ProtogaLattice/Proofs/Accumulation/Hash/Agreement.lean): Mutual correlated agreement for the accumulation step's fold
* [AgreementInstance.lean](ProtogaLattice/Proofs/Accumulation/Hash/AgreementInstance.lean): The v1 agreement hypothesis for the accumulation relation's code
* [BaseWord.lean](ProtogaLattice/Proofs/Accumulation/Hash/BaseWord.lean): The base-word lemma on the cube
* [BundleRounds.lean](ProtogaLattice/Proofs/Accumulation/Hash/BundleRounds.lean): The true rounds of a bundled system's sum
* [CCS.lean](ProtogaLattice/Proofs/Accumulation/Hash/CCS.lean): A CCS holds exactly when its system of polynomial equations does
* [CloseConsistency.lean](ProtogaLattice/Proofs/Accumulation/Hash/CloseConsistency.lean): The claims on an accumulator as one linear form in its coefficients and one opening of its message
* [CloseConsistencyV1.lean](ProtogaLattice/Proofs/Accumulation/Hash/CloseConsistencyV1.lean): The check on the two tables at v1
* [Code.lean](ProtogaLattice/Proofs/Accumulation/Hash/Code.lean): Reading a code on the cube keeps its words and its distance
* [Decider.lean](ProtogaLattice/Proofs/Accumulation/Hash/Decider.lean): The decider accepts exactly the accumulation relation
* [Degree.lean](ProtogaLattice/Proofs/Accumulation/Hash/Degree.lean): The degree of a CCS's system of polynomial equations
* [EncodeWeights.lean](ProtogaLattice/Proofs/Accumulation/Hash/EncodeWeights.lean): The claims on a codeword as linear forms in its message
* [EquationSystem.lean](ProtogaLattice/Proofs/Accumulation/Hash/EquationSystem.lean): Polynomial equation systems: the bundled form
* [Family.lean](ProtogaLattice/Proofs/Accumulation/Hash/Family.lean): Padded families of instances
* [Fields.lean](ProtogaLattice/Proofs/Accumulation/Hash/Fields.lean): The two-field accumulation relation and the base code
* [FirstRound.lean](ProtogaLattice/Proofs/Accumulation/Hash/FirstRound.lean): The true rounds of the first sum-check and their degree
* [Game.lean](ProtogaLattice/Proofs/Accumulation/Hash/Game.lean): The accumulation step's game: its bad sets, its verifier and its honest prover
* [Instance.lean](ProtogaLattice/Proofs/Accumulation/Hash/Instance.lean): The instantiated accumulation relation, unfolded
* [PartialFold.lean](ProtogaLattice/Proofs/Accumulation/Hash/PartialFold.lean): Partial folds: one challenge at a time
* [PartialSum.lean](ProtogaLattice/Proofs/Accumulation/Hash/PartialSum.lean): Partial sums over the cube and their round functions
* [PolyFn.lean](ProtogaLattice/Proofs/Accumulation/Hash/PolyFn.lean): Polynomial functions of bounded degree: closure and the root count
* [Prover.lean](ProtogaLattice/Proofs/Accumulation/Hash/Prover.lean): The honest prover of one accumulation step passes the decision
* [Relation.lean](ProtogaLattice/Proofs/Accumulation/Hash/Relation.lean): The accumulation relation: its claims and the claims that enter it
* [RoundSound.lean](ProtogaLattice/Proofs/Accumulation/Hash/RoundSound.lean): One round of each sum-check, without probability
* [SecondRound.lean](ProtogaLattice/Proofs/Accumulation/Hash/SecondRound.lean): The true rounds of the second sum-check and their degree
* [Step.lean](ProtogaLattice/Proofs/Accumulation/Hash/Step.lean): Completeness of the algebra of one accumulation step
* [SystematicConsistency.lean](ProtogaLattice/Proofs/Accumulation/Hash/SystematicConsistency.lean): A message and its interpolant's coefficients, tied at one random point
* [WeightStructure.lean](ProtogaLattice/Proofs/Accumulation/Hash/WeightStructure.lean): The structure of the weight tables: which of them a sum-check can replace
* [WeightTableCost.lean](ProtogaLattice/Proofs/Accumulation/Hash/WeightTableCost.lean): The verifier's cost of the weight tables, in multiplications

`ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/`

* [Bound.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Bound.lean): A chain of certificates is sound within the step's bound a certificate
* [Chain.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Chain.lean): The chain of certificates: the calls of its check, and extraction along it
* [Complete.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Complete.lean): Completeness of the chain of certificates
* [FirstFail.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/FirstFail.lean): One adversary for the first failing certificate: no factor in the number of certificates
* [Trace.lean](ProtogaLattice/Proofs/Accumulation/Hash/CertificateLog/Trace.lean): Repeating known queries changes neither the escapes nor the words read

`ProtogaLattice/Proofs/Accumulation/Hash/Compiled/`

* [Bridge.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Bridge.lean): A failure of the compiled step is a squeeze event of the run
* [Complete.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Complete.lean): Completeness of the compiled step
* [Count.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Count.lean): Counting the squeezed lists that decode to a bad draw
* [Event.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Event.lean): A stage's bad squeeze is a squeeze event of the run
* [Fixed.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Fixed.lean): The bad set of a squeeze is fixed when the squeeze is made
* [Link.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Link.lean): An accepted proof of the compiled step is a play of the step's game
* [OnSystem.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/OnSystem.lean): The compiled verifier reads the equation system through the dummy claim alone
* [Parse.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Parse.lean): The absorbed blocks name one stage of the compiled transcript
* [Path.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Path.lean): The path of the step's game that an accepting transcript follows
* [Play.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Play.lean): Playing the step's game against challenges that are functions of the messages
* [Prover.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Prover.lean): The compiled verifier accepts the honest prover's output
* [ProverQueries.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/ProverQueries.lean): The honest prover of the compiled step within a number of calls
* [QueryBound.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/QueryBound.lean): The compiled verifier's permutation calls
* [Relaxed.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Relaxed.lean): The relaxed decider of the compiled step
* [Sound.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Sound.lean): Knowledge soundness of the compiled step over one permutation
* [Stage.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Stage.lean): Stages of the compiled transcript: their operations
* [Target.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Target.lean): The game and the failure event of the compiled step
* [Transcript.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Transcript.lean): The compiled step's transcript: its calls and its squeezes
* [Verifier.lean](ProtogaLattice/Proofs/Accumulation/Hash/Compiled/Verifier.lean): The compiled verifier's run and its calls

`ProtogaLattice/Proofs/Accumulation/Hash/Proximity/`

* [V1.lean](ProtogaLattice/Proofs/Accumulation/Hash/Proximity/V1.lean): Mutual correlated agreement of the accumulation relation's code at v1, proved

`ProtogaLattice/Proofs/Accumulation/Hash/Sound/`

* [Bound.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Bound.lean): Knowledge soundness of one step of hash-based accumulation, as an interactive game
* [Extract.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Extract.lean): What the extractor of the accumulation step returns
* [FirstZeroCheck.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/FirstZeroCheck.lean): The zero-check of the first sum-check
* [Fresh.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Fresh.lean): The fresh instances' zero-check
* [Invariant.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Invariant.lean): The invariant of the first sum-check of hash-based accumulation
* [SecondZeroCheck.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/SecondZeroCheck.lean): The zero-check of the second sum-check
* [Shift.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/Shift.lean): The shift queries
* [ZeroCheck.lean](ProtogaLattice/Proofs/Accumulation/Hash/Sound/ZeroCheck.lean): A non-zero family folds to zero at few challenges

`ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/`

* [Coins.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Coins.lean): The spot check at positions that a verifier draws
* [CommittedRoot.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/CommittedRoot.lean): A prover that recomputed a commitment has fixed its root
* [Count.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Count.lean): The spot-check decider: one named input, its bad lists and its escape sets, counted
* [Event.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Event.lean): The spot-check decider: an accepted far message is a squeeze event
* [RootTouch.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/RootTouch.lean): One query fixes a root
* [Sound.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Sound.lean): Soundness of the spot-check decider over one permutation
* [Verifier.lean](ProtogaLattice/Proofs/Accumulation/Hash/SpotDecider/Verifier.lean): The spot-check decider: its run, its calls and its completeness

`ProtogaLattice/Proofs/CCS/Computation/`

* [Fresh.lean](ProtogaLattice/Proofs/CCS/Computation/Fresh.lean): An honest fresh witness is in the fresh relation
* [RowIntervals.lean](ProtogaLattice/Proofs/CCS/Computation/RowIntervals.lean): Verification of CCS rows in parallel intervals

`ProtogaLattice/Proofs/Circuits/Assembly/`

* [Bridge.lean](ProtogaLattice/Proofs/Circuits/Assembly/Bridge.lean): The bridge from a program's rows to v1's CCS
* [CellBound.lean](ProtogaLattice/Proofs/Circuits/Assembly/CellBound.lean): A compiled CCS's words from the terms of its rows
* [ChainApp.lean](ProtogaLattice/Proofs/Circuits/Assembly/ChainApp.lean): v1's reference application
* [ChainAppUnique.lean](ProtogaLattice/Proofs/Circuits/Assembly/ChainAppUnique.lean): The reference application has one witness a state

`ProtogaLattice/Proofs/Circuits/Gadgets/`

* [GadgetSize.lean](ProtogaLattice/Proofs/Circuits/Gadgets/GadgetSize.lean): The gadgets' sizes
* [KExpr.lean](ProtogaLattice/Proofs/Circuits/Gadgets/KExpr.lean): Formulas over `K` as circuits: values, assumptions and preconditions
* [Tower4.lean](ProtogaLattice/Proofs/Circuits/Gadgets/Tower4.lean): The gadgets of `K = F_{q^4}`: sizes and products in the field

`ProtogaLattice/Proofs/Circuits/Lane/`

* [Size.lean](ProtogaLattice/Proofs/Circuits/Lane/Size.lean): The step's verifier on the lane cube: its size

`ProtogaLattice/Proofs/Circuits/Rows/`

* [Claims.lean](ProtogaLattice/Proofs/Circuits/Rows/Claims.lean): The merged verifier's claims, tables and products over `E` and `R_q` as formal circuits

`ProtogaLattice/Proofs/Circuits/Stack/`

* [Claims.lean](ProtogaLattice/Proofs/Circuits/Stack/Claims.lean): DR-027's check of `λ⃗` as a formal circuit
* [Size.lean](ProtogaLattice/Proofs/Circuits/Stack/Size.lean): The sizes of DR-027's check of `λ⃗` and of the output's weights
* [VerifierSize.lean](ProtogaLattice/Proofs/Circuits/Stack/VerifierSize.lean): The sizes of the step's challenges and of its sponge's calls

`ProtogaLattice/Proofs/Compiler/`

* [Compatibility.lean](ProtogaLattice/Proofs/Compiler/Compatibility.lean): A single v1 encoding satisfying the circuit, partial-encoding and monotonicity requirements
* [Count.lean](ProtogaLattice/Proofs/Compiler/Count.lean): Reading binary record counts in the CCS structure tape
* [Forward.lean](ProtogaLattice/Proofs/Compiler/Forward.lean): Forward compiler bounds from the linear matrix and gate evaluator
* [Source.lean](ProtogaLattice/Proofs/Compiler/Source.lean): Inverting the source program encoding of HyperNova Definition 12
* [Validation.lean](ProtogaLattice/Proofs/Compiler/Validation.lean): Validating recovered source words and declared CCS dimensions (HyperNova Definition 12)

`ProtogaLattice/Proofs/Compiler/Assignment/`

* [Segments.lean](ProtogaLattice/Proofs/Compiler/Assignment/Segments.lean): Ordering the public state, initial wires, and evaluated wires on the assignment writer tape
* [Words.lean](ProtogaLattice/Proofs/Compiler/Assignment/Words.lean): Canonical assignment words from the evaluated wire table

`ProtogaLattice/Proofs/Compiler/Cells/`

* [Reader.lean](ProtogaLattice/Proofs/Compiler/Cells/Reader.lean): Reading a source word from a sparse CCS cell on a finite machine

`ProtogaLattice/Proofs/Compiler/Dimensions/`

* [Writer.lean](ProtogaLattice/Proofs/Compiler/Dimensions/Writer.lean): Writing the sparse CCS dimensions and term descriptions from the source program

`ProtogaLattice/Proofs/Compiler/Field/`

* [Bits.lean](ProtogaLattice/Proofs/Compiler/Field/Bits.lean): Canonical binary field words and their fixed-width little-endian bit representation
* [Codec.lean](ProtogaLattice/Proofs/Compiler/Field/Codec.lean): Finite machines between comma-terminated canonical field words and 64 circuit input bits
* [Machine.lean](ProtogaLattice/Proofs/Compiler/Field/Machine.lean): Finite machines for v1 field operations on two 64-bit inputs

`ProtogaLattice/Proofs/Compiler/Framing/`

* [MatrixFrame.lean](ProtogaLattice/Proofs/Compiler/Framing/MatrixFrame.lean): Prefixing a sparse matrix payload with its binary cell count
* [MatrixReader.lean](ProtogaLattice/Proofs/Compiler/Framing/MatrixReader.lean): Selecting the complete matrix-A source metadata on a finite byte-stack machine

`ProtogaLattice/Proofs/Compiler/Gates/`

* [ExtractGates.lean](ProtogaLattice/Proofs/Compiler/Gates/ExtractGates.lean): Extracting the gate stream from a serialized source program
* [Scan.lean](ProtogaLattice/Proofs/Compiler/Gates/Scan.lean): Checking wire references and all four outputs in a recovered source program

`ProtogaLattice/Proofs/Compiler/Lane/`

* [Block.lean](ProtogaLattice/Proofs/Compiler/Lane/Block.lean): Compiling straight-line arithmetic to a four-word v1 lane block
* [Constraints.lean](ProtogaLattice/Proofs/Compiler/Lane/Constraints.lean): Constraint counts, default instance, and proof size for the uniform lane

`ProtogaLattice/Proofs/Compiler/Metadata/`

* [Encoding.lean](ProtogaLattice/Proofs/Compiler/Metadata/Encoding.lean): Reading the metadata words from a complete CCS shape on a finite byte-stack machine
* [HeadedMetadata.lean](ProtogaLattice/Proofs/Compiler/Metadata/HeadedMetadata.lean): Returning the declared dimensions with the source words of a CCS shape
* [Writer.lean](ProtogaLattice/Proofs/Compiler/Metadata/Writer.lean): Serializing the metadata matrix in source order

`ProtogaLattice/Proofs/Compiler/Rows/`

* [ArithmeticRows.lean](ProtogaLattice/Proofs/Compiler/Rows/ArithmeticRows.lean): Sparse arithmetic rows for the two multiplicative factors and the empty fourth matrix
* [Sparse.lean](ProtogaLattice/Proofs/Compiler/Rows/Sparse.lean): Sparse output size of the HyperNova Definition 12 structure encoder

`ProtogaLattice/Proofs/Compiler/Rows/Linear/`

* [Relation.lean](ProtogaLattice/Proofs/Compiler/Rows/Linear/Relation.lean): Ordered sparse coefficients of linear gate and output rows
* [Writer.lean](ProtogaLattice/Proofs/Compiler/Rows/Linear/Writer.lean): Writing the complete sparse linear matrix from program bytes

`ProtogaLattice/Proofs/Compiler/Shape/`

* [Bytes.lean](ProtogaLattice/Proofs/Compiler/Shape/Bytes.lean): Decoding the complete CCS structure tape of HyperNova Definition 12

`ProtogaLattice/Proofs/Compiler/Structure/`

* [Writer.lean](ProtogaLattice/Proofs/Compiler/Structure/Writer.lean): Polynomial-time encoding of the complete sparse CCS structure

`ProtogaLattice/Proofs/Compiler/Trace/`

* [Input.lean](ProtogaLattice/Proofs/Compiler/Trace/Input.lean): Separating the source program from public and private inputs before trace encoding
* [Payload.lean](ProtogaLattice/Proofs/Compiler/Trace/Payload.lean): Recovering trace bytes from a decoded source, public words, and assignment words
* [Split.lean](ProtogaLattice/Proofs/Compiler/Trace/Split.lean): Locating the eight public and all assignment coordinates at the end of an encoded trace
* [Time.lean](ProtogaLattice/Proofs/Compiler/Trace/Time.lean): Polynomial-time trace decoding for the reversible v1 CCS compiler
* [Writer.lean](ProtogaLattice/Proofs/Compiler/Trace/Writer.lean): Assembling the shape, public instance and assignment in the forward trace encoder

`ProtogaLattice/Proofs/Compiler/Wires/`

* [Lookup.lean](ProtogaLattice/Proofs/Compiler/Wires/Lookup.lean): Indexed wire lookup on the canonical field-word tape

`ProtogaLattice/Proofs/Compiler/Writers/`

* [Primitives.lean](ProtogaLattice/Proofs/Compiler/Writers/Primitives.lean): Remaining forward machine bounds in HyperNova Definition 12

`ProtogaLattice/Proofs/Compression/Akita/Digits/`

* [Rounds.lean](ProtogaLattice/Proofs/Compression/Akita/Digits/Rounds.lean): The true quartic round for Akita's balanced base-eight leaf

`ProtogaLattice/Proofs/Compression/Akita/Extension/`

* [Discovery.lean](ProtogaLattice/Proofs/Compression/Akita/Extension/Discovery.lean): Count terminal input-output pairs first discovered in either direction
* [Permutation.lean](ProtogaLattice/Proofs/Compression/Akita/Extension/Permutation.lean): Native extension challenges on terminal rate and capacity histories
* [Sampler.lean](ProtogaLattice/Proofs/Compression/Akita/Extension/Sampler.lean): Four-word extension challenges after the work check

`ProtogaLattice/Proofs/Compression/Akita/Factorization/`

* [Combination.lean](ProtogaLattice/Proofs/Compression/Akita/Factorization/Combination.lean): Equality-factored sumcheck for a polynomial of multilinear tables
* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/Factorization/Soundness.lean): Soundness of the normalized equality-factored rounds

`ProtogaLattice/Proofs/Compression/Akita/Fold/`

* [ResponseNonce.lean](ProtogaLattice/Proofs/Compression/Akita/Fold/ResponseNonce.lean): Root fold-response and work nonce transport

`ProtogaLattice/Proofs/Compression/Akita/Frequency/`

* [Certificate.lean](ProtogaLattice/Proofs/Compression/Akita/Frequency/Certificate.lean): Integer certificates for the registered 64-coordinate Akita table
* [Product.lean](ProtogaLattice/Proofs/Compression/Akita/Frequency/Product.lean): Squared-norm bound from the terminal Akita frequency measurements

`ProtogaLattice/Proofs/Compression/Akita/Fresh/`

* [Coverage.lean](ProtogaLattice/Proofs/Compression/Akita/Fresh/Coverage.lean): Coverage of direct-fresh commitment parameters

`ProtogaLattice/Proofs/Compression/Akita/Integer/`

* [Frame.lean](ProtogaLattice/Proofs/Compression/Akita/Integer/Frame.lean): Integer frame bounds for the terminal Akita frequency check

`ProtogaLattice/Proofs/Compression/Akita/Matrix/`

* [DenseAlphabet.lean](ProtogaLattice/Proofs/Compression/Akita/Matrix/DenseAlphabet.lean): The terminal signed-support encoding is injective in the v1 ring
* [SparseGroup.lean](ProtogaLattice/Proofs/Compression/Akita/Matrix/SparseGroup.lean): The 129-bit signed sparse challenges of the pinned Akita root groups
* [SupportMass.lean](ProtogaLattice/Proofs/Compression/Akita/Matrix/SupportMass.lean): Coefficient-route expansion factor for the recursive Akita shells

`ProtogaLattice/Proofs/Compression/Akita/Openings/`

* [CandidateBounds.lean](ProtogaLattice/Proofs/Compression/Akita/Openings/CandidateBounds.lean): Coefficient bounds for the sparse recursive Akita sampler
* [FileNorm.lean](ProtogaLattice/Proofs/Compression/Akita/Openings/FileNorm.lean): False field norm targets for the six registered opening routes
* [FilteredEnergy.lean](ProtogaLattice/Proofs/Compression/Akita/Openings/FilteredEnergy.lean): Terminal energy bound from the frequency test on the decoded challenge

`ProtogaLattice/Proofs/Compression/Akita/Physical/`

* [BatchRoots.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/BatchRoots.lean): One-bit targets for the two terminal batching draws
* [DigitLayout.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/DigitLayout.lean): The physical response table and its linear weight in the cubic endpoint
* [Norm.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/Norm.lean): Integer interpretation of direct physical squared norms
* [NormTrace.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/NormTrace.lean): Restoration of a false physical norm on the parsed Akita transcript
* [StageTwo.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/StageTwo.lean): Binding the two fused openings to the Stage 2 witness table
* [Sumcheck.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/Sumcheck.lean): Soundness of the fused physical norm sumcheck
* [Terminal.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/Terminal.lean): False physical norms in the terminal verifier transcript
* [TwoStage.lean](ProtogaLattice/Proofs/Compression/Akita/Physical/TwoStage.lean): The sequential fused and cubic physical norm games

`ProtogaLattice/Proofs/Compression/Akita/Pool/`

* [Bytes.lean](ProtogaLattice/Proofs/Compression/Akita/Pool/Bytes.lean): Splitting a group message into fixed-width candidate codes

`ProtogaLattice/Proofs/Compression/Akita/Pool/Shared/`

* [Cost.lean](ProtogaLattice/Proofs/Compression/Akita/Pool/Shared/Cost.lean): Expected number of independent raw pool messages up to a retry cap
* [Table.lean](ProtogaLattice/Proofs/Compression/Akita/Pool/Shared/Table.lean): Exact conditioning for a shared Akita group message

`ProtogaLattice/Proofs/Compression/Akita/Query/`

* [Coverage.lean](ProtogaLattice/Proofs/Compression/Akita/Query/Coverage.lean): Coverage needed to charge a checked Akita root to adaptive uniform queries
* [MatchLimit.lean](ProtogaLattice/Proofs/Compression/Akita/Query/MatchLimit.lean): Exact matches against fixed Akita squeeze bytes
* [Transfer.lean](ProtogaLattice/Proofs/Compression/Akita/Query/Transfer.lean): One-step compressed-opening transfer with a coupled Akita query log

`ProtogaLattice/Proofs/Compression/Akita/Range/`

* [Completeness.lean](ProtogaLattice/Proofs/Compression/Akita/Range/Completeness.lean): Honest reports in the terminal integer norm game
* [Layers.lean](ProtogaLattice/Proofs/Compression/Akita/Range/Layers.lean): Sequential product and quartic games for terminal radix-64 digit checks

`ProtogaLattice/Proofs/Compression/Akita/Recursive/`

* [File.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/File.lean): The second signed response reached from a checked kind-15 file
* [Handoff.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/Handoff.lean): Second recursive fold with a singleton coefficient-packed opening

`ProtogaLattice/Proofs/Compression/Akita/Recursive/Matrix/`

* [Setup.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/Matrix/Setup.lean): Fixed public matrix for the level-one direct scan

`ProtogaLattice/Proofs/Compression/Akita/Recursive/Stages/`

* [StageOneVerifier.lean](ProtogaLattice/Proofs/Compression/Akita/Recursive/Stages/StageOneVerifier.lean): Accepted first-child digit-range checks and the uniform interstage challenge

`ProtogaLattice/Proofs/Compression/Akita/Registered/`

* [Join.lean](ProtogaLattice/Proofs/Compression/Akita/Registered/Join.lean): Join of six-row Akita registered verification, terminal break witnesses, and checkpoint transfer
* [Radius.lean](ProtogaLattice/Proofs/Compression/Akita/Registered/Radius.lean): Comparison under the registered Akita terminal collision radius

`ProtogaLattice/Proofs/Compression/Akita/Relation/`

* [Binding.lean](ProtogaLattice/Proofs/Compression/Akita/Relation/Binding.lean): Distinguishing the four public image rows of the Akita root
* [Claim.lean](ProtogaLattice/Proofs/Compression/Akita/Relation/Claim.lean): The scalar of the registered Akita root relation
* [Density.lean](ProtogaLattice/Proofs/Compression/Akita/Relation/Density.lean): Batching the coefficients and rows of the Akita ring relation

`ProtogaLattice/Proofs/Compression/Akita/Root/`

* [HistoryLoss.lean](ProtogaLattice/Proofs/Compression/Akita/Root/HistoryLoss.lean): False one-step histories after replaying Akita's root batch
* [OracleComparison.lean](ProtogaLattice/Proofs/Compression/Akita/Root/OracleComparison.lean): Comparing the deployed and uniform root squeeze on a cancellation event
* [PathLoss.lean](ProtogaLattice/Proofs/Compression/Akita/Root/PathLoss.lean): False histories through 64 steps with replayed Akita root weights
* [Payload.lean](ProtogaLattice/Proofs/Compression/Akita/Root/Payload.lean): The first proof message in Akita's standard v1 root fold

`ProtogaLattice/Proofs/Compression/Akita/Setup/`

* [PrefixBinding.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/PrefixBinding.lean): Ordinary root setup binding with the seed-derived prefix
* [PrefixTableStream.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/PrefixTableStream.lean): Uniqueness of the SHAKE-derived setup opening
* [QueryTable.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/QueryTable.lean): Boolean setup table for the ordinary Stage 3 query
* [ScheduleCapacity.lean](ProtogaLattice/Proofs/Compression/Akita/Setup/ScheduleCapacity.lean): Capacity of the six pinned key30 Akita rows for standard v1 kind-15 proofs

`ProtogaLattice/Proofs/Compression/Akita/StageOne/`

* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/StageOne/Soundness.lean): The digit table and the accepted root Stage 1 transcript

`ProtogaLattice/Proofs/Compression/Akita/StageThree/`

* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/StageThree/Soundness.lean): Soundness of the ordinary root setup product

`ProtogaLattice/Proofs/Compression/Akita/StageTwo/`

* [Soundness.lean](ProtogaLattice/Proofs/Compression/Akita/StageTwo/Soundness.lean): The witness behind the replayed Stage 2 range-image claim

`ProtogaLattice/Proofs/Compression/Akita/Tensor/`

* [Polynomial.lean](ProtogaLattice/Proofs/Compression/Akita/Tensor/Polynomial.lean): Individual degrees of the terminal source and extension factors

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Certificates/`

* [Receipts.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Certificates/Receipts.lean): Size of a complete terminal extraction certificate
* [Validation.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Certificates/Validation.lean): Checking evidence from terminal opening trees

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Checkpoint/`

* [Coverage.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Checkpoint/Coverage.lean): Coverage and capacity loss for the first query of an authenticated terminal input
* [Search.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Checkpoint/Search.lean): Rewinding the forward query selected by an adaptive run’s accepted output

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/`

* [Capture.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Capture.lean): Replaying the selected five forks to return their actual proof bytes and receipts
* [Columns.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Columns.lean): Matrix openings from the five coordinate forks of an accepted terminal suffix
* [Comparison.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Comparison.lean): Comparing terminal columns recovered at different scalar paths
* [Evidence.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Evidence.lean): Computing matrix and evaluation openings or concrete collision witnesses from the replayed suffixes
* [Fork.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Fork.lean): Five accepting coordinate alternatives for a prover submitting terminal suffix bytes
* [Loss.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Loss.lean): Loss for five terminal openings with separate reachable-capacity and digest collision terms
* [Openings.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Openings.lean): Terminal matrix and evaluation openings with concrete prefix-collision evidence
* [Search.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Files/Search.lean): Executable checkpoint replay and five-coordinate search on a prover's terminal suffix

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/`

* [Density.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/Density.lean): Terminal tensor extraction above the uniform density threshold
* [Experiment.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/Experiment.lean): Terminal source-block extraction from coordinate siblings
* [GroupDensity.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/GroupDensity.lean): Mixed terminal-tree extraction from accepting replies on a finite challenge grid
* [InverseCoverage.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Fork/InverseCoverage.lean): Selecting and rewinding an authenticated Akita terminal input in the ideal permutation game

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Handoff/`

* [SwitchBinding.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Handoff/SwitchBinding.lean): Binding the level-six terminal witness at the end of the ring switch

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Nonce/`

* [Pair.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Nonce/Pair.lean): Inverse-query loss for the accepted Akita terminal nonce pair
* [Support.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Nonce/Support.lean): Terminal challenge tuples reachable from a fixed transcript cursor

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Observation/`

* [Fork.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Observation/Fork.lean): Running a coordinate fork using the observed permutation as the only oracle

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/`

* [Binding.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Binding.lean): Binding the terminal Akita response under fixed fold challenges
* [Interpolation.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Interpolation.lean): Backward interpolation on a checked terminal scalar tree
* [Reference.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Reference.lean): Terminal opening loss against a fixed reference family
* [Uniform.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Openings/Uniform.lean): Counting false terminal openings under independent uniform scalar challenges

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Physical/`

* [Weight.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Physical/Weight.lean): Direct physical-L2 weights in the level-six cubic output

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/`

* [Grinding.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Grinding.lean): Nonce selection over a fixed set of fresh ideal permutation inputs
* [Oracle.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Oracle.lean): Checking the terminal challenge tuple through the same oracle as the prover
* [OrbitLoss.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/OrbitLoss.lean): Probability of losing capacity freshness at a terminal group
* [Replay.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Replay.lean): Terminal group reader parameterized by its permutation step
* [Uniform.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Uniform.lean): Terminal group distribution after the work test in the ideal permutation model
* [Window.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Pool/Window.lean): Keccak rate bytes consumed by the terminal pool after the work nonces

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Range/`

* [Power.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Range/Power.lean): Inverting the terminal Akita challenge in the v1 negacyclic ring
* [RangeTree.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Range/RangeTree.lean): Range checks for the terminal radix-64 digits

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/`

* [Columns.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Columns.lean): The terminal incoming opening from two scalar trees
* [Comparison.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Comparison.lean): Comparing terminal Akita source blocks on the coefficient route
* [Energy.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Energy.lean): Euclidean radius of a cleared terminal comparison
* [Packing.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/Packing.lean): Recovering the scalar evaluation from Akita’s packed terminal source blocks
* [SourceTable.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/SourceTable.lean): Terminal witness table from checked opening trees
* [WeightTable.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Relation/WeightTable.lean): Boolean table for the terminal relation matrix and trace weight

`ProtogaLattice/Proofs/Compression/Akita/Terminal/Transcript/`

* [Absorption.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Transcript/Absorption.lean): The position, E prefix and digest absorbed before the terminal permutation input
* [ChallengeBounds.lean](ProtogaLattice/Proofs/Compression/Akita/Terminal/Transcript/ChallengeBounds.lean): Unit differences for distinct terminal challenges decoded from the Akita transcript

`ProtogaLattice/Proofs/Compression/Akita/Transcript/`

* [AbsorbedWords.lean](ProtogaLattice/Proofs/Compression/Akita/Transcript/AbsorbedWords.lean): Binding a word sequence overwritten into the native terminal Keccak cursor

`ProtogaLattice/Proofs/Compression/Algebra/`

* [Batch.lean](ProtogaLattice/Proofs/Compression/Algebra/Batch.lean): The batch of the ring equations and of the public input of the claims
* [Point.lean](ProtogaLattice/Proofs/Compression/Algebra/Point.lean): The two points of the key polynomial
* [Ring.lean](ProtogaLattice/Proofs/Compression/Algebra/Ring.lean): Ring equations of `R[X]/(X^D + 1)` read at a point

`ProtogaLattice/Proofs/Compression/Argument/`

* [Rounds.lean](ProtogaLattice/Proofs/Compression/Argument/Rounds.lean): Sum-checks on the decoded kind-15 argument

`ProtogaLattice/Proofs/Compression/Commit/`

* [Ajtai.lean](ProtogaLattice/Proofs/Compression/Commit/Ajtai.lean): The commitment of the committed game as a function, and binding with the norm bound
* [AlignedLift.lean](ProtogaLattice/Proofs/Compression/Commit/AlignedLift.lean): The lift, split: the path across a map of the trees, and the order of extraction
* [Checkpoints.lean](ProtogaLattice/Proofs/Compression/Commit/Checkpoints.lean): A protocol with a bounded number of later commitments, and what explains an accepted path
* [CodableProtocol.lean](ProtogaLattice/Proofs/Compression/Commit/CodableProtocol.lean): When the committed game of a protocol has a codec
* [Composition.lean](ProtogaLattice/Proofs/Compression/Commit/Composition.lean): From the table game to the final verifier: the lift and the composition
* [Embed.lean](ProtogaLattice/Proofs/Compression/Commit/Embed.lean): A prover of one game as a prover of another, along a map of the trees
* [Extraction.lean](ProtogaLattice/Proofs/Compression/Commit/Extraction.lean): The assumption on the opening argument: one named rewinding strategy, with the kernel term
* [FinalVerifier.lean](ProtogaLattice/Proofs/Compression/Commit/FinalVerifier.lean): The final verifier of a committed protocol, and its Fiat-Shamir step
* [PublicGame.lean](ProtogaLattice/Proofs/Compression/Commit/PublicGame.lean): Games with public messages over hidden tables, as committed protocols
* [PublicGameEmb.lean](ProtogaLattice/Proofs/Compression/Commit/PublicGameEmb.lean): The committed protocol of a game with public messages, mapped into the game
* [PublicGameReads.lean](ProtogaLattice/Proofs/Compression/Commit/PublicGameReads.lean): The committed protocol of a game with public messages: its messages are its tables
* [Rejecting.lean](ProtogaLattice/Proofs/Compression/Commit/Rejecting.lean): A committed game that accepts nothing: the four statements hold at errors 0
* [Rewind.lean](ProtogaLattice/Proofs/Compression/Commit/Rewind.lean): Rewinding access to a state-restoration prover
* [TableReader.lean](ProtogaLattice/Proofs/Compression/Commit/TableReader.lean): An opening argument that reads the tables off the commitments
* [TwoCheckpoint.lean](ProtogaLattice/Proofs/Compression/Commit/TwoCheckpoint.lean): The opening argument with a second commitment after the first coins: an extension, assumed

`ProtogaLattice/Proofs/Compression/Files/`

* [Budget.lean](ProtogaLattice/Proofs/Compression/Files/Budget.lean): Output budgets for registered kind-15 files
* [History.lean](ProtogaLattice/Proofs/Compression/Files/History.lean): Reverse extraction for a registered compressed v1 run

`ProtogaLattice/Proofs/Compression/Fresh/Direct/`

* [AccRegisterBatch.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/AccRegisterBatch.lean): The batch of a register with a first table: a member of linear claims
* [Assignment.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Assignment.lean): Direct-assignment fresh-only compression under a fixed witness
* [CompactCompression.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactCompression.lean): Compression and extraction for compact folding histories
* [CompactDirect.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactDirect.lean): Direct one-step witnesses bound to the compact public state
* [CompactLane.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactLane.lean): Recursive verification and history extraction with the compact accumulator
* [CompactRegistered.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CompactRegistered.lean): Registered whole-run direct proofs with the compact circuit
* [Complete.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Complete.lean): Completeness of the direct fresh game as a game
* [Composition.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Composition.lean): Joint extraction from batched direct-assignment sum-checks
* [CubeCells.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubeCells.lean): Cube cells: a table that holds the cubes of a table that clears a batch
* [CubeLayout.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubeLayout.lean): A sparse layout of cube cells
* [CubeRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubeRows.lean): Cube cells: rows of degree three for a batch whose rows hold a seventh power
* [CubedAccRegister.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubedAccRegister.lean): The batch of the register with a first table, with cubes of both kinds of value
* [CubedBundle.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubedBundle.lean): The bundled sum of a CCS with a table of cubes
* [CubedRegister.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/CubedRegister.lean): The batches of the register with cube members
* [EqTieRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/EqTieRows.lean): Tie rows: a committed table of `eq(τ, ·)` for a committed point `τ`
* [Joint.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/Joint.lean): Joint application and memory at the direct one-step checkpoint
* [PairMain.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/PairMain.lean): The scalar main sum-check on two committed tables
* [PairMasked.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/PairMasked.lean): The main sum-check on two committed tables with weights set to zero on cells of the first
* [PairPath.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/PairPath.lean): The main sum-check on two committed tables along a path, and weights over aligned blocks
* [RegisterBatch.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisterBatch.lean): The batch of a register: two shared lanes, a lane of rows and a clear check
* [RegisterCubeCells.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisterCubeCells.lean): The cube cells of the register's batch
* [RegisteredLanes.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisteredLanes.lean): Joint direct-assignment extraction for any number of registered lanes
* [RegisteredRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RegisteredRows.lean): Direct-assignment rows for any number of registered lanes
* [RunFrame.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/RunFrame.lean): The registered direct assignment of DR-037's six whole-run lanes
* [SeventhCount.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SeventhCount.lean): The rows of a compiled circuit with a seventh power
* [SharedClaim.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaim.lean): One sum-check for a direct batch and a side claim
* [SharedClaimComplete.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimComplete.lean): Completeness of the one sum-check for a direct batch and a side claim
* [SharedClaimEnds.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimEnds.lean): The shared sum-check's public result has a point of the table's length
* [SharedClaimPlan.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimPlan.lean): The honest prover's messages in the one sum-check for a direct batch and a side claim
* [SharedClaimPublic.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedClaimPublic.lean): The shared sum-check as a game with public messages
* [SharedLane.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedLane.lean): A shared lane: every slot of one CCS as one lane of the direct fresh game
* [SharedLaneForm.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedLaneForm.lean): The shared lane's forms: what the verifier evaluates
* [SharedTable.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SharedTable.lean): The shared sum-check reads its table below `2^w` alone
* [SolvedAffine.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedAffine.lean): Functions of the named values that are affine in some of them
* [SolvedClaim.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedClaim.lean): One sum-check for a direct batch and a side claim, with named values left out of the message
* [SolvedClaimEnds.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedClaimEnds.lean): The public result of the game on two committed tables has a point of the tables' length
* [SolvedClaimPublic.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedClaimPublic.lean): The sum-check in two phases with values left out, as a game with public messages
* [SolvedPath.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedPath.lean): The messages and the challenges of a path of the game that leaves values out
* [SolvedTable.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SolvedTable.lean): The game with values left out reads its tables below `2^w` alone
* [SplitClaim.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SplitClaim.lean): One sum-check for a direct batch and a side claim, with a shorter encoding past the side claim
* [SplitEqRounds.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SplitEqRounds.lean): A sum with two half tables has rounds of one degree more than its combination
* [SplitEqSums.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/SplitEqSums.lean): The sums that read a committed point through two tied trees
* [TieRowsLeaves.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/TieRowsLeaves.lean): The rows of a batch extended by tie members read no lane of a member without rows
* [TowerCubeRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/TowerCubeRows.lean): Cube rows over a quadratic extension, in the coordinates of the base field
* [TowerTieRows.lean](ProtogaLattice/Proofs/Compression/Fresh/Direct/TowerTieRows.lean): Tie rows over `E` for a tree of values of a quadratic extension

`ProtogaLattice/Proofs/Compression/Game/`

* [BitCode.lean](ProtogaLattice/Proofs/Compression/Game/BitCode.lean): Fixed-width bit codes of messages that may hold tables
* [CanonicalCodes.lean](ProtogaLattice/Proofs/Compression/Game/CanonicalCodes.lean): Canonical codes of a game's views and moves, from a code at each node
* [CodedSumCheck.lean](ProtogaLattice/Proofs/Compression/Game/CodedSumCheck.lean): A sum-check whose round messages are encoded
* [CoinRestorer.lean](ProtogaLattice/Proofs/Compression/Game/CoinRestorer.lean): A state-restoration prover with coins of its own
* [Completeness.lean](ProtogaLattice/Proofs/Compression/Game/Completeness.lean): Perfect completeness of finite public-coin verifier games
* [CompletenessError.lean](ProtogaLattice/Proofs/Compression/Game/CompletenessError.lean): Completeness of a public-coin game with an error
* [CoordinateClaim.lean](ProtogaLattice/Proofs/Compression/Game/CoordinateClaim.lean): An evaluation claim over an extension field on the coordinate tables over the base field
* [DrawRuns.lean](ProtogaLattice/Proofs/Compression/Game/DrawRuns.lean): Runs of draws in composed games
* [EnsureEnds.lean](ProtogaLattice/Proofs/Compression/Game/EnsureEnds.lean): What an accepted game says of the prover's messages
* [ExtraDraws.lean](ProtogaLattice/Proofs/Compression/Game/ExtraDraws.lean): The value of a game, and of its state-restoration experiment
* [FaithfulCodes.lean](ProtogaLattice/Proofs/Compression/Game/FaithfulCodes.lean): Codes that read every prover within a bound, and codes that leave results out
* [HonestReplay.lean](ProtogaLattice/Proofs/Compression/Game/HonestReplay.lean): An honest prover on a challenge table that names kept positions alone
* [HonestRestore.lean](ProtogaLattice/Proofs/Compression/Game/HonestRestore.lean): A prover that can ensure an end gives a run with legal positions
* [HonestRestoreWithin.lean](ProtogaLattice/Proofs/Compression/Game/HonestRestoreWithin.lean): The honest run with a stated number of restorations
* [NamedRestoration.lean](ProtogaLattice/Proofs/Compression/Game/NamedRestoration.lean): A state-restoration prover with its positions as data
* [OpeningKnowledge.lean](ProtogaLattice/Proofs/Compression/Game/OpeningKnowledge.lean): Transfer of event probabilities under opening knowledge
* [OracleExperiment.lean](ProtogaLattice/Proofs/Compression/Game/OracleExperiment.lean): A prover with an oracle against a public-coin game, over the oracle and the coins
* [Path.lean](ProtogaLattice/Proofs/Compression/Game/Path.lean): The paths of a game to its end
* [Plan.lean](ProtogaLattice/Proofs/Compression/Game/Plan.lean): A winning plan as an object, and the honest prover that plays it
* [Relabel.lean](ProtogaLattice/Proofs/Compression/Game/Relabel.lean): A prover with its messages relabelled
* [RestorationDrawBudget.lean](ProtogaLattice/Proofs/Compression/Game/RestorationDrawBudget.lean): Minimum oracle queries for an accepted restoration path
* [RestorerAfter.lean](ProtogaLattice/Proofs/Compression/Game/RestorerAfter.lean): One prover from a family of provers and a value that queries compute
* [RestorerAlong.lean](ProtogaLattice/Proofs/Compression/Game/RestorerAlong.lean): The machine that prints a prover prints the prover mapped along a map of the trees
* [RestorerKept.lean](ProtogaLattice/Proofs/Compression/Game/RestorerKept.lean): A prover that names only the positions that acceptance needs loses nothing
* [RestorerMachine.lean](ProtogaLattice/Proofs/Compression/Game/RestorerMachine.lean): A state-restoration prover that a machine within a profile prints
* [RestorerPull.lean](ProtogaLattice/Proofs/Compression/Game/RestorerPull.lean): A machine that prints the mapped family prints the family at the codes read through the map
* [SeededCoins.lean](ProtogaLattice/Proofs/Compression/Game/SeededCoins.lean): A seeded bound for a class of families of provers with coins
* [SizedProver.lean](ProtogaLattice/Proofs/Compression/Game/SizedProver.lean): Sized provers at the canonical codes
* [SubfieldSumCheck.lean](ProtogaLattice/Proofs/Compression/Game/SubfieldSumCheck.lean): A sum-check with challenges in a subfield
* [SumCheck.lean](ProtogaLattice/Proofs/Compression/Game/SumCheck.lean): A sum-check as a game

`ProtogaLattice/Proofs/Compression/Heterogeneous/`

* [Frame.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/Frame.lean): A frame of any number of lane circuits and their joint one-step evidence
* [FrameCreate.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/FrameCreate.lean): Akita transfer for a create proof on any lane frame
* [Fresh.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/Fresh.lean): Joint one-step extraction on heterogeneous lane circuits
* [RunCreate.lean](ProtogaLattice/Proofs/Compression/Heterogeneous/RunCreate.lean): DR-037's whole-run create: three memory runs on six lanes

`ProtogaLattice/Proofs/Compression/History/`

* [Joint.lean](ProtogaLattice/Proofs/Compression/History/Joint.lean): Registered joint statements for kind-15 proof files
* [JointBinding.lean](ProtogaLattice/Proofs/Compression/History/JointBinding.lean): DR-038. Comparing certified extractions at a fixed registered lane prefix
* [JointKnowledge.lean](ProtogaLattice/Proofs/Compression/History/JointKnowledge.lean): Joint extraction and soundness across the registered lanes
* [JointRegistration.lean](ProtogaLattice/Proofs/Compression/History/JointRegistration.lean): Registration of the DR-038 circuit at the compressed verifier
* [Loss.lean](ProtogaLattice/Proofs/Compression/History/Loss.lean): Certified evidence for a false registered history
* [Search.lean](ProtogaLattice/Proofs/Compression/History/Search.lean): Computing the real false-history event for a registered compressed verifier
* [Transfer.lean](ProtogaLattice/Proofs/Compression/History/Transfer.lean): Transferring multistep compressed history bounds to a reference verifier

`ProtogaLattice/Proofs/Compression/Lib/`

* [Combination.lean](ProtogaLattice/Proofs/Compression/Lib/Combination.lean): The round polynomials of a polynomial combination of tables
* [Cube.lean](ProtogaLattice/Proofs/Compression/Lib/Cube.lean): Sums over the Boolean cube and multilinear extensions
* [Density.lean](ProtogaLattice/Proofs/Compression/Lib/Density.lean): Densities of sets of challenges
* [FactoredRound.lean](ProtogaLattice/Proofs/Compression/Lib/FactoredRound.lean): Sum-check rounds with a known equality factor
* [LogUp.lean](ProtogaLattice/Proofs/Compression/Lib/LogUp.lean): The logUp lookup and its bad challenges
* [Roots.lean](ProtogaLattice/Proofs/Compression/Lib/Roots.lean): Roots of univariate polynomials
* [SumCheck.lean](ProtogaLattice/Proofs/Compression/Lib/SumCheck.lean): One sum-check round: its polynomial, its check and the true rounds

`ProtogaLattice/Proofs/Compression/Opening/`

* [ByteVerifier.lean](ProtogaLattice/Proofs/Compression/Opening/ByteVerifier.lean): The final verifier of the two-slot direct close on bytes, and its conditional bound
* [FinalProof.lean](ProtogaLattice/Proofs/Compression/Opening/FinalProof.lean): The bytes of the final proof of the two-slot direct close
* [IdealLeaves.lean](ProtogaLattice/Proofs/Compression/Opening/IdealLeaves.lean): A game that returns its own path, and the compiled verifier of a family of games of one shape
* [IdealPermutation.lean](ProtogaLattice/Proofs/Compression/Opening/IdealPermutation.lean): The outer transcript of the verifier with two transcripts over a uniform permutation
* [IdealPermutationAdvice.lean](ProtogaLattice/Proofs/Compression/Opening/IdealPermutationAdvice.lean): The ideal-permutation model: knowledge of the committed tables, and advice
* [IdealPermutationRow.lean](ProtogaLattice/Proofs/Compression/Opening/IdealPermutationRow.lean): The final verifier on bytes in the ideal-permutation model
* [Instance.lean](ProtogaLattice/Proofs/Compression/Opening/Instance.lean): The parameters of the final verifier from the opening verifier's objects
* [Keccak.lean](ProtogaLattice/Proofs/Compression/Opening/Keccak.lean): The opening verifier's transcript: Keccak in overwrite mode
* [StageOne.lean](ProtogaLattice/Proofs/Compression/Opening/StageOne.lean): The opening verifier's digit-range check (Stage 1) on decoded items and challenges
* [StageOneBound.lean](ProtogaLattice/Proofs/Compression/Opening/StageOneBound.lean): The bad challenges of a Stage 1 round
* [Stream.lean](ProtogaLattice/Proofs/Compression/Opening/Stream.lean): The byte format of an opening proof, for any schedule row
* [Transcripts.lean](ProtogaLattice/Proofs/Compression/Opening/Transcripts.lean): The Fiat-Shamir step of a verifier with two transcripts
* [Verifier.lean](ProtogaLattice/Proofs/Compression/Opening/Verifier.lean): The opening verifier as a list of steps: its game, its replay from bytes, and grinding

`ProtogaLattice/Proofs/Compression/Opening/Pinned/`

* [OneAccumulator.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/OneAccumulator.lean): The pinned opening row of the map with one table of `2^25` with one accumulator
* [OneBlock.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/OneBlock.lean): The pinned opening row of the map with one table of `2^26` with both accumulators
* [Rows.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/Rows.lean): The three pinned opening rows as values of `OpeningInstance.Row`
* [Runs.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/Runs.lean): The runs of draws of the committed game at a row whose opening starts with an item
* [Steps.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/Steps.lean): The words of a pinned opening row
* [TwoTables.lean](ProtogaLattice/Proofs/Compression/Opening/Pinned/TwoTables.lean): The pinned opening row of the map with two tables of `2^25`

`ProtogaLattice/Proofs/Compression/Transcript/`

* [QueryFloor.lean](ProtogaLattice/Proofs/Compression/Transcript/QueryFloor.lean): Draw counts on accepting compressed verifier paths
* [Statement.lean](ProtogaLattice/Proofs/Compression/Transcript/Statement.lean): Registered run words in the kind-15 transcript
* [Total.lean](ProtogaLattice/Proofs/Compression/Transcript/Total.lean): The kind-15 squeeze stream supplies every typed challenge

`ProtogaLattice/Proofs/Compression/Transfer/`

* [AdmittedTransfer.lean](ProtogaLattice/Proofs/Compression/Transfer/AdmittedTransfer.lean): Admitted strategies for compressed opening transfer (DR-028 §7)
* [OpeningTransfer.lean](ProtogaLattice/Proofs/Compression/Transfer/OpeningTransfer.lean): Transferring a verified run statement through coupled opening tapes (DR-028 §7)
* [SeededCheckpoint.lean](ProtogaLattice/Proofs/Compression/Transfer/SeededCheckpoint.lean): Checkpoint-coupling transfer and AkitaKnowledge discharge over key30 breaks
* [Support.lean](ProtogaLattice/Proofs/Compression/Transfer/Support.lean): Pointwise consequences of compressed opening transfer at a registered setup

`ProtogaLattice/Proofs/Compression/Transfer/OneStep/`

* [Loss.lean](ProtogaLattice/Proofs/Compression/Transfer/OneStep/Loss.lean): False histories for a one-step registered compressed run
* [Transfer.lean](ProtogaLattice/Proofs/Compression/Transfer/OneStep/Transfer.lean): Fixed-setup opening transfer for a one-step kind-15 run

`ProtogaLattice/Proofs/Compression/Transfer/Statement/`

* [Transfer.lean](ProtogaLattice/Proofs/Compression/Transfer/Statement/Transfer.lean): Fixed-statement transfer from the real acceptance and ideal recovery probabilities

`ProtogaLattice/Proofs/Compression/Verifier/`

* [Bad.lean](ProtogaLattice/Proofs/Compression/Verifier/Bad.lean): The bad sets of the verifier's draws and their densities
* [Bound.lean](ProtogaLattice/Proofs/Compression/Verifier/Bound.lean): The soundness bound of the verifier game
* [Complete.lean](ProtogaLattice/Proofs/Compression/Verifier/Complete.lean): Completeness of the verifier at the level of the claims
* [GameComplete.lean](ProtogaLattice/Proofs/Compression/Verifier/GameComplete.lean): Completeness of the compression verifier as a game
* [Run.lean](ProtogaLattice/Proofs/Compression/Verifier/Run.lean): The bound of one interactive run of the verifier game
* [Sound.lean](ProtogaLattice/Proofs/Compression/Verifier/Sound.lean): Soundness of the verifier game on the paths that avoid the bad sets
* [Sum.lean](ProtogaLattice/Proofs/Compression/Verifier/Sum.lean): The sum of the first sum-check against the claimed sum

`ProtogaLattice/Proofs/Cost/`

* [SeededWork.lean](ProtogaLattice/Proofs/Cost/SeededWork.lean): Least work at a requested success probability over a 32-byte setup seed
* [Update.lean](ProtogaLattice/Proofs/Cost/Update.lean): Affine time for a complete encoded v1 prefix update

`ProtogaLattice/Proofs/Cost/Update/`

* [Affine.lean](ProtogaLattice/Proofs/Cost/Update/Affine.lean): Composition of affine-time update machines
* [Circuit.lean](ProtogaLattice/Proofs/Cost/Update/Circuit.lean): Recovering the normalized CCS from an update coefficient table
* [Coefficient.lean](ProtogaLattice/Proofs/Cost/Update/Coefficient.lean): Affine evaluation of sparse coefficients on the original update request
* [Count.lean](ProtogaLattice/Proofs/Cost/Update/Count.lean): Affine parsing of counted application row records
* [Digest.lean](ProtogaLattice/Proofs/Cost/Update/Digest.lean): Recovering the original v1 parameter digest across column exponents
* [Snapshot.lean](ProtogaLattice/Proofs/Cost/Update/Snapshot.lean): Affine preprocessing of a complete clear-prefix update
* [Suffix.lean](ProtogaLattice/Proofs/Cost/Update/Suffix.lean): Affine extraction of the suffix after the application rows
* [Table.lean](ProtogaLattice/Proofs/Cost/Update/Table.lean): Fixed coordinate tables for the sparse row coefficients

`ProtogaLattice/Proofs/FPrime/`

* [Size.lean](ProtogaLattice/Proofs/FPrime/Size.lean): `F'` over the step on the lane cube: its size
* [Transition.lean](ProtogaLattice/Proofs/FPrime/Transition.lean): Soundness and completeness of the lane F′ circuit
* [V1.lean](ProtogaLattice/Proofs/FPrime/V1.lean): `F'` on the lane cube at v1

`ProtogaLattice/Proofs/FPrime/Stack/`

* [Size.lean](ProtogaLattice/Proofs/FPrime/Stack/Size.lean): The sizes of `F'`'s scalings, guard and state hash

`ProtogaLattice/Proofs/FPrime/TwoSlot/`

* [AccVerifierComplete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierComplete.lean): Completeness of the compiled verifier's circuit
* [AccVerifierMath.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierMath.lean): The decision's formulas are the specification's decision
* [AccVerifierRead.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierRead.lean): What an assignment names for the compiled verifier's circuit
* [AccVerifierSound.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierSound.lean): Soundness of the compiled verifier's circuit
* [AccVerifierTag.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/AccVerifierTag.lean): The compiled verifier's circuit with its capacity on forms
* [CloseLane.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/CloseLane.lean): Soundness and completeness of the closing lane of variant R
* [CloseLaneScheme.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/CloseLaneScheme.lean): The closing lane's predicates in the hashes of variant R
* [CloseLaneSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/CloseLaneSize.lean): The size of the closing lane of variant R
* [Complete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Complete.lean): Completeness of the two-slot step circuits for their layouts
* [RStepCert.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepCert.lean): The two kinds' updates fill their columns
* [RStepComplete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepComplete.lean): Completeness of the step circuits of variant R for their layouts
* [RStepExplicit.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepExplicit.lean): The step circuits of variant R are complete for layouts that are given the certificate
* [RStepFill.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepFill.lean): The prover's assignment of a step circuit of variant R
* [RStepGadgets.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepGadgets.lean): The meaning of the parts of variant R's step circuit
* [RStepIdealComplete.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepIdealComplete.lean): Completeness of the ideal step circuits of variant R for their layouts
* [RStepIdealSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepIdealSize.lean): The size of the ideal refresh update of variant R
* [RStepIdealSound.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepIdealSound.lean): Soundness of the ideal step circuits of variant R for their layouts
* [RStepPre.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepPre.lean): The precondition of variant R's step circuit
* [RStepRead.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepRead.lean): A layout of variant R reads back what it writes
* [RStepSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepSize.lean): The size of the step circuits of variant R
* [RStepSound.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RStepSound.lean): Soundness of the step circuits of variant R for their layouts
* [Ranged.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Ranged.lean): The step circuits' layouts read depths below `q`
* [RefreshSize.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/RefreshSize.lean): The refresh step circuit: its size
* [Size.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Size.lean): The two-slot step circuit: its size
* [Transition.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/Transition.lean): Soundness and completeness of the two-slot step circuit over a fold verifier
* [V1.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/V1.lean): The two-slot step circuits on a span layout, and the light one at v1
* [V1Gadgets.lean](ProtogaLattice/Proofs/FPrime/TwoSlot/V1Gadgets.lean): Both two-slot step circuits at v1, with the light and the refresh fold verifier

`ProtogaLattice/Proofs/Folding/Boot/`

* [Basis.lean](ProtogaLattice/Proofs/Folding/Boot/Basis.lean): PGL-Boot with the quotient part sent in a basis
* [Extract.lean](ProtogaLattice/Proofs/Folding/Boot/Extract.lean): PGL-Boot: extraction by rewinding, with MSIS binding and explicit bounds
* [Homog.lean](ProtogaLattice/Proofs/Folding/Boot/Homog.lean): PGL-Boot on the homogenized accumulator of DR-001
* [HomogExtract.lean](ProtogaLattice/Proofs/Folding/Boot/HomogExtract.lean): PGL-Boot on the homogenized accumulator: extraction by rewinding

`ProtogaLattice/Proofs/Folding/DigitReset/`

* [Decider.lean](ProtogaLattice/Proofs/Folding/DigitReset/Decider.lean): The executable lane decision before and after a checked refresh
* [Rebase.lean](ProtogaLattice/Proofs/Folding/DigitReset/Rebase.lean): Deriving and mixing the digit commitments and lane equations

`ProtogaLattice/Proofs/Folding/Lane/`

* [Bind.lean](ProtogaLattice/Proofs/Folding/Lane/Bind.lean): DR-030: the step on the lane cube by the binding route
* [Chain.lean](ProtogaLattice/Proofs/Folding/Lane/Chain.lean): DR-030: the run on the lane cube, extraction backwards over its folds
* [Count.lean](ProtogaLattice/Proofs/Folding/Lane/Count.lean): DR-030: the stacked front end on the lane cube, on fixed openings, counted
* [Layout.lean](ProtogaLattice/Proofs/Folding/Lane/Layout.lean): DR-030: the hybrid layout, a witness's lanes decoded into its columns
* [PairDensity.lean](ProtogaLattice/Proofs/Folding/Lane/PairDensity.lean): Density of collision witnesses after selecting a pair of accepting final challenges
* [Refresh.lean](ProtogaLattice/Proofs/Folding/Lane/Refresh.lean): The refresh front end on the lane cube, on fixed openings, counted
* [RefreshStep.lean](ProtogaLattice/Proofs/Folding/Lane/RefreshStep.lean): The refresh step on the lane cube: extraction from a star
* [RefreshTree.lean](ProtogaLattice/Proofs/Folding/Lane/RefreshTree.lean): The refresh front end on the lane cube: soundness on trees
* [TwoSlotChain.lean](ProtogaLattice/Proofs/Folding/Lane/TwoSlotChain.lean): The two-slot run on the lane cube: extraction backwards over light and refresh folds
* [TwoSlotChainHonest.lean](ProtogaLattice/Proofs/Folding/Lane/TwoSlotChainHonest.lean): The two-slot run on the lane cube: the honest prover's tree, accepted

`ProtogaLattice/Proofs/Folding/Lane/Extraction/`

* [FoldEvidence.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/FoldEvidence.lean): Explicit evidence-branch budgets for the v1 extraction games

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/`

* [Binding.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Binding.lean): The capped public-coin binding extractor on the seed-dependent v1 lane
* [BoundedInputs.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/BoundedInputs.lean): Maximum framed input and agreement on the original public-coin experiment
* [Candidate.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Candidate.lean): Computing one collision candidate from the cached rewind pair and one fresh transcript
* [CompactBound.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/CompactBound.lean): Table-free public-coin fold extractor bounds over the sequential scan
* [Cycle.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Cycle.lean): Rewinding the v1 final challenge in cyclic base-five order
* [Extraction.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Extraction.lean): Witness extraction using the original v1 public-coin interaction
* [Game.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Game.lean): The public-coin v1 lane extraction experiment
* [OutputWidth.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/OutputWidth.lean): Bit lengths of the canonical short extractor outputs
* [PathIndex.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/PathIndex.lean): Mixed-radix enumeration of the v1 public paths in transcript order
* [ReplayTime.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/ReplayTime.lean): Machine transitions for replaying the admitted prover on variable public paths
* [Sampling.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/Sampling.lean): Finite bit sampling of public-coin paths and rewind randomness
* [TapeSize.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/TapeSize.lean): Randomness required by the full private-tape representation of the v1 rewind
* [TranscriptReplay.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Interactive/TranscriptReplay.lean): Checking v1 public-coin paths and reading retry candidates through the admitted replay machine

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Machine/`

* [Cost.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Machine/Cost.lean): Resource-bounded extraction for the original single-function public-coin fold
* [Machine.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Machine/Machine.lean): A charged finite-control implementation of the short public-coin extractor

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/`

* [Blocks.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/Blocks.lean): Short private tapes for hitting dense sets of alternative v1 public paths
* [Density.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/Density.lean): A short-tape retry bound for collisions against the v1 extracted openings
* [Mean.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/Mean.lean): Expected retry probes on the original public paths
* [QueryCost.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Retry/QueryCost.lean): Expected query count for one v1 retry block on sampled private bits

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Scan/`

* [Time.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Scan/Time.lean): Per-input and mean transition bounds for the interactive extractor's prover calls
* [Trace.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Scan/Trace.lean): Ordered transcript queries of the sequential v1 scan

`ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/`

* [Extraction.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/Extraction.lean): Replaying the public-coin v1 fold with short private randomness
* [ExtractionBound.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/ExtractionBound.lean): Loss of the short-tape extractor in the original v1 experiment
* [QueryCost.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/QueryCost.lean): Candidate probes of the guarded short-tape v1 extractor
* [Scan.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/ShortTape/Scan.lean): Sequential transcript reads in the v1 extractor

`ProtogaLattice/Proofs/Folding/Lane/Extraction/Singleton/`

* [Cutoff.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Singleton/Cutoff.lean): Setup-specific wire length caps for singleton v1 fold claims
* [Extraction.lean](ProtogaLattice/Proofs/Folding/Lane/Extraction/Singleton/Extraction.lean): Pointwise extraction from fixed-setup A1 for admitted singleton claims

`ProtogaLattice/Proofs/Folding/Lane/Prover/`

* [Cost.lean](ProtogaLattice/Proofs/Folding/Lane/Prover/Cost.lean): The honest fold prover on its complete wire input and output

`ProtogaLattice/Proofs/Folding/Merged/`

* [Batch.lean](ProtogaLattice/Proofs/Folding/Merged/Batch.lean): DR-015: the accumulator's equation as a cube sum
* [Count.lean](ProtogaLattice/Proofs/Folding/Merged/Count.lean): DR-015's merged front end on fixed openings, counted
* [Extractor.lean](ProtogaLattice/Proofs/Folding/Merged/Extractor.lean): The binding route's extractor for a step whose accepted outputs are affine openings
* [Fold.lean](ProtogaLattice/Proofs/Folding/Merged/Fold.lean): DR-015: DR-001's fold at degree `1` on the claim rows at a point, with `σ`

`ProtogaLattice/Proofs/Folding/Merged/Computation/`

* [RangeBound.lean](ProtogaLattice/Proofs/Folding/Merged/Computation/RangeBound.lean): DR-015's merged sum-check: the coefficient rounds after round 0, in integers and lazy sums

`ProtogaLattice/Proofs/Folding/PGLFold/`

* [Cheat.lean](ProtogaLattice/Proofs/Folding/PGLFold/Cheat.lean): PGL-Fold with `y_0 ← 1`: the verifier's equation holds for every input (ERR-PGL-003)
* [Complete.lean](ProtogaLattice/Proofs/Folding/PGLFold/Complete.lean): PGL-Fold: the honest prover of Figure 2 and completeness
* [Extract.lean](ProtogaLattice/Proofs/Folding/PGLFold/Extract.lean): PGL-Fold: D.4's extraction of the commitments, with MSIS binding and explicit bounds
* [RewindShape.lean](ProtogaLattice/Proofs/Folding/PGLFold/RewindShape.lean): The rewinding bounds use no inverse
* [Seed.lean](ProtogaLattice/Proofs/Folding/PGLFold/Seed.lean): D.4's (α, δ) step: identifying the coefficients of `∑_i pow_i(β + α δ⃗) v_i`

`ProtogaLattice/Proofs/Folding/Range/`

* [Coeff.lean](ProtogaLattice/Proofs/Folding/Range/Coeff.lean): DR-003: Π_NC through the Neo embedding, as a folding range proof
* [Count.lean](ProtogaLattice/Proofs/Folding/Range/Count.lean): Π_NC's zero-sets on a fixed witness, counted
* [Embed.lean](ProtogaLattice/Proofs/Folding/Range/Embed.lean): DR-003: Π_NC's field claims as ring claims (the Neo embedding)
* [NC.lean](ProtogaLattice/Proofs/Folding/Range/NC.lean): Π_NC, the norm check of Neo/SuperNeo, as a reduction `Ξ_norm → Ξ_eval`
* [Nega.lean](ProtogaLattice/Proofs/Folding/Range/Nega.lean): DR-003's range proof over `ℤ_q[X]/(X^N + 1)`
* [Tree.lean](ProtogaLattice/Proofs/Folding/Range/Tree.lean): Π_NC on a tree of transcripts

`ProtogaLattice/Proofs/Folding/SlackFold/`

* [Count.lean](ProtogaLattice/Proofs/Folding/SlackFold/Count.lean): DR-001's fold at `k = 1` on a fixed opening: the `(δ, α)` step counted, and the binding break
* [Extract.lean](ProtogaLattice/Proofs/Folding/SlackFold/Extract.lean): DR-001 item 7: extraction by rewinding, with MSIS binding and explicit bounds
* [Tree.lean](ProtogaLattice/Proofs/Folding/SlackFold/Tree.lean): DR-001's fold: special soundness on trees of transcripts

`ProtogaLattice/Proofs/Folding/Stack/`

* [Bind.lean](ProtogaLattice/Proofs/Folding/Stack/Bind.lean): The stacked step by the binding route: the counting core and the extractor
* [Chain.lean](ProtogaLattice/Proofs/Folding/Stack/Chain.lean): The stacked step's run: extraction backwards over stacked folds
* [Count.lean](ProtogaLattice/Proofs/Folding/Stack/Count.lean): The stacked front end on fixed openings, counted
* [Reads.lean](ProtogaLattice/Proofs/Folding/Stack/Reads.lean): The stacked step's readings: the values the merged verifier reads, stacked into one claim

`ProtogaLattice/Proofs/Folding/TwoSlot/`

* [Bound.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Bound.lean): Cost of materializing the view and its equivalence to the recovered openings
* [Comparison.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Comparison.lean): Comparing the local reader with one reference answer per stage
* [Coverage.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Coverage.lean): Trace coverage for a two-slot prover: the open obligation and its limits
* [CoverageLoss.lean](ProtogaLattice/Proofs/Folding/TwoSlot/CoverageLoss.lean): The reverse walk's loss under trace coverage
* [Lane.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Lane.lean): Connection of the reader to the executable lane step
* [OpenedCoverage.lean](ProtogaLattice/Proofs/Folding/TwoSlot/OpenedCoverage.lean): Trace coverage for a verifier that checks the terminal slot witnesses
* [Predecessor.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Predecessor.lean): Light subtraction and weighted refresh recomposition
* [Products.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Products.lean): Fixed-width budget for v1 ring products and list traversal
* [Reference.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Reference.lean): One-fold reference distributions under HyperNova Assumption 1
* [Restore.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Restore.lean): Restoring the selected slot during a reverse walk and its read budget
* [ScheduleEnforced.lean](ProtogaLattice/Proofs/Folding/TwoSlot/ScheduleEnforced.lean): The two-slot scheme's verifier on frames enforces the deterministic schedule
* [SchedulePending.lean](ProtogaLattice/Proofs/Folding/TwoSlot/SchedulePending.lean): A refresh fold certifies exactly `cap + 1` pending instances
* [Uniform.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Uniform.lean): Uniform laws on finite tapes and their marginals
* [Walk.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Walk.lean): History reconstruction with a fixed view and local reader costs
* [Work.lean](ProtogaLattice/Proofs/Folding/TwoSlot/Work.lean): Structural work of the concrete reader at fixed key dimensions

`ProtogaLattice/Proofs/Folding/V1/`

* [BootRepair.lean](ProtogaLattice/Proofs/Folding/V1/BootRepair.lean): PGL-Boot with tight digits: reconstruction without rewinding
* [Chain.lean](ProtogaLattice/Proofs/Folding/V1/Chain.lean): Extraction backwards over a schedule
* [Gated.lean](ProtogaLattice/Proofs/Folding/V1/Gated.lean): Π_NC on the selector-gated constraint system
* [HonestChain.lean](ProtogaLattice/Proofs/Folding/V1/HonestChain.lean): The honest prover's tree over a schedule
* [Relaxed.lean](ProtogaLattice/Proofs/Folding/V1/Relaxed.lean): Extraction from relaxed outputs

`ProtogaLattice/Proofs/History/Checkpoint/`

* [Bytes.lean](ProtogaLattice/Proofs/History/Checkpoint/Bytes.lean): Recovering the proof and verifier inputs from a shared fold checkpoint
* [Game.lean](ProtogaLattice/Proofs/History/Checkpoint/Game.lean): Two independent continuations at a reached final fold request

`ProtogaLattice/Proofs/History/Checkpoint/Address/`

* [AbsorbedSite.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/AbsorbedSite.lean): First exposure after a scheduled absorb
* [FileSchedule.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/FileSchedule.lean): Recovering the v1 file checkpoint from its canonical scheduled sponge operations
* [Permutation.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/Permutation.lean): Fold transcript queries and public recomputation through one permutation interface
* [Support.lean](ProtogaLattice/Proofs/History/Checkpoint/Address/Support.lean): Stage-address support charged to the original verifier and prover log

`ProtogaLattice/Proofs/History/Checkpoint/Addresses/`

* [ChallengeSchedule.lean](ProtogaLattice/Proofs/History/Checkpoint/Addresses/ChallengeSchedule.lean): Byte-oracle execution and exact addresses of the v1 fold challenge schedule
* [Prefixes.lean](ProtogaLattice/Proofs/History/Checkpoint/Addresses/Prefixes.lean): Recovering every scheduled address from one fixed-file transcript
* [Resume.lean](ProtogaLattice/Proofs/History/Checkpoint/Addresses/Resume.lean): Saving an adaptive byte-oracle prover at its first read of a transcript address

`ProtogaLattice/Proofs/History/Checkpoint/Block/`

* [Alpha.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Alpha.lean): Separating fold residuals at two distinct outer challenges
* [Chosen.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Chosen.lean): Charging retries at the accepted file’s first final-block query
* [Chronology.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Chronology.lean): Backtracking the accepted file’s absorb operations before its first final block query
* [Coverage.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Coverage.lean): The shared block query in the returned file’s final read
* [Emulate.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Emulate.lean): Checking a retry report through the original permutation and its inverse
* [Exposure.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Exposure.lean): First exposure of the final permutation input selected by an accepted fold file
* [Family.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Family.lean): Retrying an accepting continuation at one fresh permutation input
* [Identities.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Identities.lean): Fold residual identities from a successful adaptive final-block retry
* [Leaf.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Leaf.lean): Interpolating the commitments of a file replayed at its first primitive checkpoint
* [Match.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Match.lean): Common absorbed blocks of two checked folds replayed from one primitive input
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Opening.lean): Opening evidence from a successful adaptive final-block retry
* [Prior.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Prior.lean): Earlier verifier challenges on an accepting final-block retry
* [Sampling.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Sampling.lean): Finite bit tapes for repeated final-block proposals
* [Site.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Site.lean): Acceptance and trace cleanliness at a replayed final-block site
* [Visit.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Visit.lean): Retry loss and work over uniform permutations consistent with one observed prefix
* [Visits.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Visits.lean): Accumulated retry loss and attempts along the original permutation run
* [Wide.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Wide.lean): Earlier challenges under full final-block replacement
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Work.lean): Counting primitive calls to locate and resume a returned fold file
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Block/Yield.lean): Recovery probability for the final block selected by the original checked submission

`ProtogaLattice/Proofs/History/Checkpoint/Deployed/`

* [Cutoff.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/Cutoff.lean): Loss from truncating a returned opening at the deployed permutation
* [DeployedMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/DeployedMass.lean): Reached-file recovery under the particular deployed permutation
* [DeployedWorld.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/DeployedWorld.lean): Replay of the accepted v1 verifier at its deployed Poseidon2 permutation
* [FixedRejection.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/FixedRejection.lean): Replay rejection for a fixed nonzero fresh commitment
* [ProposalLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Deployed/ProposalLoss.lean): Accepted replacement proposals at the deployed final checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Final/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Block.lean): The two final fold challenges share one permutation output
* [Entry.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Entry.lean): Adaptive final fold entries at every reachable accepted checkpoint
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Fork.lean): Accepted final-checkpoint pairs recovered from a prover run
* [Pin.lean](ProtogaLattice/Proofs/History/Checkpoint/Final/Pin.lean): A public final-reply check that preserves the original run and prevents a distinct accepting replay

`ProtogaLattice/Proofs/History/Checkpoint/Fold/`

* [Residual.lean](ProtogaLattice/Proofs/History/Checkpoint/Fold/Residual.lean): Ring residuals at a returned pair of final fold replies
* [Tree.lean](ProtogaLattice/Proofs/History/Checkpoint/Fold/Tree.lean): Sum-check trees with three checked final rows at each leaf

`ProtogaLattice/Proofs/History/Checkpoint/Limits/`

* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/History.lean): Iterating bounded updates through a reached sequence of folds
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Loss.lean): Cumulative reached-fold loss from the original producer budget
* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Path.lean): A bounded forward-oracle update at the next pending fold

`ProtogaLattice/Proofs/History/Checkpoint/Limits/Capped/`

* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Capped/History.lean): Replaying a reached history with an additive primitive-call cap at each fold
* [Stage.lean](ProtogaLattice/Proofs/History/Checkpoint/Limits/Capped/Stage.lean): Charging the actual output mismatch of a capped predecessor call

`ProtogaLattice/Proofs/History/Checkpoint/Lookup/`

* [Parser.lean](ProtogaLattice/Proofs/History/Checkpoint/Lookup/Parser.lean): Correctness and running time of the checkpoint transcript parser
* [Scan.lean](ProtogaLattice/Proofs/History/Checkpoint/Lookup/Scan.lean): Correctness and running time of the checkpoint address scan

`ProtogaLattice/Proofs/History/Checkpoint/Output/`

* [Binding.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/Binding.lean): Comparing the final public digests of seed-dependent clear proof files
* [Catalogue.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/Catalogue.lean): Bounding distinct output labels by a catalogue of encoded files
* [ConstantHistory.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/ConstantHistory.lean): The deployed replay loss for a constant clear claim at a fixed setup
* [CrossApplication.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/CrossApplication.lean): Shared final digests across applications with the same public-parameter domain tag
* [Mass.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/Mass.lean): False acceptance grouped by the final digest of the submitted clear file
* [SeedBinding.lean](ProtogaLattice/Proofs/History/Checkpoint/Output/SeedBinding.lean): Collision evidence for a clear file accepted at two distinct setup seeds

`ProtogaLattice/Proofs/History/Checkpoint/Physical/`

* [Cost.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Cost.lean): Expected initial alternate calls in the complete one-fold experiment
* [Fold.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Fold.lean): The predecessor extractor on one accepted fold in a physical permutation
* [Outcome.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Outcome.lean): Recovery probability split between original openings and checked wire reports
* [Packet.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Packet.lean): The pending fold packet submitted to the physical permutation experiment
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Pair.lean): Interpolating a predecessor candidate from a retained final-challenge pair
* [Report.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Report.lean): Finite checked break reports from the physical fold’s returned rows
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Physical/Yield.lean): One physical predecessor extraction from the original producer with shared lower retry tapes

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/`

* [FailedCandidate.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/FailedCandidate.lean): Invalid interpolated predecessors from capped pairs on the original permutation
* [HistoryBinding.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/HistoryBinding.lean): Capped history extraction charged to checked binding reports at every reached fold
* [HistoryLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/HistoryLoss.lean): The cumulative opening loss on the records reached under one shared permutation
* [HistoryReplay.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/HistoryReplay.lean): Replaying the original two-report extractor through a reached sequence of folds
* [KernelCheck.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/KernelCheck.lean): Checking replay evidence against the seeded v1 commitment matrix
* [KernelRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/KernelRetry.lean): First verified seeded-kernel evidence in independent path replays
* [OneFold.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/OneFold.lean): Recovering a predecessor from a checked submission under independent ideal tables
* [OpeningLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/OpeningLoss.lean): Failed predecessor openings under the seven pre-final ideal tables
* [Pending.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Pending.lean): Checking the pending fold and identifying a missed opening on the deployed stage packet
* [Predecessor.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Predecessor.lean): Predecessor recovery from a logged final pair and fresh raw-path replays
* [PredecessorRounds.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/PredecessorRounds.lean): Round-crossing losses for the actual initial rerun of a failed predecessor

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/Clear/`

* [FileProducer.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Clear/FileProducer.lean): Preserving the original oracle computation when decoding a clear proof submission
* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Clear/History.lean): Bounded replay starting at a clear claim chosen by the original oracle program

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/`

* [BaseEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/BaseEvidence.lean): Primitive evidence from the failed base assignment of a reached history
* [Binding.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Binding.lean): Checked binding-report loss for the reached, capped predecessor extractor
* [Budget.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Budget.lean): Query budgets after decoding and checking the next pending fold
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Pair.lean): A two-report opening for the pending file of an oracle-dependent history record
* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Reached/Path.lean): The forward-oracle record update along the reached history

`ProtogaLattice/Proofs/History/Checkpoint/Recovery/Rescued/`

* [Files.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Rescued/Files.lean): Seeded false-file reduction with a final retry on the reached base opening
* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Recovery/Rescued/History.lean): Last-fold retry on the reached prefix of the original clear claim

`ProtogaLattice/Proofs/History/Checkpoint/Reference/`

* [Buckets.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Buckets.lean): Charging reference misses once per distinct false-acceptance label
* [Checked.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Checked.lean): Testing collision evidence before falling back to capped history recovery
* [CountedScan.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/CountedScan.lean): Forward permutation calls through the first checked reference collision
* [EvidenceCost.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/EvidenceCost.lean): Permutation calls for checking seed-binding evidence
* [EvidenceEquality.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/EvidenceEquality.lean): Finite-machine comparison of reference evidence messages and four-word digests
* [Files.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Files.lean): False acceptance on a fresh seed for files with accepting reference seeds
* [ParameterHash.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/ParameterHash.lean): Hashing reference messages under the original setup's parameter tag
* [ParameterRequest.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/ParameterRequest.lean): Checking parameter-hash evidence from two physical key requests
* [Replay.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Replay.lean): Replay losses outside the catalogue of files with an accepting reference seed
* [Reporter.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Reporter.lean): Choosing the reference-seed or capped-replay reporter from the original output
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Retry.lean): Stopping at the first checked collision among independent reference seeds
* [Sampled.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Sampled.lean): Selecting a reference file by running the producer at an independent seed
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Reference/Work.lean): Forward permutation calls by the selected reference or replay reporter

`ProtogaLattice/Proofs/History/Checkpoint/Replay/`

* [ArgumentStateRecord.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ArgumentStateRecord.lean): Reading the state-hash record from kind-14 verifier arguments
* [ChainOrigin.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ChainOrigin.lean): First exposure of rooted duplex chain entries under two-sided queries
* [CollisionPrefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/CollisionPrefix.lean): Shorter kind-14 submissions from a reached accumulator collision
* [ComputeTrace.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ComputeTrace.lean): Physical queries recorded by a successful capped fold check
* [Cost.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost.lean): Original-file replay loss at the measured mean cache-miss count
* [DeciderLine.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/DeciderLine.lean): The final decider equation on equal-witness replay branches
* [DeployedReply.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/DeployedReply.lean): Deployed Poseidon2 reply at the fold checkpoint
* [EmbeddedSite.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/EmbeddedSite.lean): Embedded verifier rows selected at a shared final permutation input
* [FailedPrediction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FailedPrediction.lean): Predicting an unread final challenge on a reached predecessor row failure
* [FinalEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FinalEvidence.lean): Evidence from retries at the final and sumcheck challenges
* [FinalRowMatch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FinalRowMatch.lean): Matching reports at the selected final row
* [FirstSumcheck.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FirstSumcheck.lean): The first sumcheck discrepancy on replay
* [FixedAcceptance.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FixedAcceptance.lean): Predicting the final commitment equation from a permutation query prefix
* [FixedStall.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/FixedStall.lean): Checked replay of unchanged submissions in every permutation world
* [GammaLimit.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/GammaLimit.lean): Matching loss when the original experiment fixes gamma and the replay resamples it
* [GeneratedQueue.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/GeneratedQueue.lean): Size and generation cost of a retry queue with shared producer coins
* [GeneratedSearch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/GeneratedSearch.lean): Failure of the generated reference search at the original verified label
* [InnerPrefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/InnerPrefix.lean): Restarting checked extraction at the running-witness bound
* [JoinOffset.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/JoinOffset.lean): Commitment difference determined by two preset digest prefixes
* [JointOracle.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/JointOracle.lean): Joint verifier and retry accounting for a checkpoint fixed before the first path draw
* [Label.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Label.lean): Capped history replay loss within each false-acceptance label
* [MissCount.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/MissCount.lean): Charging exhausted retry batches against the submitted history length
* [OracleReplay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/OracleReplay.lean): Resuming adaptive byte-oracle provers before the first selected address
* [OriginalAnswer.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/OriginalAnswer.lean): Opening or digest collision for the original replayed fold file
* [PathFeed.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/PathFeed.lean): Realizing interactive fold paths with canonical field and ring encodings
* [PredecessorGate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/PredecessorGate.lean): The deployed child verification gate at a rejected predecessor
* [PrimitiveReports.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/PrimitiveReports.lean): Canonical primitive reports from the checked kind-14 history extractor
* [ProducerCall.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ProducerCall.lean): Executing the seeded producer from a public seed and shared private tape
* [QueueMaker.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/QueueMaker.lean): Building the retry queue from a shared private tape and a list of seeds
* [RareReplay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/RareReplay.lean): Frequency and exhaustion bounds for hard-to-replay first files
* [ReachedAccumulator.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ReachedAccumulator.lean): Accumulator collision reports reached from an accepted kind-14 history
* [RejectedBytes.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/RejectedBytes.lean): Failed-row prediction for the shorter kind-14 file emitted by a history restart
* [ReplayPrefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ReplayPrefix.lean): Transcript prefixes preserved by checkpoint replay
* [ReplaySupport.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ReplaySupport.lean): Preservation of the kind-14 live witness extent under checked replay
* [ResidualBuckets.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ResidualBuckets.lean): Cross-seed collision search on the false-file replay residual
* [Resume.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Resume.lean): Resuming the selected oracle occurrence from the original prover path
* [RowEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/RowEvidence.lean): Row evidence from the zero-fresh checkpoint scan
* [SelectionLaw.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/SelectionLaw.lean): Cost and loss of the checkpoint retry schedule
* [SharedDigest.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/SharedDigest.lean): Shared suffix of two recorded accumulator digest traces
* [ShiftedRate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ShiftedRate.lean): Raw-scan miss rates after resampling an initial checkpoint
* [StackedLine.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/StackedLine.lean): Row verification along the interpolated opening of a reached predecessor
* [Strategy.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Strategy.lean): A common strategy for transcripts that agree on shared prefixes
* [TableResume.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/TableResume.lean): Replaying a submitter under the byte oracle for a selected interactive path
* [VerifierCache.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/VerifierCache.lean): Coverage of the final transcript request in the verifier cache

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Adaptive/`

* [Row.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Adaptive/Row.lean): Comparing adaptive saved openings across two completions of one logged prefix
* [Stack.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Adaptive/Stack.lean): Adaptive returns at the original stacking query

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/`

* [AllRounds.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/AllRounds.lean): Collecting one physical alternate for each round of the same extraction
* [AlphaBlock.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/AlphaBlock.lean): Retrying the first challenge in the shared final permutation output
* [Distinct.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/Distinct.lean): Distinct final challenges from two retries of a saved continuation
* [ForkStage.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/ForkStage.lean): Byte-oracle retries with a verifier-specific address and challenge decoder
* [TrueRound.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/TrueRound.lean): False initial sums in the adaptive v1 lane verifier
* [TwoWorld.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Branches/TwoWorld.lean): Fold residual identities for two accepting permutation transcripts

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/`

* [Digest.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Digest.lean): Equal-commitment discrepancies reported by the capped byte verifier
* [Files.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Files.lean): Primitive evidence from checked retries over all folds of a kind-14 file
* [History.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/History.lean): Independent checked opening attempts through the original 64-stage replay
* [Seeded.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Seeded.lean): Checked history extraction from a seeded raw kind-14 submission
* [Stage.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Checked/Stage.lean): Checking both openings before advancing a reached history fold

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/`

* [BudgetFloor.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/BudgetFloor.lean): Limits of recursively applying the worst-case query and loss bounds
* [ReadWork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/ReadWork.lean): Expected byte-oracle cost of a checked fold and its resumed retries
* [ReplyWidth.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/ReplyWidth.lean): Observable reply lengths for deployed and ideal fold challenges
* [SelectedCharge.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/SelectedCharge.lean): Charging a measured event at the original accepted file’s selected block
* [StageCharge.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/StageCharge.lean): Charging a measured event at a selected block of the original accepted file
* [VerifierBudget.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/VerifierBudget.lean): Primitive-call budgets for the checked file transcript and guard
* [WordCredit.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Cost/WordCredit.lean): Counting final-block replacements that validate the original predecessor

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Deployed/`

* [Initial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Deployed/Initial.lean): A predecessor opening from the joint initial challenge test
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Deployed/Round.lean): A false lane sum must cross the recovered polynomial at a checked round

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/`

* [Prefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Prefix.lean): Which digest queries are fixed by a prefix of the producer log
* [Preset.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Preset.lean): Consecutive physical queries of the verifier-computed accumulator digest
* [Projection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Projection.lean): Four-word digest agreement on recorded accumulator traces
* [Timing.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Digest/Timing.lean): A fresh digest terminal when the first fold input is already exposed or queried

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/`

* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Experiment.lean): The sigma comparison for two runs of the adaptive four-leaf extractor
* [Extraction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Extraction.lean): Success and four-leaf invocation count for the original eight-leaf extraction experiment
* [Program.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Program.lean): Eight checked reports from the three finite retry tapes of the original run
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Rate.lean): Eight-leaf recovery over the original run at the accepted file’s sigma input
* [Rows.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Eight/Rows.lean): Row annihilation or a checked binding failure across two four-leaf runs

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/`

* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/Experiment.lean): A callable four-leaf extractor for the original checked run and its returned file
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/Opening.lean): Fold residuals or a checked break from a successful four-leaf retry
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Four/Rate.lean): Probability and expected report calls for four branches of an adaptively chosen fold

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/`

* [Output.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/Output.lean): Resampling the entire permutation output at a fresh query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/Retry.lean): Finite-bit retries with a bad set selected by the alternative report
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Full/Trial.lean): Fixed-width output retries with a file-selected address and an alternative report test

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/`

* [Comparison.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Comparison.lean): Comparing an ideal gamma entry with its public duplex value
* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Experiment.lean): Adaptive gamma retries on the complete domain of accepted v1 statements
* [Fixed.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Fixed.lean): Coverage limit for fixed-hash fold files on one statement
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Fork.lean): Searching for a second checked submission at the original gamma address
* [Replay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Replay.lean): Gamma replay for a v1 fold file and its adaptive submitter
* [Run.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gamma/Run.lean): Retrying gamma from the original logged byte-oracle execution

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Gated/`

* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gated/Retry.lean): Finite stacking retries for a saved parent with a zero fresh commitment
* [Stacking.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Gated/Stacking.lean): Reading discrepancies on compatible stacking replays of a checked parent

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/`

* [AdaptiveReturn.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/AdaptiveReturn.lean): Retrying the initial address selected by the capped pair's original file
* [Average.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Average.lean): Averaging the six-block retry over every permutation consistent with the initial history
* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Block.lean): Physical joint initial challenge decoding and its shared statement prefix
* [Compare.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Compare.lean): Comparing a rerun at the resampled initial checkpoint with the original candidate
* [Evidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Evidence.lean): A joint initial challenge probe on the first physical squeeze input
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Fork.lean): The initial field challenge addresses and their raw byte replies
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Loss.lean): Incorrect initial sums in the joint ideal fold experiment
* [Match.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Match.lean): Bounding a returned pair at the retained initial address by checkable binding evidence
* [PrefixTransport.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/PrefixTransport.lean): Transport of rerun event probabilities through a file-selected initial prefix
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Rate.lean): Loss and alternate calls for the accepted file’s joint initial checkpoint
* [Resample.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Resample.lean): Resampling the six initial rate vectors conditional on a fresh capacity profile
* [Residual.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Residual.lean): Testing a fixed candidate from a capped replay at the original initial squeeze
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Retry.lean): Retry losses for the three initial field challenges on interpolated witnesses
* [ReturnDensity.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/ReturnDensity.lean): Return density of a capped pair at a fixed fresh initial checkpoint
* [ReturnWork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/ReturnWork.lean): Forward queries spent rerunning the capped pair at the selected initial address
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Round.lean): Sum-check discrepancies on a capped replay at the retained initial address
* [Selection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Selection.lean): Roots at the initial challenges selected by the original prover
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Trial.lean): Rewinding all three initial field challenges at the original statement
* [Uniform.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Uniform.lean): Decoding the joint initial challenges from six uniform rate vectors
* [Walk.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Walk.lean): The six physical permutation outputs for the initial alpha, beta and gamma draws
* [Words.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Initial/Words.lean): Ordered words and physical calls in the three initial squeezes

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Joined/`

* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Joined/Retry.lean): Retrying a checked zero-fresh report with the original commitment and digest prefixes
* [Row.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Joined/Row.lean): Transferring the checked witness row across an early accumulator digest join

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Block.lean): First exposure and matched prior data for the physical stacking challenge
* [Evidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Evidence.lean): Correct terminal readings or a binding failure on a filtered stacking retry
* [Extraction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Extraction.lean): Correct terminal readings from sixteen checked branches of the original producer
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Pair.lean): Detecting incorrect terminal readings from two successful eight-leaf runs
* [Poly.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Poly.lean): The single multilinear discrepancy selected by the alternate stack opening
* [Program.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Program.lean): Correct terminal readings on a returned sixteen-leaf stacking extraction
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Rate.lean): Recovery and child calls for the accepted file’s stacking challenge
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Trial.lean): Finite-bit lambda retries with the alternative report's comparison
* [Uniform.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Lambda/Uniform.lean): Distribution of the three extension-field elements read from a uniform block

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Nested/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Nested/Block.lean): Four checked reports from finite-bit retries at one final permutation block
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Nested/Pair.lean): Comparing candidates from the original final pair and an erased round retry

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/`

* [Challenge.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Challenge.lean): The final physical reply for a fixed submitted opening
* [Digest.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Digest.lean): Stability of the original submitted fold's digests across a replay
* [FirstRoot.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/FirstRoot.lean): The first sumcheck root on the original run
* [FoldTrace.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/FoldTrace.lean): Physical query order for the original kind-14 fold and decider
* [Initial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Initial.lean): The first sumcheck test of the original file under replayed digests
* [Owner.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Owner.lean): Locating the original final challenge in the producer’s own query trace
* [Predecessor.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Predecessor.lean): The original predecessor opening and its deployed accumulator digest report
* [Site.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Site.lean): Replaying the original producer at the final fold challenge
* [Stack.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Stack.lean): The physical stacking query and its fixed reading projection in the original submitted fold
* [Unread.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Unread.lean): A final challenge address unexposed at original submission
* [Verifier.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Original/Verifier.lean): Rechecking the original fold and public output state in one permutation world

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/`

* [Agreement.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Agreement.lean): Shared interpolated witnesses or a checked binding report from two capped pairs
* [Calls.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Calls.lean): Primitive calls for locating the original file and trying its alternate final challenges
* [Certificate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Certificate.lean): Binding evidence from two forward replays of one final challenge
* [Comparison.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Comparison.lean): Comparing interpolated predecessor candidates across two checked pairs
* [Fuel.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Fuel.lean): A hard query limit for composing the forward predecessor extractor
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Loss.lean): Charging missing nested round forks and counting their retry attempts
* [Mean.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Mean.lean): Average primitive calls of the cached two-row extractor, including dirty traces
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Opening.lean): Interpolating the predecessor opening from two forward-oracle reports
* [Oracle.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Oracle.lean): The finite-bit final challenge retry using a forward permutation oracle
* [Presence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Presence.lean): Probability of returning a pair before the extraction cutoff
* [Program.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Program.lean): Selecting and retrying the original checked file with forward permutation calls
* [Report.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Report.lean): Encoding a running-digest collision or a seeded kernel vector from two capped replays
* [Ring.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Ring.lean): The two affine ring equations checked by a capped pair
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Round.lean): Round discrepancies shared by two capped checkpoint pairs
* [Sum.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Sum.lean): Adaptive false sums for predecessor candidates from nested round and final retries
* [Terminal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Terminal.lean): Terminal reading discrepancies on the interpolated opening of a capped pair
* [TerminalBatch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/TerminalBatch.lean): Batching the six terminal readings at the original capped pair’s lambda query
* [Validity.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Validity.lean): Validity and the initial batching equation on interpolated witnesses
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Pair/Yield.lean): Success of two-row extraction from the original accepted producer

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/`

* [Gate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/Gate.lean): Rechecking the parent fold equations when replaying a saved submission
* [ReturnRate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/ReturnRate.lean): Original-run probability of a failed parent's bounded raw return
* [Target.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Parent/Target.lean): The outer accumulator target on the original failed predecessor return

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/`

* [Descent.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Descent.lean): Charging accepted shorter files by induction on their submitted length
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Opening.lean): Rejected shorter files and competing openings under the deployed seed
* [Producer.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Producer.lean): Emitting the shorter kind-14 file during a checked seeded replay
* [Projection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Projection.lean): The saved witness’s row over a fresh final permutation block
* [Row.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Prefix/Row.lean): Transferring a saved witness's stacked row to the shorter accumulator

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Preset/`

* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Preset/Retry.lean): Finite retries at a selected forward query after a preset permutation history
* [Return.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Preset/Return.lean): Duplex re-entry into a preset permutation table

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/`

* [Capped.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/Capped.lean): Checked binding reports for discrepancies at a capped pair’s selected query
* [Capture.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/Capture.lean): Capturing the accepted original byte run and replaying from its first affected read
* [PathProbe.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/PathProbe.lean): Checking a replayed prover witness against the original fold file
* [ProbeCollection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/ProbeCollection.lean): Collecting successful marginal probes on a common tape
* [RootedChild.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Probes/RootedChild.lean): Measuring a rooted child at an earlier absorbed checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/`

* [Conclusion.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Conclusion.lean): Valid extraction from a retained pair and raw challenge retries
* [Crossing.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Crossing.lean): Locating a crossing in a raw predecessor scan and reporting checked evidence
* [Emulate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Emulate.lean): Forward permutation calls for the six-reply replay
* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Path.lean): Full five-word ring replies in the byte-oracle history experiment
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Retry.lean): Retry exhaustion for a fixed file under raw fold challenge replies
* [Return.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Return.lean): Finite-bit retries at the initial address of a bounded raw submission
* [Saved.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Saved.lean): Running raw fold retries from a shared byte-oracle checkpoint
* [Session.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Session.lean): Capturing the original submitter once for fixed-file replay
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Raw/Work.lean): Expected path evaluations for a checked raw-byte checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/`

* [Address.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Address.lean): First producer query at a returned predecessor address
* [Coverage.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Coverage.lean): Checked raw replay coverage for a fixed predecessor candidate
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Fork.lean): Compatible bounded commitment openings at a producer-selected final query
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Opening.lean): Checking the interpolated opening from repeated producer queries
* [Probe.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Probe.lean): Final challenges reachable by transcript-only replays of the deployed failed-row producer
* [Scan.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Repeated/Scan.lean): Forward permutation queries for repeated-address opening retries

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Reports/`

* [ReportCore.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Reports/ReportCore.lean): Validation and first-accepting search for byte-oracle reports
* [ReportFork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Reports/ReportFork.lean): Keeping the checked reports produced by nested round retries

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/`

* [Allowance.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Allowance.lean): Fold checking at the allowance derived from the original application
* [Chain.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Chain.lean): Success and query bounds through successive intermediate history restarts
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Loss.lean): Evidence from replaying a shorter claim at the intermediate running bound
* [Reporter.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Reporter.lean): One primitive reporter following a tape of checked history restarts
* [Target.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Restart/Target.lean): Deployed fold-target reports from the original run at an eligible history restart

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/`

* [Attempt.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/Attempt.lean): Emitting, checking, and retaining a witness in one retry attempt
* [Driver.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/Driver.lean): Running the reference retry search on a supplied sequence of seeded argument tapes
* [Tail.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Retry/Tail.lean): Retry exhaustion tails at the actual length of a restarted file

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/`

* [Causal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Causal.lean): Fold residual coefficients before the selected ring reply
* [Fork.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Fork.lean): Adaptive affine-root bounds at the two fold challenges
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Loss.lean): Charging nonzero recovered ring rows to the two adaptive fold retries
* [Probe.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Ring/Probe.lean): Binding the affine ring tests before the sigma and final-alpha replies

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/`

* [Accumulator.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Accumulator.lean): Six sumcheck pairs in the verifier-computed accumulator digest input
* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Block.lean): Physical checkpoints and compatible prefixes for the 25 sum-check rounds
* [Causal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Causal.lean): Sum-check polynomials fixed before a rewound round challenge
* [Evidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Evidence.lean): A common recovered sum from the successful round-by-round inspections
* [Experiment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Experiment.lean): The 25 sum-check round addresses and their committed messages
* [Extraction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Extraction.lean): The true cube sum of a lane returned by all 25 round probes
* [Order.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Order.lean): Sumcheck challenge words in the chronological two-sided permutation log
* [OriginalCrossing.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/OriginalCrossing.lean): Recovering a checked binding report from an original round crossing
* [PrefixMatch.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/PrefixMatch.lean): Matching recorded prefixes at a sumcheck round
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Rate.lean): Recovery and child calls for the accepted file’s sumcheck rounds
* [Roots.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Roots.lean): Adaptive root bounds for the verifier’s sum-check rounds
* [Target.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Target.lean): Joint probability of six sumcheck replies matching a preset target
* [Tree.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Tree.lean): Nested accepting sum-check forks on one independently sampled round table
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Trial.lean): Original-file-selected scalar retry at each sumcheck round
* [Uniform.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Uniform.lean): Degree-eight roots at a physical sum-check output after its observed history
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Work.lean): Expected alternate child calls across the 25 physical round probes
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Round/Yield.lean): Combined recovery probability for the 25 physical sumcheck rounds

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/`

* [Commitment.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Commitment.lean): Commitment of the computed fold on an eligible saved opening
* [Line.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Line.lean): Seeded Module-SIS evidence from two checked continuations of a failed predecessor row
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Opening.lean): Keeping the checked opening from the fold that produced a history collision
* [Pair.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Pair.lean): Two predecessor retries through the original permutation oracle
* [Prediction.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Prediction.lean): Predicting the final challenge from a saved submission before its first query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Retry.lean): Cost of retrying a failed predecessor row with its saved witness
* [Root.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Root.lean): Checking the root output hash on the same saved frame
* [Site.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Saved/Site.lean): Locating the saved predecessor from a reached accumulator collision

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/`

* [Comparison.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/Comparison.lean): Coverage and evidence in the finite checkpoint scan
* [PacketRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/PacketRetry.lean): Selected packet retries and comparable final returns
* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/Rate.lean): Original-run coverage of the bounded finite-bit replay scan
* [Residual.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/Residual.lean): Locating a failed projected predecessor equation in the file's sumcheck
* [StageBounds.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Scan/StageBounds.lean): Stage retry bounds for the finite checkpoint scan

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Selected/`

* [Sigma.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Selected/Sigma.lean): Evidence at the selected stacking challenge
* [Sumcheck.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Selected/Sumcheck.lean): Sumcheck progress at the selected query

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/`

* [Address.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/Address.lean): The seed-bearing first permutation query in the public-parameter hash
* [Fold.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/Fold.lean): Checking a reported fold with one permutation for setup, statement digests and challenges
* [Projection.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Setup/Projection.lean): Public-parameter digest targets after adaptive two-sided permutation queries

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/`

* [Block.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Block.lean): First exposure and compatible prior challenges at the shared sigma/delta block
* [Calls.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Calls.lean): Four-leaf child invocations in the sampled sigma retry
* [Collapse.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Collapse.lean): Vanishing row coefficients at two distinct sigma challenges
* [Persistence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Persistence.lean): Persistence of a nonzero predecessor row through the physical sigma challenge
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Retry.lean): Retrying the physical sigma query for an original predecessor pair
* [Trial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Trial.lean): A sigma retry with a successful four-leaf subtree as its acceptance test
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Sigma/Work.lean): Primitive calls to find an accepted file’s sigma checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Stacking/`

* [Persistence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Stacking/Persistence.lean): Persistence of a wrong reading at the physical stacking query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Stacking/Retry.lean): Resampling the stacking query of a raw predecessor pair

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Statement/`

* [Rate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Statement/Rate.lean): Reading discrepancies on the original statement
* [Visit.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Statement/Visit.lean): Visits to the selected statement checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/`

* [Birthday.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Birthday.lean): Four-word output collisions along adaptive forward permutation queries
* [Check.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Check.lean): Checking framed verifier-target reports with two accumulator digest evaluations
* [Collision.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Collision.lean): Accumulator digest collisions with a target computed by the seeded fold verifier
* [Fold.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Fold.lean): Recomputing the reported fold output from metered transcript challenges
* [Ideal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Ideal.lean): Ideal permutation bounds for the framed accumulator report checker
* [Trace.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Targets/Trace.lean): Distinct terminal permutation states for colliding accumulator digests

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/`

* [Descent.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/Descent.lean): Descent through a terminal checkpoint retry
* [Sigma.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/Sigma.lean): Physical rows through the terminal stacking query
* [Statement.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Terminal/Statement.lean): Stacking evidence on the terminal packet

`ProtogaLattice/Proofs/History/Checkpoint/Replay/ThirdPath/`

* [Path.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ThirdPath/Path.lean): A third interactive path for commitment openings recovered by replay
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/ThirdPath/Retry.lean): First-accepting third-path retries on finite random tapes

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/`

* [BlindRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/BlindRetry.lean): Reconstructing the first matching retry with the selected round entry erased
* [EntryRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/EntryRetry.lean): Retrying one complete oracle entry at an accepted stage address
* [ProfileTrial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/ProfileTrial.lean): Finite random-tape retries on one permutation profile
* [TableRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/TableRetry.lean): Adaptive stage selection in a finite independent-entry byte oracle
* [ValidatedRetry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/ValidatedRetry.lean): Repeating capped replay until the original pending file yields a checked opening or Module-SIS witness
* [WalkTrial.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Trials/WalkTrial.lean): Conditional retries of the six-block initial squeeze from the selected checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/`

* [Address.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Address.lean): The verifier address and byte width of the stacking challenge
* [Causal.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Causal.lean): Reconstructing terminal readings before a stacking retry
* [Loss.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Loss.lean): Adaptive selection of the checked stacking address
* [Mix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Value/Mix.lean): Stacking-check discrepancies on the terminal lane readings

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Verified/`

* [Alternate.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Verified/Alternate.lean): Binding reports at the alternate selected by a finite saved-child retry
* [Rows.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Verified/Rows.lean): Sigma and final-address retries for nonzero rows on verified children

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/`

* [Frame.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Frame.lean): Splitting the branch and message tapes of a cross-seed collision report
* [Hash.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Hash.lean): Machine cost of checking retry witnesses under the parameter and state hash domains
* [Prefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Prefix.lean): Checking the branch-specific first words of a retry witness
* [Range.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Witness/Range.lean): Range checks for the little-endian words in a collision witness

`ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/`

* [Distribution.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Distribution.lean): Distribution of returns selected by the initial six-reply retry
* [Fresh.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Fresh.lean): The iteration guard in a fresh opening of a zero commitment
* [Replay.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Replay.lean): Saved witnesses returned at the zero commitment's initial query
* [Retry.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Retry.lean): Finite retries of the zero-fresh return at its original initial address
* [RetryEvidence.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/RetryEvidence.lean): Evidence and pending equations from the finite zero-commitment retry
* [RetryProfile.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/RetryProfile.lean): Initial projection errors at the first marked return of a fixed capacity profile
* [Round.lean](ProtogaLattice/Proofs/History/Checkpoint/Replay/Zero/Round.lean): Sumcheck replay for a saved opening with zero fresh commitment

`ProtogaLattice/Proofs/History/Checkpoint/Sampling/`

* [CoinWeight.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/CoinWeight.lean): Exact bit-tape multiplicity for the unused-word sampler
* [FixedMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/FixedMass.lean): Expected output score after repeated proposals at the original prover's selected checkpoint
* [LiveMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/LiveMass.lean): Final checkpoint selected on the actual accepted trace at deployed Poseidon2
* [Opening.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/Opening.lean): Opening evidence returned by finite-bit checkpoint retries
* [SiteLaw.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/SiteLaw.lean): Exact fixed-permutation recovery at the selected final checkpoint
* [UnusedSampler.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/UnusedSampler.lean): Sampling unused block replies by removing the indices in the exposed log
* [Work.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/Work.lean): Expected reruns of the cached checkpoint search driven by finite bit tapes
* [Yield.lean](ProtogaLattice/Proofs/History/Checkpoint/Sampling/Yield.lean): Final-pair recovery from bounded random bit tapes at the file-selected checkpoint

`ProtogaLattice/Proofs/History/Checkpoint/Selection/`

* [Application.lean](ProtogaLattice/Proofs/History/Checkpoint/Selection/Application.lean): Replaying a physical byte producer that selects its application after its queries
* [OutputMass.lean](ProtogaLattice/Proofs/History/Checkpoint/Selection/OutputMass.lean): Two-seed collision reporting for encoded kind-14 submissions
* [Tape.lean](ProtogaLattice/Proofs/History/Checkpoint/Selection/Tape.lean): Two independent setup seeds and one shared private attacker tape

`ProtogaLattice/Proofs/History/Checkpoint/Tree/`

* [Coverage.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Coverage.lean): Uniform path mass represented by the checked binary sum-check tree
* [EndRead.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/EndRead.lean): Terminal values used by a verifier-checked v1 sum-check
* [FixedRow.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/FixedRow.lean): The final-challenge extractor on an oracle-independent fold submission
* [JointSum.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/JointSum.lean): Joint accounting for the sum-check rounds and the terminal stacking challenge
* [Leaf.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Leaf.lean): Commitment equations for checked submissions on branch-specific byte oracles
* [Prefix.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Prefix.lean): Common sum-check round polynomials on an ordered tree of byte-oracle forks
* [Rows.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Rows.lean): Witnesses from all branches of a sum-check tree for the original fold statement
* [StackLoss.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/StackLoss.lean): Loss and retry work for the selected terminal readings
* [Strategy.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/Strategy.lean): One interactive prover for the full transcripts recorded in an ordered fork tree
* [TerminalRows.lean](ProtogaLattice/Proofs/History/Checkpoint/Tree/TerminalRows.lean): All three final submissions on every sum-check branch

`ProtogaLattice/Proofs/History/Extraction/`

* [AdaptiveFork.lean](ProtogaLattice/Proofs/History/Extraction/AdaptiveFork.lean): Forking at the answer selected by a checked fold opening
* [Capacity.lean](ProtogaLattice/Proofs/History/Extraction/Capacity.lean): Adaptive history extraction at a fixed witness output length
* [DeterministicHistory.lean](ProtogaLattice/Proofs/History/Extraction/DeterministicHistory.lean): Witness histories of a deterministic application circuit
* [FiniteDepthKnowledge.lean](ProtogaLattice/Proofs/History/Extraction/FiniteDepthKnowledge.lean): Clear v1 knowledge at depth-indexed admission bounds
* [FromOpenings.lean](ProtogaLattice/Proofs/History/Extraction/FromOpenings.lean): Adaptive history extraction from one-stage knowledge on induced prefixes
* [SourceHistory.lean](ProtogaLattice/Proofs/History/Extraction/SourceHistory.lean): Private-advice source executions for the v1 history experiment
* [SubmittedHistory.lean](ProtogaLattice/Proofs/History/Extraction/SubmittedHistory.lean): Adaptive history extraction from submitted bytes
* [ZeroDepth.lean](ProtogaLattice/Proofs/History/Extraction/ZeroDepth.lean): Zero-step adaptive extraction for the v1 clear verifier

`ProtogaLattice/Proofs/History/Extraction/Adaptive/`

* [ChildStage.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/ChildStage.lean): Carrying the selected setup through a recursive extractor call
* [HistorySelection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/HistorySelection.lean): Exact witness-only extraction loss at a finite-table profile
* [OutputSupport.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/OutputSupport.lean): Finite output supports for all adversaries at a fixed profile
* [ScopedClosure.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/ScopedClosure.lean): One recursive stage budget for the supported setup and application choices

`ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/`

* [ClassLimits.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/ClassLimits.lean): Limits of a machine class: the empty class and the range of the two chances
* [Game.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Game.lean): Setup-dependent attacks against the v1 lane fold
* [Projection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Projection.lean): The setup and pending fold supplied to the next recursive extractor
* [Selection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Selection.lean): Optimal finite-table extraction for the adaptive fixed-hash fold
* [Stages.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Fold/Stages.lean): Adaptive fixed-hash fold extraction from fixed-setup A1 on the attack support

`ProtogaLattice/Proofs/History/Extraction/Adaptive/Stage/`

* [Profile.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Stage/Profile.lean): One singleton fold budget for the entire finite support of an adaptive experiment
* [Reduction.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Stage/Reduction.lean): Adaptive history recovery from fixed-setup A1 on supported applications

`ProtogaLattice/Proofs/History/Extraction/Adaptive/Terminal/`

* [Reduction.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Terminal/Reduction.lean): Uniform adaptive evidence machines from supported terminal results
* [Selection.lean](ProtogaLattice/Proofs/History/Extraction/Adaptive/Terminal/Selection.lean): Bounded canonical terminal reports across setups and attack outputs

`ProtogaLattice/Proofs/History/Extraction/Block/`

* [Game.lean](ProtogaLattice/Proofs/History/Extraction/Block/Game.lean): Recovering histories of arbitrary fitting blocks in the adaptive v1 experiment
* [Search.lean](ProtogaLattice/Proofs/History/Extraction/Block/Search.lean): Finite search for witness histories of a CCS block

`ProtogaLattice/Proofs/History/Extraction/Chain/`

* [CompactRecursiveChain.lean](ProtogaLattice/Proofs/History/Extraction/Chain/CompactRecursiveChain.lean): Table-free n-step recursive extraction chain with bounded width composition
* [DecodedHistoryLoss.lean](ProtogaLattice/Proofs/History/Extraction/Chain/DecodedHistoryLoss.lean): Missing histories averaged over the decoded applications
* [Experiment.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Experiment.lean): Uniform history-chain tapes in the adaptive extraction experiment
* [Initial.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Initial.lean): Reverse fold chains starting from the clear claim on the adversary tape
* [InitialRecord.lean](ProtogaLattice/Proofs/History/Extraction/Chain/InitialRecord.lean): Constructing the initial history record from the setup and clear claim
* [Loss.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Loss.lean): First failed openings on adaptive history-extraction tapes
* [RecursiveReplayTime.lean](ProtogaLattice/Proofs/History/Extraction/Chain/RecursiveReplayTime.lean): Transitions of the extractor calls along a reverse fold chain
* [Soundness.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Soundness.lean): Reachability of the history record on a successful opening tape
* [Time.lean](ProtogaLattice/Proofs/History/Extraction/Chain/Time.lean): Expected transitions on one fixed history-extractor input

`ProtogaLattice/Proofs/History/Extraction/Fold/`

* [Binding.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Binding.lean): DR-018 and DR-038. Binding across reverse extraction paths
* [Collision.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Collision.lean): Candidate openings and same-key discrepancies from accepted fold leaves
* [Density.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Density.lean): Uniform-path binding for openings recovered from accepted leaves
* [Fork.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Fork.lean): A final-query fork of an accepted clear fold with fresh field words
* [InitialFoldCheck.lean](ProtogaLattice/Proofs/History/Extraction/Fold/InitialFoldCheck.lean): The fold verifier at the start of reverse history extraction
* [Leaf.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Leaf.lean): The affine opening and transcript challenge of an accepted fold leaf
* [Readback.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Readback.lean): Interactive evidence from a decoded fold claim
* [Replay.lean](ProtogaLattice/Proofs/History/Extraction/Fold/Replay.lean): Extraction loss for a partial third-leaf replay

`ProtogaLattice/Proofs/History/Extraction/Fork/`

* [WordTapes.lean](ProtogaLattice/Proofs/History/Extraction/Fork/WordTapes.lean): Event probabilities on bounded tapes of raw and complete-block fold replies
* [Words.lean](ProtogaLattice/Proofs/History/Extraction/Fork/Words.lean): Splitting all five field words into a fork challenge and the remaining randomness

`ProtogaLattice/Proofs/History/Extraction/Opening/`

* [Chain.lean](ProtogaLattice/Proofs/History/Extraction/Opening/Chain.lean): Building a history chain from one adaptive fold-opening assumption
* [Schedule.lean](ProtogaLattice/Proofs/History/Extraction/Opening/Schedule.lean): Stage-specific bounds for the first failed opening in a finite chain

`ProtogaLattice/Proofs/History/Extraction/Physical/`

* [Admission.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Admission.lean): Charging a finite-tape reader in the private-coin machine model
* [ChildFanout.lean](ProtogaLattice/Proofs/History/Extraction/Physical/ChildFanout.lean): Computing the parent record and extractor answer on one child tape
* [Extractor.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Extractor.lean): A budgeted witness-history reader on the adaptive experiment's private coins
* [ExtractorReplay.lean](ProtogaLattice/Proofs/History/Extraction/Physical/ExtractorReplay.lean): Replaying a physical extractor on a framed child tape
* [Hash.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Hash.lean): Reading Poseidon2 collision evidence from a terminal recursive record
* [Msis.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Msis.lean): Reporting terminal Module-SIS evidence under the original setup seed
* [Output.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Output.lean): Reading canonical witness histories from final extraction records
* [Packing.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Packing.lean): Packing the flat experiment tape for a recursive history machine
* [Recovery.lean](ProtogaLattice/Proofs/History/Extraction/Physical/Recovery.lean): Clear-history recovery from budgeted opening, Poseidon2 and seeded Module-SIS bounds
* [RecursiveFiber.lean](ProtogaLattice/Proofs/History/Extraction/Physical/RecursiveFiber.lean): Physical tapes for an accepted application
* [RecursiveKnowledge.lean](ProtogaLattice/Proofs/History/Extraction/Physical/RecursiveKnowledge.lean): Reverse extraction with physical stage tapes (HyperNova Lemma 18)
* [RecursiveStage.lean](ProtogaLattice/Proofs/History/Extraction/Physical/RecursiveStage.lean): Costed parent and child tapes in the recursive v1 adversary
* [StageLayout.lean](ProtogaLattice/Proofs/History/Extraction/Physical/StageLayout.lean): Canonical bit layouts for stage records and pending outcomes

`ProtogaLattice/Proofs/History/Extraction/Root/`

* [Claim.lean](ProtogaLattice/Proofs/History/Extraction/Root/Claim.lean): Selecting the initial history claim from the submitted clear-proof bytes
* [Replay.lean](ProtogaLattice/Proofs/History/Extraction/Root/Replay.lean): Replaying an admitted attacker on its original history root

`ProtogaLattice/Proofs/History/Extraction/Stage/`

* [CanonicalStageWire.lean](ProtogaLattice/Proofs/History/Extraction/Stage/CanonicalStageWire.lean): Canonical records for the fixed-setup v1 extraction stage
* [CountableWire.lean](ProtogaLattice/Proofs/History/Extraction/Stage/CountableWire.lean): Stage encodings exist for schemes of countable types
* [ExtractorTable.lean](ProtogaLattice/Proofs/History/Extraction/Stage/ExtractorTable.lean): Charging private extractor coins on a bounded recursive stage
* [NormalizedBudget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/NormalizedBudget.lean): A priori profile for the terminal stage of a normalized extraction chain
* [Projection.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Projection.lean): The fold adversary of a recursive stage (DR-018 A4)

`ProtogaLattice/Proofs/History/Extraction/Stage/Bounded/`

* [Closure.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Bounded/Closure.lean): Recursive stage admission up to a specified depth

`ProtogaLattice/Proofs/History/Extraction/Stage/Closure/`

* [CoinCounterexample.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinCounterexample.lean): Unrestricted closure fails for a finite-control stage and uncharged coin relabeling
* [Counterexample.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/Counterexample.lean): A canonical stage-result encoding for which recursive closure fails

`ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/`

* [Bound.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Bound.lean): Distinct stage behaviors required by the extractor's private coin equivalence
* [Code.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Code.lean): Finite descriptions of bounded-control TM2 programs
* [Count.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Count.lean): Upper bound on deterministic child-stage behaviors
* [Machine.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Machine.lean): Simulation of the encoded stage machines
* [Size.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Closure/CoinLimit/Size.lean): Bit budget for finite-control stage descriptions

`ProtogaLattice/Proofs/History/Extraction/Stage/Coins/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Coins/Budget.lean): Costs of choosing the typed coins in recursive closure
* [Normalization.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Coins/Normalization.lean): Reindexing recursive stages by their private bit tapes
* [Reporter.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Coins/Reporter.lean): A fixed two-report extractor for the recursive closure game

`ProtogaLattice/Proofs/History/Extraction/Stage/Decoded/`

* [Closure.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Decoded/Closure.lean): Recursive extraction on an attacker's accepted tapes for one application

`ProtogaLattice/Proofs/History/Extraction/Stage/Finite/`

* [Advance.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Finite/Advance.lean): Finite-tape realization of an individual recursive stage
* [Chain.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Finite/Chain.lean): A shared machine profile along a given finite extraction chain
* [Compose.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Finite/Compose.lean): Composition of typed maps that bounded machines compute

`ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/`

* [ClosureLimit.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/ClosureLimit.lean): Necessary output budget for unrestricted recursive closure on indexed tapes
* [Realization.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/Realization.lean): Uniform machine budgets for the original typed extractors on indexed tapes
* [Tape.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Indexed/Tape.lean): Indexed tape encodings for finite reverse-extraction chains

`ProtogaLattice/Proofs/History/Extraction/Stage/Physical/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/Budget.lean): One stage-machine budget at every depth for singleton extractor coins
* [Coins.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/Coins.lean): Using the extractor machine's private bits in HyperNova Lemma 18
* [CoinsHistory.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/CoinsHistory.lean): Physical private coins at every extraction step of the v1 clear verifier
* [Fiber.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Physical/Fiber.lean): Physical private bits in the adaptive clear-history experiment

`ProtogaLattice/Proofs/History/Extraction/Stage/Product/`

* [Machine.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Product/Machine.lean): Machine cost of replaying a stage on a framed product tape
* [Obstruction.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Product/Obstruction.lean): Canonical stage tape encodings and the cost of parent projection
* [Replay.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Product/Replay.lean): Canonical product tapes and parent-stage replay

`ProtogaLattice/Proofs/History/Extraction/Stage/Reach/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Reach/Budget.lean): Wire widths before choosing reverse extractors
* [Saturation.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Reach/Saturation.lean): Saturation of the reverse extraction record set

`ProtogaLattice/Proofs/History/Extraction/Stage/Stable/`

* [Closure.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Stable/Closure.lean): Unbounded iteration on a finite pool with deterministic extractors

`ProtogaLattice/Proofs/History/Extraction/Stage/Tape/`

* [Budget.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Tape/Budget.lean): Tape widths before choosing a normalized extraction chain
* [Extent.lean](ProtogaLattice/Proofs/History/Extraction/Stage/Tape/Extent.lean): The tape codec has unbounded width across finite tape types

`ProtogaLattice/Proofs/History/Extraction/Stages/`

* [Answer.lean](ProtogaLattice/Proofs/History/Extraction/Stages/Answer.lean): Joint failure of original-file replay and third-path extraction
* [Coverage.lean](ProtogaLattice/Proofs/History/Extraction/Stages/Coverage.lean): Original-file extraction loss from the coverage of compatible accepted transcripts

`ProtogaLattice/Proofs/History/Recovery/`

* [BaseRecovery.lean](ProtogaLattice/Proofs/History/Recovery/BaseRecovery.lean): A one-step raw-file reader that recovers witnesses across accumulator mismatches
* [CappedEvidence.lean](ProtogaLattice/Proofs/History/Recovery/CappedEvidence.lean): Adaptive evidence and history bounds for every declared depth
* [CheckedRetries.lean](ProtogaLattice/Proofs/History/Recovery/CheckedRetries.lean): Independent retries at a fixed reached fold with an executable stopping test
* [FrameSeededWitness.lean](ProtogaLattice/Proofs/History/Recovery/FrameSeededWitness.lean): A fixed application frame for the direct DR-011 seeded witness game
* [Keyed.lean](ProtogaLattice/Proofs/History/Recovery/Keyed.lean): Clear-history recovery from a budgeted terminal extractor
* [OutputBudget.lean](ProtogaLattice/Proofs/History/Recovery/OutputBudget.lean): Minimum output required for false acceptance by the kind-14 verifier
* [RawSubmission.lean](ProtogaLattice/Proofs/History/Recovery/RawSubmission.lean): Charging the conversion from kind-14 file bytes to full verifier arguments
* [RawWork.lean](ProtogaLattice/Proofs/History/Recovery/RawWork.lean): Work and history extraction for a caller supplying only kind-14 proof bytes
* [ReachableTerminal.lean](ProtogaLattice/Proofs/History/Recovery/ReachableTerminal.lean): Reachable terminal extraction from admitted singleton folds
* [ReplayRecovery.lean](ProtogaLattice/Proofs/History/Recovery/ReplayRecovery.lean): Recovering the original history at the first fold of a deployed replay
* [RetryProgram.lean](ProtogaLattice/Proofs/History/Recovery/RetryProgram.lean): Forward permutation calls for recovering the first witness from a capped opening

`ProtogaLattice/Proofs/History/Recovery/Base/`

* [Chance.lean](ProtogaLattice/Proofs/History/Recovery/Base/Chance.lean): One-step false acceptance over the original attacker's random setup and tape
* [Circuit.lean](ProtogaLattice/Proofs/History/Recovery/Base/Circuit.lean): Recovering a one-step history or state-hash collision from a satisfying assignment
* [Comparison.lean](ProtogaLattice/Proofs/History/Recovery/Base/Comparison.lean): Comparing a short fresh opening to the accepted folded witness before division
* [Completion.lean](ProtogaLattice/Proofs/History/Recovery/Base/Completion.lean): Closing the earliest step of a replayed clear history at the deployed permutation
* [Driver.lean](ProtogaLattice/Proofs/History/Recovery/Base/Driver.lean): Choosing the replay depth from the submitted clear claim
* [Failure.lean](ProtogaLattice/Proofs/History/Recovery/Base/Failure.lean): Verifier conditions on a missed one-step clear history
* [File.lean](ProtogaLattice/Proofs/History/Recovery/Base/File.lean): Single-step extraction from kind-14 bytes and the caller's endpoints
* [ForkEvidence.lean](ProtogaLattice/Proofs/History/Recovery/Base/ForkEvidence.lean): Primitive evidence from replay on a failed one-step circuit assignment
* [History.lean](ProtogaLattice/Proofs/History/Recovery/Base/History.lean): Returning the original one-step application witness from its honest clear proof
* [Opening.lean](ProtogaLattice/Proofs/History/Recovery/Base/Opening.lean): Recovering the fresh opening from an honest singleton lane proof
* [Program.lean](ProtogaLattice/Proofs/History/Recovery/Base/Program.lean): Primitive calls for completing the earliest step on a reached replay tape
* [Reader.lean](ProtogaLattice/Proofs/History/Recovery/Base/Reader.lean): Validating a predecessor from the public base-fold witness before any retry
* [Rescue.lean](ProtogaLattice/Proofs/History/Recovery/Base/Rescue.lean): A capped opening when the reached base assignment fails the circuit
* [Residual.lean](ProtogaLattice/Proofs/History/Recovery/Base/Residual.lean): Commitment, coefficient and circuit checks for an arbitrary accepted base fold
* [Suffix.lean](ProtogaLattice/Proofs/History/Recovery/Base/Suffix.lean): Completing a reached one-step prefix with its previously recovered suffix

`ProtogaLattice/Proofs/History/Recovery/Evidence/`

* [Length.lean](ProtogaLattice/Proofs/History/Recovery/Evidence/Length.lean): Output-length bounds for finite-time adversaries in DR-018 evidence games
* [Tapes.lean](ProtogaLattice/Proofs/History/Recovery/Evidence/Tapes.lean): Coupling the history extractor and primitive evidence machines on a common tape

`ProtogaLattice/Proofs/History/Recovery/Reporter/`

* [Evidence.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Evidence.lean): Primitive evidence with compact framing for attacks deterministic on the setup input
* [Joint.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Joint.lean): Uniform machine budgets for the randomized evidence reporter
* [Limit.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Limit.lean): Necessary control budget for framed A2 after repacking the two private tapes
* [Machine.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Machine.lean): Prepending the fixed setup frame to an admitted extractor's public input
* [Reduction.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Reduction.lean): Adaptive terminal reporting with the original attacker and extractor randomness
* [Repack.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/Repack.lean): Moving the attacker coins from the private tape into the extractor's input frame
* [RepackRun.lean](ProtogaLattice/Proofs/History/Recovery/Reporter/RepackRun.lean): Execution and cost of the shared-tape framing machine

`ProtogaLattice/Proofs/History/Recovery/Terminal/Table/`

* [HonestMachine.lean](ProtogaLattice/Proofs/History/Recovery/Terminal/Table/HonestMachine.lean): Some profile has an honest machine: a table over the 32-byte seeds
* [Realization.lean](ProtogaLattice/Proofs/History/Recovery/Terminal/Table/Realization.lean): Machine realization of the same terminal report on extractor and joint tapes
* [Support.lean](ProtogaLattice/Proofs/History/Recovery/Terminal/Table/Support.lean): Finite support of terminal reports with a fixed setup seed width

`ProtogaLattice/Proofs/History/Submission/`

* [ByteSubmission.lean](ProtogaLattice/Proofs/History/Submission/ByteSubmission.lean): Running one byte-query prover in the original submission and witness replays
* [CausalFile.lean](ProtogaLattice/Proofs/History/Submission/CausalFile.lean): One causal sumcheck strategy for programmed replays of a fixed proof
* [ChosenFile.lean](ProtogaLattice/Proofs/History/Submission/ChosenFile.lean): Recovering commitments from prover-chosen fold files at a logged final request
* [FileSchedule.lean](ProtogaLattice/Proofs/History/Submission/FileSchedule.lean): Replaying the 33 byte-oracle reads of a v1 fold file

`ProtogaLattice/Proofs/IVC/Scheme/`

* [AdaptiveChoice.lean](ProtogaLattice/Proofs/IVC/Scheme/AdaptiveChoice.lean): Averaging security bounds after setup-dependent choice
* [CertifiedChain.lean](ProtogaLattice/Proofs/IVC/Scheme/CertifiedChain.lean): Certified replay of the reverse fold extractors
* [Complete.lean](ProtogaLattice/Proofs/IVC/Scheme/Complete.lean): DR-018's completeness over the step on the lane cube in one slot
* [DirectClose.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectClose.lean): Knowledge soundness of the ideal direct close at the abstract level
* [DirectCloseAccumulated.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseAccumulated.lean): The accumulator digests of the last running instance of a claim whose extraction is a history
* [DirectCloseCoin.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseCoin.lean): Knowledge soundness of the ideal direct close at given positions
* [DirectCloseCoinOffTag.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseCoinOffTag.lean): The ideal direct close at given positions queries off a sponge's tag
* [ExtractionEvents.lean](ProtogaLattice/Proofs/IVC/Scheme/ExtractionEvents.lean): Witness recovery after reverse extraction
* [Knowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/Knowledge.lean): DR-018's knowledge soundness over the step on the lane cube in one slot
* [Lemma17.lean](ProtogaLattice/Proofs/IVC/Scheme/Lemma17.lean): DR-018's Lemma 17: the reverse extraction fails on at most an `n ε + δ` share
* [Paired.lean](ProtogaLattice/Proofs/IVC/Scheme/Paired.lean): Lemma 17's reverse extraction for two IVC claims on one tape
* [Prefix.lean](ProtogaLattice/Proofs/IVC/Scheme/Prefix.lean): Extending an accepted clear-witness lane proof
* [Readings.lean](ProtogaLattice/Proofs/IVC/Scheme/Readings.lean): The walk through sound readings is a valid extraction
* [SplitExtractionPath.lean](ProtogaLattice/Proofs/IVC/Scheme/SplitExtractionPath.lean): Replay of the reverse extraction path for a split final proof
* [TwoSlot.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlot.lean): The two-slot IVC: schedule, knowledge soundness and completeness
* [TwoSlotAdditiveInstance.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotAdditiveInstance.lean): The cost of the next stage's machine, and an instance of the additive knowledge assumption
* [TwoSlotCertificate.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotCertificate.lean): Long runs of the two-slot IVC from the soundness of the compiled accumulation step
* [TwoSlotCertificateComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotCertificateComplete.lean): Completeness of the final verifier of variant L for the honest prover
* [TwoSlotCertificateRange.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotCertificateRange.lean): Long runs under variant L: collisions in range and an extractor of the trace alone
* [TwoSlotClasses.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotClasses.lean): Machine classes at which the class hypotheses of the two-slot knowledge theorems hold
* [TwoSlotComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotComplete.lean): Completeness of the two-slot IVC over the steps on the lane cube
* [TwoSlotFoldCoverage.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotFoldCoverage.lean): From trees of the two-slot fold to its knowledge soundness: the open step and its limit
* [TwoSlotFoldKnowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotFoldKnowledge.lean): Special soundness of the two-slot fold against the scheme's own relations
* [TwoSlotHonestRun.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotHonestRun.lean): What the honest two-slot prover runs its circuits on
* [TwoSlotIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotIdeal.lean): Knowledge soundness of the ideal scheme of variant R
* [TwoSlotIdealAbstract.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotIdealAbstract.lean): Knowledge soundness of the ideal scheme of variant R with the minimal final verifier
* [TwoSlotIdealHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotIdealHonest.lean): The extractor of one certificate on an honest certificate whose fresh words the trace holds
* [TwoSlotKnowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotKnowledge.lean): Knowledge soundness of the two-slot IVC over the steps on the lane cube
* [TwoSlotLongRun.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotLongRun.lean): Long runs of the two-slot IVC from one additive knowledge assumption on a fold
* [TwoSlotR.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotR.lean): Variant R: the encodings are injective and the transitions are the fold verifier's
* [TwoSlotRBridge.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRBridge.lean): Variant R: an accepted deployed claim with its certificates is an accepted ideal claim
* [TwoSlotRCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRCalls.lean): Variant R: the deployed final verifier's calls do not grow with the run
* [TwoSlotRComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRComplete.lean): Completeness of the deployed final verifier of variant R
* [TwoSlotRDirectClose.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectClose.lean): The direct close of variant R: knowledge soundness and completeness
* [TwoSlotRDirectCloseAccumulated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseAccumulated.lean): Variant R: an accepted transcript past the first refresh holds the accumulators
* [TwoSlotRDirectCloseAlignedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseAlignedOutput.lean): Variant R past the first refresh: the count of the register with every reduction of its
* [TwoSlotRDirectCloseArgued.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArgued.lean): Variant R: the committed protocol of the game around any argument with public rounds
* [TwoSlotRDirectCloseArguedCodec.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedCodec.lean): Variant R: the committed game around an argument with public rounds has a codec
* [TwoSlotRDirectCloseArguedHidden.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedHidden.lean): Variant R: the committed protocol of an argument that reads no point
* [TwoSlotRDirectCloseArguedOwn.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedOwn.lean): Variant R: a setup's own argument is an argument with public rounds
* [TwoSlotRDirectCloseArguedRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedRelabel.lean): Variant R: the game around an argument with public rounds, with each main message mapped,
* [TwoSlotRDirectCloseArguedSolved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedSolved.lean): Variant R: the argument of a register of degree 4 is an argument with public rounds
* [TwoSlotRDirectCloseArguedSolvedEnds.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseArguedSolvedEnds.lean): Variant R: what the last test of a register on two committed tables reads
* [TwoSlotRDirectCloseCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCalls.lean): The clear verifier of the direct close as one counted computation, and its proof's size
* [TwoSlotRDirectCloseCoin.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoin.lean): Variant R: the compact game of the direct close with drawn positions
* [TwoSlotRDirectCloseCoinChecked.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinChecked.lean): Variant R: the compiled direct close followed by the ideal check on the same permutation
* [TwoSlotRDirectCloseCoinClear.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinClear.lean): Variant R: the game with drawn positions on a setup with no hash accumulator
* [TwoSlotRDirectCloseCoinCodes.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinCodes.lean): Variant R: the canonical codes of the game with drawn positions
* [TwoSlotRDirectCloseCoinCommitted.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinCommitted.lean): Variant R: the game with drawn positions is the ideal game of a committed protocol
* [TwoSlotRDirectCloseCoinCompiled.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinCompiled.lean): Variant R: the direct close's game compiled over a duplex sponge
* [TwoSlotRDirectCloseCoinComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComplete.lean): Variant R: the game with drawn positions accepts a prover whose table clears the register
* [TwoSlotRDirectCloseCoinComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinComposed.lean): The game with drawn positions and the ideal extractor in one experiment
* [TwoSlotRDirectCloseCoinEvery.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinEvery.lean): The composed bound of the game with drawn positions, for every prover
* [TwoSlotRDirectCloseCoinFine.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinFine.lean): Variant R: the committed protocol of the direct close with the argument's rounds as moves
* [TwoSlotRDirectCloseCoinFineCodec.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinFineCodec.lean): Variant R: the committed game of the direct close has a codec
* [TwoSlotRDirectCloseCoinFineSound.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinFineSound.lean): Variant R: what the opening assumption and the final verifier ask of the fine protocol
* [TwoSlotRDirectCloseCoinHandles.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinHandles.lean): Variant R: the direct close's game with its two messages read through handles
* [TwoSlotRDirectCloseCoinHonestWithin.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinHonestWithin.lean): The honest run of the game with the list, with a stated number of restorations
* [TwoSlotRDirectCloseCoinIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinIdeal.lean): Variant R: the ideal closing lane of the direct close
* [TwoSlotRDirectCloseCoinIdealJoint.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinIdealJoint.lean): Variant R: the ideal closing lane's bound in one experiment
* [TwoSlotRDirectCloseCoinLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinLift.lean): Every prover of the game with drawn positions lifts to a run with legal positions
* [TwoSlotRDirectCloseCoinLogged.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinLogged.lean): The game with drawn positions, with the word read from the experiment's queries
* [TwoSlotRDirectCloseCoinLoggedComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinLoggedComplete.lean): The game with the word read from the queries accepts the honest prover
* [TwoSlotRDirectCloseCoinPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinPlan.lean): Variant R: the honest prover's messages in the game with drawn positions
* [TwoSlotRDirectCloseCoinRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinRelabel.lean): The game with drawn positions reads its main message through three functions
* [TwoSlotRDirectCloseCoinRuns.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinRuns.lean): Variant R: the runs of draws of the direct close's game
* [TwoSlotRDirectCloseCoinSized.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinSized.lean): The sized positions of the game with drawn positions
* [TwoSlotRDirectCloseCoinWire.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinWire.lean): Variant R: the length of the direct close's proof string, and the verifier's calls
* [TwoSlotRDirectCloseCompact.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompact.lean): Variant R: the compact compression game of the direct close
* [TwoSlotRDirectCloseCompactComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactComplete.lean): Variant R: the compact compression game of the direct close accepts the honest prover
* [TwoSlotRDirectCloseCompactComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactComposed.lean): The compact game of the direct close and the ideal extractor in one experiment
* [TwoSlotRDirectCloseCompactOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompactOutput.lean): The final output of the compact compressed direct close, and its size outside the opening
* [TwoSlotRDirectCloseComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseComplete.lean): Variant R: the compression game of the direct close accepts the honest prover
* [TwoSlotRDirectCloseComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseComposed.lean): The direct close's game and its ideal extractor in one experiment
* [TwoSlotRDirectCloseCompressedRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompressedRelabel.lean): The bound of the table game reaches the provers with main messages past the declared size
* [TwoSlotRDirectCloseCompression.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCompression.lean): Variant R: the compression game of the direct close
* [TwoSlotRDirectCloseCubedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseCubedOutput.lean): Variant R: the count of the final output with cube members
* [TwoSlotRDirectCloseExtended.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseExtended.lean): Variant R: the second register that an extension of a setup's batch gives
* [TwoSlotRDirectCloseFree.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFree.lean): Variant R: a register whose first message carries any table
* [TwoSlotRDirectCloseFreeLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeLift.lean): Every prover of the game on any first table lifts to a run with legal positions
* [TwoSlotRDirectCloseFreeRegister.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeRegister.lean): Variant R: the game on any first table is the game of a register
* [TwoSlotRDirectCloseFreeRelabel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeRelabel.lean): Variant R: the game around an argument with each first message mapped
* [TwoSlotRDirectCloseFreeWord.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseFreeWord.lean): The declared word of the game on any first table
* [TwoSlotRDirectCloseGroups.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseGroups.lean): Variant R: the two committed tables of a setup
* [TwoSlotRDirectCloseIdealLaneTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseIdealLaneTransfer.lean): The table game of the deployed register of variant R: its open security obligation
* [TwoSlotRDirectCloseMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseMoved.lean): Variant R: a setup and a register with the cells of the main table in another order
* [TwoSlotRDirectCloseNonInteractive.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseNonInteractive.lean): Variant R: the non-interactive direct close, with handles of field elements
* [TwoSlotRDirectCloseOffTag.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseOffTag.lean): Variant R: the ideal direct close queries off the tag of a tagged sponge
* [TwoSlotRDirectCloseOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseOutput.lean): The final output of the compressed direct close, and its size outside the opening
* [TwoSlotRDirectClosePastRefreshOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectClosePastRefreshOutput.lean): The final output past the first refresh: the two constructed counts
* [TwoSlotRDirectClosePoseidonTerms.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectClosePoseidonTerms.lean): The two terms on the fixed permutation at one instance: a form that one tree refutes
* [TwoSlotRDirectCloseReduced.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseReduced.lean): Variant R: a second register on the two tables of a setup, and its game
* [TwoSlotRDirectCloseSharedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSharedOutput.lean): The final output past the first refresh: further reductions of the counted part
* [TwoSlotRDirectCloseShell.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseShell.lean): Variant R: the game with drawn positions around any argument on the two tables
* [TwoSlotRDirectCloseShellLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseShellLift.lean): Every prover of the game around an argument lifts to a run with legal positions
* [TwoSlotRDirectCloseSided.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSided.lean): Variant R: a register with any number of sums in its one sum-check, and its game
* [TwoSlotRDirectCloseSidedLogged.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSidedLogged.lean): A register with side sums on the setup whose first message carries a list of queries
* [TwoSlotRDirectCloseSidedRecombined.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSidedRecombined.lean): Variant R: a register whose lanes name combinations of their values
* [TwoSlotRDirectCloseSidedRenamed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSidedRenamed.lean): Variant R: a register with another encoding of its named values
* [TwoSlotRDirectCloseSimulator.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSimulator.lean): Variant R: the compiled direct close against one explicit interactive prover
* [TwoSlotRDirectCloseSolved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolved.lean): Variant R: a register that leaves out of its message the values its last check is affine in
* [TwoSlotRDirectCloseSolvedCodes.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedCodes.lean): Variant R: the canonical codes of the game of a register with every reduction of its message
* [TwoSlotRDirectCloseSolvedEvery.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedEvery.lean): The composed bound of the game of a register with a reduced message, for every prover
* [TwoSlotRDirectCloseSolvedHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedHonest.lean): The honest prover and the honest run of the game of a register with a reduced message
* [TwoSlotRDirectCloseSolvedIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedIdeal.lean): The ideal closing lane for the game of a register with a reduced message
* [TwoSlotRDirectCloseSolvedLift.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedLift.lean): Every prover of the game of a register with a reduced message lifts to a run with legal positions
* [TwoSlotRDirectCloseSolvedMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedMoved.lean): Variant R: the registers with a shorter message, with the cells of the main table in another
* [TwoSlotRDirectCloseSolvedOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedOutput.lean): Variant R past the first refresh: the count without two values of each accumulator
* [TwoSlotRDirectCloseSolvedSized.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSolvedSized.lean): Variant R: the width, the depth and the sized positions of the codes of a register with
* [TwoSlotRDirectCloseSplit.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSplit.lean): Variant R: a register whose rounds past its sums' rounds have a shorter encoding
* [TwoSlotRDirectCloseSplitOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseSplitOutput.lean): The final output past the first refresh, with two encodings of the one sum-check's rounds
* [TwoSlotRDirectCloseTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseTransfer.lean): The direct close of variant R: its open security obligation
* [TwoSlotRDirectCloseWireOutput.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRDirectCloseWireOutput.lean): The final output on the wire: the items that the count of elements leaves out
* [TwoSlotRFinalAcceptAll.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalAcceptAll.lean): Variant R: the final verifier of the direct close with an opening argument that accepts
* [TwoSlotRFinalAligned.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalAligned.lean): Variant R: an explained path of the fine protocol is an accepting path of the table game
* [TwoSlotRFinalArgued.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArgued.lean): Variant R: the final verifier and the conditional bound, around any argument with public
* [TwoSlotRFinalArguedAcceptAll.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedAcceptAll.lean): Variant R: the final verifier around any argument with public rounds, with an opening
* [TwoSlotRFinalArguedAligned.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedAligned.lean): Variant R: an explained path of the committed protocol of any argument with public rounds
* [TwoSlotRFinalArguedClass.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedClass.lean): Variant R: what the class of committed provers at the truncated codes leaves out, around any
* [TwoSlotRFinalArguedClear.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedClear.lean): Variant R: the game around any argument with public rounds, with the tables as their own
* [TwoSlotRFinalArguedConverse.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedConverse.lean): Variant R: a break of the table game that can be ensured is a break of the final verifier,
* [TwoSlotRFinalArguedDegenerate.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedDegenerate.lean): Variant R: degenerate parameters do not meet the milestone around any argument with public
* [TwoSlotRFinalArguedHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedHonest.lean): Variant R: the honest families of the truncated tables around any argument with public
* [TwoSlotRFinalArguedImage.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedImage.lean): Variant R: where the map of the trees sends a kept position, around any argument with public
* [TwoSlotRFinalArguedKeyed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedKeyed.lean): Variant R: codes that hide breaking moves behind a key, around any argument with public
* [TwoSlotRFinalArguedLevel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedLevel.lean): Variant R: what the milestone forces on its numbers and on its level, around any argument
* [TwoSlotRFinalArguedMilestone.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedMilestone.lean): Variant R: the milestone for the final verifier of the game around any argument with public
* [TwoSlotRFinalArguedParts.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedParts.lean): Variant R: the parameters of the final verifier and of its assumed statements, as two
* [TwoSlotRFinalArguedPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedPlan.lean): Variant R: the honest prover of the committed game of the truncated tables, as a definition,
* [TwoSlotRFinalArguedRejecting.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedRejecting.lean): Variant R: the final verifier around any argument with public rounds, with a verifier that
* [TwoSlotRFinalArguedRuns.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedRuns.lean): Variant R: the runs of draws of the committed game around an argument with public rounds
* [TwoSlotRFinalArguedSeparated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedSeparated.lean): Variant R: the milestone with the honest machines at profiles of their own
* [TwoSlotRFinalArguedTruncated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedTruncated.lean): Variant R: the game around any argument with public rounds, with truncated tables as their
* [TwoSlotRFinalArguedWitness.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalArguedWitness.lean): Variant R: the final composition around any argument with public rounds, for truncated
* [TwoSlotRFinalClass.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalClass.lean): Variant R: what the class of committed provers at the truncated codes leaves out
* [TwoSlotRFinalClear.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalClear.lean): Variant R: the direct close with the tables as their own commitments
* [TwoSlotRFinalComposition.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalComposition.lean): Variant R: the final verifier of the direct close and the conditional end-to-end bound
* [TwoSlotRFinalConverse.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalConverse.lean): Variant R: a break of the table game that can be ensured is a break of the final verifier
* [TwoSlotRFinalHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalHonest.lean): Variant R: the honest families of the truncated tables, from one printed family
* [TwoSlotRFinalImage.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalImage.lean): Variant R: where the map of the trees sends a kept position
* [TwoSlotRFinalKeyed.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalKeyed.lean): Variant R: codes that hide breaking moves behind a key, and codes no harder than others
* [TwoSlotRFinalLevel.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalLevel.lean): Variant R: what the milestone forces on its numbers and on its level
* [TwoSlotRFinalMilestone.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalMilestone.lean): Variant R: the milestone for the final verifier of the direct close
* [TwoSlotRFinalPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalPlan.lean): Variant R: the honest prover of the committed game of the truncated tables, as a definition
* [TwoSlotRFinalRejecting.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalRejecting.lean): Variant R: the direct close with a verifier that accepts nothing
* [TwoSlotRFinalTruncated.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalTruncated.lean): Variant R: the direct close with truncated tables as their own commitments
* [TwoSlotRFinalWitness.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFinalWitness.lean): Variant R: the final composition for truncated tables as their own commitments
* [TwoSlotRFoldCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRFoldCalls.lean): Variant R: the last fold's verifier as a counted computation
* [TwoSlotRHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRHonest.lean): Variant R: the honest prover's books follow the state
* [TwoSlotRHonestExtract.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRHonestExtract.lean): The ideal scheme's extractor returns the honest run and no collision
* [TwoSlotRKeyCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRKeyCalls.lean): Variant R: the key digest inside the final verifier's count
* [TwoSlotRKeyTerms.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRKeyTerms.lean): Variant R: the key digest's calls from the terms of the step circuits' rows
* [TwoSlotRProverExplicit.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRProverExplicit.lean): Completeness of variant R for the honest prover as a function
* [TwoSlotRProverQueries.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRProverQueries.lean): Variant R: the honest prover as a function, within a number of calls
* [TwoSlotRSize.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRSize.lean): Variant R: the certificate part of the deployed final proof, counted by its type
* [TwoSlotRSlotCompression.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRSlotCompression.lean): Variant R: knowledge and completeness of the compressed slot check
* [TwoSlotRSlotCompressionRun.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRSlotCompressionRun.lean): Variant R: the compressed final verifier that runs the slot argument
* [TwoSlotRTableGameTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRTableGameTransfer.lean): The table game of any register of variant R: its open security obligation
* [TwoSlotRTransfer.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRTransfer.lean): Variant R and the fixed sponges: three open security obligations and their limits
* [TwoSlotRVerifierCalls.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRVerifierCalls.lean): Variant R: the fixed-sponge calls of the whole deployed final verifier
* [TwoSlotRWalk.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRWalk.lean): The ideal scheme's extractor walks back along the honest prover's states
* [TwoSlotRWalkExplicit.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotRWalkExplicit.lean): The ideal scheme's extractor on the honest prover's claim returns the run
* [TwoSlotScheduled.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotScheduled.lean): Runs on the two-slot schedule: the application's steps and the rests
* [TwoSlotScheduledExact.lean](ProtogaLattice/Proofs/IVC/Scheme/TwoSlotScheduledExact.lean): A run on the schedule of exactly `n` steps, from the application's run
* [WitnessKnowledge.lean](ProtogaLattice/Proofs/IVC/Scheme/WitnessKnowledge.lean): Recovering histories accepted by the clear v1 verifier

`ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/`

* [AccCubedRegister.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccCubedRegister.lean): The second register past the first refresh: one sum-check of degree 4
* [AccCubedSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccCubedSetup.lean): The setup past the first refresh with cube members: a sum-check of degree 4
* [AccCubedSide.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccCubedSide.lean): The bundled sums past the first refresh, of degree 4
* [AccDecode.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccDecode.lean): The register of the direct close with a hash accumulator: what the table decodes to
* [AccForms.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccForms.lean): Linear forms over `F_{q^4}` on a packed table of cells of `ℤ_q`
* [AccHonestCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestCells.lean): The honest prover's cells of the register past the first refresh
* [AccHonestClaim.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestClaim.lean): The honest prover of the register past the first refresh
* [AccHonestOpens.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestOpens.lean): The honest prover's table past the first refresh has the hypotheses of `accSetup_clears`
* [AccHonestReads.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestReads.lean): The honest prover's table of the register past the first refresh, cell by cell
* [AccHonestRun.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccHonestRun.lean): The honest run past its first refresh: what its final proof holds
* [AccLane.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccLane.lean): The register of the direct close with a hash accumulator: the batch and its binding
* [AccPlan.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccPlan.lean): The honest prover's messages on the register past the first refresh
* [AccSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetup.lean): The register of the direct close with a hash accumulator: the setup
* [AccSetupClears.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupClears.lean): The register's completeness with a hash accumulator: a table whose cells open clears the batch
* [AccSetupComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupComplete.lean): The setup for a run past its first refresh: its encodings lose nothing
* [AccSetupIdeal.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupIdeal.lean): The setup of the ideal closing lane
* [AccSetupTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccSetupTable.lean): The setup for a run past its first refresh reads its table below `2^wVars` alone
* [AccTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/AccTable.lean): The first table of the register: where an accumulator's cells lie
* [ClearComposed.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/ClearComposed.lean): The composed bound for a setup with no hash accumulator: no word to anchor
* [CloseLaneChecks.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneChecks.lean): The closing lane of the register, check by check
* [CloseLaneFit.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneFit.lean): The size of the closing lane of the register
* [CloseLaneInterface.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneInterface.lean): The closing lane in the register of the direct close: what it exposes
* [CloseLaneRows.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CloseLaneRows.lean): The closing lane's rows as a lane of the direct close's batch
* [CubedHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CubedHonest.lean): The honest prover of the register with cube members
* [CubedSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/CubedSetup.lean): The register's setup with cube members: a sum-check of degree 4
* [Decode.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/Decode.lean): The register of the direct close: the table's layout and what it decodes to
* [FreeCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/FreeCells.lean): The accumulators read from the cells of any table
* [FreeCut.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/FreeCut.lean): The accumulators read from a table are read below a bound
* [HiddenBatch.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenBatch.lean): The batch of a register that keeps each accumulator's points committed
* [HiddenCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenCells.lean): The cells of the cubes of a register with a first table
* [HiddenClears.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenClears.lean): A table whose cells open clears the batch that reads no point
* [HiddenComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenComplete.lean): Completeness of the register that keeps each accumulator's points committed
* [HiddenEnds.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenEnds.lean): What the sums of the register with committed points end in
* [HiddenHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenHonest.lean): The honest prover of the register that keeps each accumulator's points committed
* [HiddenLane.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenLane.lean): The closing lane with each accumulator's points on columns
* [HiddenMerged.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenMerged.lean): The register with committed points, each `µ` named with its word, and a shorter encoding of
* [HiddenMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenMoved.lean): The register with committed points, with the points' cells in another place
* [HiddenRegister.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenRegister.lean): The batch of the register that keeps each accumulator's points committed, of degree 4
* [HiddenSetup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSetup.lean): The register that keeps each accumulator's points committed
* [HiddenShared.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenShared.lean): The register with committed points, with each tower lane's `D` read from the matrices' lanes
* [HiddenSide.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSide.lean): The sums of the register that keeps each accumulator's points committed
* [HiddenSolved.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSolved.lean): The register with committed points whose message leaves out two values of each kind
* [HiddenSolvedMoved.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSolvedMoved.lean): The register with committed points and every reduction of its message, with the points'
* [HiddenSolvedTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSolvedTable.lean): The register with committed points reads its main table below `2^wVars` alone
* [HiddenSums.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenSums.lean): The sums of a register that keeps a point committed, on the cells of the packed table
* [HiddenTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenTable.lean): The honest table of the register that keeps each accumulator's points committed
* [HiddenTrees.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenTrees.lean): The trees of the committed points, and the tables that the register's sums read
* [HiddenWidth.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HiddenWidth.lean): The columns of the closing lane with the points on columns
* [HonestCells.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HonestCells.lean): The honest prover's cells of the register: the table of a clear claim
* [HonestClaim.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HonestClaim.lean): The honest prover of the register: an accepted clear claim clears the register
* [HonestRun.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/HonestRun.lean): The honest run before its first refresh: what its final proof holds
* [PointFree.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointFree.lean): The setup with committed points on a first message that carries any table
* [PointGroups.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointGroups.lean): The two committed tables of the setup with committed points
* [PointPublic.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointPublic.lean): The setup with committed points: the cells that are not read are a function of the view
* [PointTable.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/PointTable.lean): The cells of an accumulator's points in the packed table
* [RowLane.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/RowLane.lean): A circuit's rows as a lane of a direct batch
* [Setup.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/Setup.lean): The register of the direct close for a run with no hash accumulator: the setup
* [SetupClears.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/SetupClears.lean): The register's completeness: a table whose cells open clears the batch
* [SetupComplete.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/SetupComplete.lean): The register's setup: its encodings lose nothing, and what the game shows with it
* [TieHonest.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/TieHonest.lean): The honest cells of committed trees
* [TieMembers.lean](ProtogaLattice/Proofs/IVC/Scheme/DirectCloseRegister/TieMembers.lean): The tie members of committed trees on the packed table

`ProtogaLattice/Proofs/IVC/Scheme/Update/`

* [ComputedRecursiveUpdate.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/ComputedRecursiveUpdate.lean): Computing the full recursive successor record from its stage and opening
* [SharedRecursiveUpdate.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/SharedRecursiveUpdate.lean): A recursive update machine fixed before the setup seed
* [Size.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/Size.lean): Output cost of extending a clear v1 prefix (HyperNova Definition 11)

`ProtogaLattice/Proofs/IVC/Scheme/Update/Fold/`

* [Agreement.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/Fold/Agreement.lean): Agreement of clear fold outputs after transporting prover states

`ProtogaLattice/Proofs/IVC/Scheme/Update/Registered/`

* [Time.lean](ProtogaLattice/Proofs/IVC/Scheme/Update/Registered/Time.lean): Recursive update time after fixing the v1 configuration

`ProtogaLattice/Proofs/IVC/Verifier/`

* [FinalKnowledge.lean](ProtogaLattice/Proofs/IVC/Verifier/FinalKnowledge.lean): IVC knowledge soundness with compressed final proofs on the lane cube

`ProtogaLattice/Proofs/IVC/Verifier/Clear/`

* [VerifierDepth.lean](ProtogaLattice/Proofs/IVC/Verifier/Clear/VerifierDepth.lean): The depth accepted by the v1 clear verifier
* [WitnessPrefix.lean](ProtogaLattice/Proofs/IVC/Verifier/Clear/WitnessPrefix.lean): Zero extension of the clear decider witness

`ProtogaLattice/Proofs/IVC/Verifier/ClearFile/`

* [History.lean](ProtogaLattice/Proofs/IVC/Verifier/ClearFile/History.lean): History extraction for the clear verifier's application, endpoints and proof file
* [Work.lean](ProtogaLattice/Proofs/IVC/Verifier/ClearFile/Work.lean): Work required for false acceptance of a clear v1 file

`ProtogaLattice/Proofs/IVC/Verifier/Key/`

* [BoundedPreparation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/BoundedPreparation.lean): Polynomial-time preparation of the complete key for a Rust v1 application
* [Preparation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Preparation.lean): Deriving full bounded v1 key preparation from the assembled CCS writer

`ProtogaLattice/Proofs/IVC/Verifier/Key/CCS/`

* [Words.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/CCS/Words.lean): The deployed CCS word stream and canonical digest-field bounds

`ProtogaLattice/Proofs/IVC/Verifier/Key/Cells/`

* [Enumeration.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Cells/Enumeration.lean): Serializing application cells in the deployed row and column order

`ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/`

* [FormCoefficient.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/FormCoefficient.lean): Computing a local matrix coefficient from the entire serialized linear form
* [PlacedCoefficient.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/PlacedCoefficient.lean): Local coefficients contributing to a global column of the assembled v1 matrix
* [ProjectedColumn.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Columns/ProjectedColumn.lean): Computing one global matrix coefficient from a selected raw form in a v1 request

`ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/`

* [Input.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Input.lean): The 80-byte setup absorption and the DR-011 public-parameter digest preimage
* [Output.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Output.lean): The final Poseidon2 squeeze and 32 output bytes of the DR-011 parameter digest
* [ParameterDigest.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/ParameterDigest.lean): Computing the DR-011 parameter digest from the counts and canonical field bytes
* [Sponge.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Sponge.lean): Four-block SHAKE128 for each DR-011 key entry
* [Words.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Digest/Words.lean): The padded rate stream represents the canonical v1 field words

`ProtogaLattice/Proofs/IVC/Verifier/Key/Input/`

* [Layout.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Input/Layout.lean): Producing the v1 layout words used in the prepared key and public-parameter digest
* [Matrix.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Input/Matrix.lean): Preparing the DR-011 matrix from the full v1 application and seed encoding

`ProtogaLattice/Proofs/IVC/Verifier/Key/Layout/`

* [CompactDimension.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Layout/CompactDimension.lean): Computing the column dimension residue from a binary exponent
* [Size.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Layout/Size.lean): Key preparation on applications with unbounded column exponents

`ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/`

* [Address.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Address.lean): Recognizing canonical DR-011 addresses at a public seed
* [AnswerClock.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/AnswerClock.lean): Budgeted Paper 2 answers on every random tape
* [Auxiliary.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Auxiliary.lean): Sampling auxiliary DR-011 word responses on demand for the uniform Module-SIS solver
* [BasisHardness.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/BasisHardness.lean): Seeded Module-SIS under resource-bounded worst-case module-lattice hardness
* [BitFixing.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/BitFixing.lean): Preset DR-011 streams under an independently sampled target seed
* [BoundedSolver.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/BoundedSolver.lean): Preserving winning Module-SIS reports at derived transition bounds
* [ByteCache.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ByteCache.lean): Serialized raw-answer cache for the finite-tape Module-SIS experiment
* [CacheFresh.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheFresh.lean): Consuming the next fresh Module-SIS reply behind retained cache records
* [CacheLookup.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheLookup.lean): First-match lookup on a variable-length serialized DR-011 cache
* [CacheProbe.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheProbe.lean): Comparing a query address with a serialized raw-cache record on a byte machine
* [CacheRead.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CacheRead.lean): Stateful byte-machine reads for the finite-tape Module-SIS oracle
* [Canonical.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Canonical.lean): Running the programmed Module-SIS solver from its canonical input
* [Center.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Center.lean): Centering a canonical eight-byte v1 coefficient for the Paper 2 scalar writer
* [CleanReturn.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CleanReturn.lean): Canonical output and cleanup costs of the returning programmed solver
* [Clock.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Clock.lean): Transition-limited runs of the programmed Module-SIS solver
* [CoinBytes.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CoinBytes.lean): Little-endian bytes of the finite-tape Module-SIS reduction's fair coins
* [CoinLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/CoinLoader.lean): Preparing the raw-oracle cache from the auxiliary fair-bit tape
* [Dispatch.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Dispatch.lean): Programmed word replies at arbitrary DR-011 addresses
* [DistinctTape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/DistinctTape.lean): Random tape length from distinct addresses in the seeded Module-SIS reduction
* [Driver.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Driver.lean): Charging solver instructions and replies in a finite oracle-machine run
* [Execution.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Execution.lean): Physical execution of the programmed solver across successive oracle calls
* [InputLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/InputLoader.lean): Physical preparation of the reduction input, coin tapes and reply width
* [Invocation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Invocation.lean): Running a Paper 2 matrix solver from an outer query tape and fresh coins
* [JointSetup.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/JointSetup.lean): Joint initialization of the programmed Module-SIS oracle
* [LinkedReply.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/LinkedReply.lean): Programmed Module-SIS oracle calls with persistent cache and matrix stacks
* [LoadedRun.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/LoadedRun.lean): Executing the adaptive reduction from a single framed tape
* [Magnitude.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Magnitude.lean): TM2 cost of writing Paper 2 integers and indices from little-endian magnitude bits
* [MatrixLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixLoader.lean): Loading the column-first matrix into the programmed reply stack
* [MatrixReader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixReader.lean): Reusable column-first matrix lookup with a row and column supplied on the byte tape
* [MatrixReply.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixReply.lean): Constructing a canonical DR-011 reply from the supplied uniform matrix
* [MatrixTape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/MatrixTape.lean): Column-first byte encoding of the uniform Module-SIS matrix
* [OuterCall.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterCall.lean): Oracle dispatch and resumption on the outer machine’s own tapes
* [OuterOutput.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterOutput.lean): Exporting the bit prefix at the terminal outer tape head
* [OuterRun.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterRun.lean): Physical execution of a terminating adaptive matrix-query run
* [OuterStep.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/OuterStep.lean): A physical simulation of one ordinary Paper 2 multitape transition
* [Output.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Output.lean): A budgeted binary-output machine for the clocked Module-SIS experiment
* [PaperAnswer.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PaperAnswer.lean): Uniform Module-SIS success from the bits returned by a budgeted solver
* [PaperCall.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PaperCall.lean): A Paper 2 matrix call with the solver's original coin tape
* [Preseed.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Preseed.lean): Preseed observations in the programmed DR-011 word experiment
* [PresetLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PresetLoader.lean): Loading preset bits alongside the uniform matrix adapter's output
* [QueryCell.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/QueryCell.lean): Reading one canonical Paper 2 field coefficient onto the solver's reversed output tape
* [QueryDispatch.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/QueryDispatch.lean): Preparing a Paper 2 solver invocation from its query tape and random pool
* [QueryMatrix.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/QueryMatrix.lean): Scanning the three indexed levels of a Paper 2 matrix query
* [RawMachine.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/RawMachine.lean): Byte-machine cost of deployed SHAKE128 on arbitrary DR-011 oracle addresses
* [ReductionMachine.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReductionMachine.lean): Canonical machine and expected time for the Paper 2 reduction
* [Reply.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Reply.lean): Constructing programmed DR-011 replies from serialized words and coefficients
* [ReplyGate.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyGate.lean): Deciding whether a raw DR-011 reply has enough acceptable words for programming
* [ReplyMachine.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyMachine.lean): Byte-machine cost of constructing a complete programmed DR-011 reply
* [ReplyScan.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyScan.lean): Replacing the first eligible DR-011 words on the serialized reply tape
* [ReplyStack.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyStack.lean): Framing Paper 2 solver replies with a reusable width stack
* [ReplyStep.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyStep.lean): Consuming one raw word from the programmed DR-011 reply
* [ReplyWord.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/ReplyWord.lean): A finite machine that frames arbitrary solver output for a Paper 2 oracle reply
* [Request.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Request.lean): Validating a solver request and calling the persistent reply machine
* [Resume.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Resume.lean): Returning from a byte oracle to the suspended solver instruction
* [Row.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Row.lean): Writing a Paper 2 indexed polynomial from centered v1 coefficients
* [RunMean.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/RunMean.lean): Averaging adaptive matrix calls over the physical solver coin pool
* [SeedSetup.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SeedSetup.lean): Preserving solver coins while materializing the programmed-oracle seed
* [SeededReduction.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SeededReduction.lean): Deployed seeded success of the clocked Paper 2 solver
* [SetupTape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SetupTape.lean): Separating solver input from raw replies after the Module-SIS matrix load
* [SolverCost.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/SolverCost.lean): Solver work under the deployed and programmed word oracles
* [Tape.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Tape.lean): Finite random tapes for the DR-011 auxiliary oracle
* [TapeLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/TapeLoader.lean): Loading the Paper 2 machine and its solver coins from one framed input
* [TapeReturn.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/TapeReturn.lean): Returning a physical solver answer to both halves of the outer query tape
* [UniformCall.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/UniformCall.lean): One physical matrix solver call for all reply widths
* [VectorOutput.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/VectorOutput.lean): Finite-machine projection of tagged Module-SIS evidence to coefficient words
* [VectorWriter.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/VectorWriter.lean): A finite machine for the full Paper 2 indexed Module-SIS witness
* [WidthBase.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthBase.lean): Computing the Paper 2 width base on the public input stack
* [WidthLoader.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthLoader.lean): Initializing the reply-width stack from the Paper 2 reduction input
* [WidthPower.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthPower.lean): Constructing the Paper 2 reply width by unary multiplication
* [WidthSymbols.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WidthSymbols.lean): Computing reply width on a tape with explicit blanks
* [Witness.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/Witness.lean): Reading the integer Module-SIS answer from a canonical solver output
* [WitnessWriter.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/WitnessWriter.lean): Conversion from v1 coefficient words to Paper 2 indexed integer answers

`ProtogaLattice/Proofs/IVC/Verifier/Key/Poseidon/`

* [Permutation.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Poseidon/Permutation.lean): The 30-round Poseidon2 permutation used by the v1 public-parameter digest

`ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/`

* [Entry.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/Entry.lean): Computing a serialized DR-011 key entry from its seed and indices
* [EntryComparison.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/EntryComparison.lean): Comparing one public-seed DR-011 entry with an independent uniform matrix
* [Matrix.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Seeded/Matrix.lean): The complete DR-011 commitment matrix in row-major order

`ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/`

* [Hash.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/Hash.lean): SHAKE256 of the DR-011 tag frames from the two encoded word counts
* [Reduce.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/Reduce.lean): Reducing each little-endian SHAKE256 tag word in the v1 field
* [Root.lean](ProtogaLattice/Proofs/IVC/Verifier/Key/Tag/Root.lean): The Poseidon2 initial state from the DR-011 public parameter pattern

`ProtogaLattice/Proofs/IVC/Verifier/Registered/`

* [RegisteredDeterministic.lean](ProtogaLattice/Proofs/IVC/Verifier/Registered/RegisteredDeterministic.lean): Deterministic applications in the registered kind-15 history game

`ProtogaLattice/Proofs/Nebula/Circuit/`

* [Encodings.lean](ProtogaLattice/Proofs/Nebula/Circuit/Encodings.lean): Field encodings of typed slots
* [JointLane.lean](ProtogaLattice/Proofs/Nebula/Circuit/JointLane.lean): A joint application and memory block on one v1 lane

`ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/`

* [HonestBlock.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestBlock.lean): A block of `n` honest whole-run calls
* [HonestRows.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestRows.lean): The honest whole-run witness satisfies the operation rows
* [HonestStep.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestStep.lean): The honest witness satisfies the whole-run step relation
* [HonestWitness.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/HonestWitness.lean): The honest witness of one whole-run step
* [JoinedComplete.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/JoinedComplete.lean): A reference execution as a checked step run of joined blocks and its close
* [RunComplete.lean](ProtogaLattice/Proofs/Nebula/Circuit/WholeRun/RunComplete.lean): A reference execution as a run of whole-run blocks

`ProtogaLattice/Proofs/Nebula/Fingerprint/`

* [Fingerprint.lean](ProtogaLattice/Proofs/Nebula/Fingerprint/Fingerprint.lean): The memory fingerprint and its bound
* [Packing.lean](ProtogaLattice/Proofs/Nebula/Fingerprint/Packing.lean): Packing a lane's bits and the slots' encodings
* [RetryAveraging.lean](ProtogaLattice/Proofs/Nebula/Fingerprint/RetryAveraging.lean): The second part of the fingerprint bound: records after the challenges

`ProtogaLattice/Proofs/Nebula/Memory/`

* [Batch.lean](ProtogaLattice/Proofs/Nebula/Memory/Batch.lean): Batched catalogs: several application rows in one step
* [Binding.lean](ProtogaLattice/Proofs/Nebula/Memory/Binding.lean): Scan memories and the binding of the memory chains
* [Consistency.lean](ProtogaLattice/Proofs/Nebula/Memory/Consistency.lean): Sequential consistency of one checked run and its converse
* [Determinism.lean](ProtogaLattice/Proofs/Nebula/Memory/Determinism.lean): DR-038. Determinism of memory from ordered requests
* [EventBinding.lean](ProtogaLattice/Proofs/Nebula/Memory/EventBinding.lean): The binding of catalog memory events to memory accesses
* [Hash.lean](ProtogaLattice/Proofs/Nebula/Memory/Hash.lean): The record chains over an abstract hash and their binding
* [JointRows.lean](ProtogaLattice/Proofs/Nebula/Memory/JointRows.lean): Decoded slot constraints for exact memory
* [JointStatement.lean](ProtogaLattice/Proofs/Nebula/Memory/JointStatement.lean): Joint histories with bounded initial and terminal openings
* [Partial.lean](ProtogaLattice/Proofs/Nebula/Memory/Partial.lean): Replay with a partial terminal snapshot
* [Routing.lean](ProtogaLattice/Proofs/Nebula/Memory/Routing.lean): Waksman routing for exact memory
* [Scans.lean](ProtogaLattice/Proofs/Nebula/Memory/Scans.lean): Sequential consistency of the scans
* [SetupCheck.lean](ProtogaLattice/Proofs/Nebula/Memory/SetupCheck.lean): The memory setup check at the 120-bit target, and the gate's bits
* [Trace.lean](ProtogaLattice/Proofs/Nebula/Memory/Trace.lean): The reference execution's trace
* [Unified.lean](ProtogaLattice/Proofs/Nebula/Memory/Unified.lean): Exact memory routing in the application fold

`ProtogaLattice/Proofs/Nebula/Memory/WholeRun/`

* [Close.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Close.lean): The run link closed: a valid run and an accepted close are an accepted whole run
* [Completeness.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Completeness.lean): Completeness of the whole-run check
* [Game.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Game.lean): The whole-run challenge game and its bound
* [Link.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Link.lean): The whole-run step on the IVC: its state digest and the extracted run
* [Round.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Round.lean): The whole-run memory round
* [Soundness.lean](ProtogaLattice/Proofs/Nebula/Memory/WholeRun/Soundness.lean): Deterministic memory soundness of the whole-run check

`ProtogaLattice/Proofs/Security/Evidence/`

* [Lane.lean](ProtogaLattice/Proofs/Security/Evidence/Lane.lean): Primitive evidence for DR-018 A2 and A3
* [TabulatedAdvantage.lean](ProtogaLattice/Proofs/Security/Evidence/TabulatedAdvantage.lean): Primitive and extractor budgets with explicit instruction tables
* [TerminalProfileLimit.lean](ProtogaLattice/Proofs/Security/Evidence/TerminalProfileLimit.lean): Framed state-hash security at the adaptive terminal reporter budget

`ProtogaLattice/Proofs/Security/ModuleSIS/`

* [BreakOnly.lean](ProtogaLattice/Proofs/Security/ModuleSIS/BreakOnly.lean): Witness recovery charged to the seeded Module-SIS table
* [Coefficients.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Coefficients.lean): Coefficient form of a v1 Module-SIS report
* [Coins.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Coins.lean): Random-bit budget for one uniform-matrix oracle call in Paper 2, Theorem 10.2
* [FixedSetupEvidenceLimit.lean](ProtogaLattice/Proofs/Security/ModuleSIS/FixedSetupEvidenceLimit.lean): Seeded Module-SIS evidence at a finite-table budget
* [FixedSetupKernel.lean](ProtogaLattice/Proofs/Security/ModuleSIS/FixedSetupKernel.lean): Existence of a short vector for each fixed v1 commitment key

`ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/`

* [Constant.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/Constant.lean): Single-candidate success on v1 DR-011 keys
* [Coverage.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/Coverage.lean): Seed coverage of a fixed family of Module-SIS candidates
* [Family.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/Family.lean): A fixed short-vector family covering every DR-011 seed
* [PrefixLimit.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/PrefixLimit.lean): Seed-prefix storage and the v1 Module-SIS advantage
* [WordComparison.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Seeded/WordComparison.lean): Short Module-SIS families under the deployed and ideal DR-011 word laws

`ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/`

* [Bound.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/Bound.lean): Uniform rank-17 matrix bound for fixed Module-SIS candidates
* [Half.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/Half.lean): Uniform v1 matrices on arbitrary nonzero vectors
* [Units.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/Units.lean): Uniform v1 matrices on short nonzero vectors

`ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/`

* [Box.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Box.lean): Counting primitive integer vectors in a coefficient box
* [Existence.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Existence.lean): Bounded constant-column witnesses on one fixed uniform support
* [Minors.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Minors.lean): Integer minors of coefficient-bounded constant-column witnesses
* [Pair.lean](ProtogaLattice/Proofs/Security/ModuleSIS/Uniform/ConstantColumn/Pair.lean): Joint kernel probability for distinct primitive constant-column directions

`ProtogaLattice/Proofs/Security/Oracle/`

* [ChallengeSubtree.lean](ProtogaLattice/Proofs/Security/Oracle/ChallengeSubtree.lean): A regular subtree of accepted uniform challenge paths
* [Collision.lean](ProtogaLattice/Proofs/Security/Oracle/Collision.lean): ACK21's collision game and a capped search, counted
* [Computes.lean](ProtogaLattice/Proofs/Security/Oracle/Computes.lean): Functions of an oracle that a computation of bounded queries computes
* [CyclicCollision.lean](ProtogaLattice/Proofs/Security/Oracle/CyclicCollision.lean): Deterministic cyclic order for the second challenge of a public-coin rewind
* [FilteredPool.lean](ProtogaLattice/Proofs/Security/Oracle/FilteredPool.lean): Conditioning an ordered sample from a single filtered pool
* [FilteredPoolCount.lean](ProtogaLattice/Proofs/Security/Oracle/FilteredPoolCount.lean): Counting candidate pools with enough accepted words
* [Gated.lean](ProtogaLattice/Proofs/Security/Oracle/Gated.lean): DR-004's selector-gated constraint system
* [OracleSearch.lean](ProtogaLattice/Proofs/Security/Oracle/OracleSearch.lean): Oracle calls search the first successful trial on a bounded random tape
* [OrderedReplies.lean](ProtogaLattice/Proofs/Security/Oracle/OrderedReplies.lean): Ordered hits on fresh forward replies of a two-sided permutation oracle
* [PairwiseQueryCost.lean](ProtogaLattice/Proofs/Security/Oracle/PairwiseQueryCost.lean): Expected query cost of scanning pairwise independent retries
* [PairwiseRetry.lean](ProtogaLattice/Proofs/Security/Oracle/PairwiseRetry.lean): Generating pairwise independent retry indices from a short list of group elements
* [PairwiseSearch.lean](ProtogaLattice/Proofs/Security/Oracle/PairwiseSearch.lean): Failure probability of a block of pairwise independent retry queries
* [RangeProof.lean](ProtogaLattice/Proofs/Security/Oracle/RangeProof.lean): Definition 7: folding range proofs
* [RetryBins.lean](ProtogaLattice/Proofs/Security/Oracle/RetryBins.lean): Counting accepted draws in bins that have few accepting alternatives
* [RetryCost.lean](ProtogaLattice/Proofs/Security/Oracle/RetryCost.lean): Mean query cost of capped extraction
* [SelectedCheckpoint.lean](ProtogaLattice/Proofs/Security/Oracle/SelectedCheckpoint.lean): Replaying a two-way permutation run to the first query of a selected input
* [SequentialProbe.lean](ProtogaLattice/Proofs/Security/Oracle/SequentialProbe.lean): Early-exit scans with explicit query counts
* [Trace.lean](ProtogaLattice/Proofs/Security/Oracle/Trace.lean): Traces of a permutation's queries, and the backtracking and lookahead of a sponge's calls
* [Traced.lean](ProtogaLattice/Proofs/Security/Oracle/Traced.lean): A computation that returns its own trace, and a value read back from it
* [Tree.lean](ProtogaLattice/Proofs/Security/Oracle/Tree.lean): Trees of transcripts and the knowledge error of special-sound protocols
* [Warm.lean](ProtogaLattice/Proofs/Security/Oracle/Warm.lean): A computed function whose computation also makes chosen calls

`ProtogaLattice/Proofs/Security/Oracle/Keys/`

* [KeyOracleProgramming.lean](ProtogaLattice/Proofs/Security/Oracle/Keys/KeyOracleProgramming.lean): Programming DR-011 entries after a pre-seed oracle run

`ProtogaLattice/Proofs/Security/Seed/`

* [ConditionedEvidence.lean](ProtogaLattice/Proofs/Security/Seed/ConditionedEvidence.lean): Seed-conditional success of one evidence machine
* [LabelMass.lean](ProtogaLattice/Proofs/Security/Seed/LabelMass.lean): Counting repeated labels on two independent setup seeds
* [TableLimit.lean](ProtogaLattice/Proofs/Security/Seed/TableLimit.lean): Primitive hardness at the finite-table history budget

`ProtogaLattice/Proofs/Security/StateHash/`

* [Cardinality.lean](ProtogaLattice/Proofs/Security/StateHash/Cardinality.lean): The seed-independent collision family in the DR-018 A2 game
* [Comparison.lean](ProtogaLattice/Proofs/Security/StateHash/Comparison.lean): The deployed state hash and uniform functions on 17-word messages
* [FixedPairDensity.lean](ProtogaLattice/Proofs/Security/StateHash/FixedPairDensity.lean): Collisions of a fixed pair under a uniformly sampled function table
* [KeyedAccumulatorBreak.lean](ProtogaLattice/Proofs/Security/StateHash/KeyedAccumulatorBreak.lean): Polytime accumulator-digest bypass of the keyed framed state-hash game
* [Lane.lean](ProtogaLattice/Proofs/Security/StateHash/Lane.lean): DR-018 state digest for the deployed lane
* [Profile.lean](ProtogaLattice/Proofs/Security/StateHash/Profile.lean): An explicit profile admitting all constant A2 evidence strings of the required length
* [SeedLaw.lean](ProtogaLattice/Proofs/Security/StateHash/SeedLaw.lean): Setup seeds in the framed v1 state-hash evidence game
* [SplitStateHash.lean](ProtogaLattice/Proofs/Security/StateHash/SplitStateHash.lean): Split A2 compact history recovery separating keyed state from unkeyed accumulator collisions
* [StateRecordHash.lean](ProtogaLattice/Proofs/Security/StateHash/StateRecordHash.lean): DR-008 state binding on the canonical DR-018 field record
* [Table.lean](ProtogaLattice/Proofs/Security/StateHash/Table.lean): The full random table experiment for DR-018 A2

`ProtogaLattice/Proofs/Security/StateHash/Framing/`

* [KeyCoverage.lean](ProtogaLattice/Proofs/Security/StateHash/Framing/KeyCoverage.lean): Setup-key coverage in the framed DR-018 hash experiment
* [Projection.lean](ProtogaLattice/Proofs/Security/StateHash/Framing/Projection.lean): Physical projection of framed DR-018 collision reports

`ProtogaLattice/Proofs/Transcript/Code/`

* [Agreement.lean](ProtogaLattice/Proofs/Transcript/Code/Agreement.lean): Mutual correlated agreement: the trivial cases
* [AgreementInstance.lean](ProtogaLattice/Proofs/Transcript/Code/AgreementInstance.lean): The v1 agreement statement: its generator, its third-distance proof and its code
* [AgreementPairs.lean](ProtogaLattice/Proofs/Transcript/Code/AgreementPairs.lean): Mutual correlated agreement for pairs of words and of interleaved words
* [AgreementThird.lean](ProtogaLattice/Proofs/Transcript/Code/AgreementThird.lean): Mutual correlated agreement of every linear code within a third of its distance
* [BaseWord.lean](ProtogaLattice/Proofs/Transcript/Code/BaseWord.lean): The base-word lemma for the extension code
* [Distance.lean](ProtogaLattice/Proofs/Transcript/Code/Distance.lean): Distance, unique decoding and erasure correction
* [Extension.lean](ProtogaLattice/Proofs/Transcript/Code/Extension.lean): The extension code: the lift identity, its codewords and its distance
* [Extract.lean](ProtogaLattice/Proofs/Transcript/Code/Extract.lean): The code commitment: completeness and straight-line extraction of exact words
* [ExtractBound.lean](ProtogaLattice/Proofs/Transcript/Code/ExtractBound.lean): The code extractor over a uniform permutation
* [Interleave.lean](ProtogaLattice/Proofs/Transcript/Code/Interleave.lean): Interleaved codes keep the distance and correct erasures by rows
* [ReedSolomon.lean](ProtogaLattice/Proofs/Transcript/Code/ReedSolomon.lean): The Reed-Solomon code: distance, encoding and erasure correction

`ProtogaLattice/Proofs/Transcript/Code/Proximity/`

* [BerlekampWelch.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/BerlekampWelch.lean): Correlated agreement of Reed-Solomon codes within unique decoding
* [Bivariate.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/Bivariate.lean): Polynomials in two variables: rows, columns and a count for coprime pairs
* [Instance.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/Instance.lean): Mutual correlated agreement at v1's radius, proved
* [Line.lean](ProtogaLattice/Proofs/Transcript/Code/Proximity/Line.lean): From correlated agreement over lines to mutual correlated agreement

`ProtogaLattice/Proofs/Transcript/Duplex/`

* [Capacity.lean](ProtogaLattice/Proofs/Transcript/Duplex/Capacity.lean): Capacity collisions of a uniform permutation of sponge states
* [CompileTarget.lean](ProtogaLattice/Proofs/Transcript/Duplex/CompileTarget.lean): The error terms of a scheme compiled over one permutation
* [FreshForward.lean](ProtogaLattice/Proofs/Transcript/Duplex/FreshForward.lean): A sponge state's call entered the trace as a fresh forward query
* [IndexDraw.lean](ProtogaLattice/Proofs/Transcript/Duplex/IndexDraw.lean): Positions drawn from field elements
* [Layout.lean](ProtogaLattice/Proofs/Transcript/Duplex/Layout.lean): Recovering sponge operations from the clear-rate blocks of a fixed schedule
* [MultiBlock.lean](ProtogaLattice/Proofs/Transcript/Duplex/MultiBlock.lean): A squeeze of several blocks as one draw
* [PermOracle.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermOracle.lean): A uniform permutation queried both ways, and its escape bound
* [PermutationCheckpoint.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationCheckpoint.lean): Conditioning an adaptive two-way permutation query prefix on its revealed pairs
* [PermutationVisits.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationVisits.lean): Accumulated event mass over the queries of an adaptive permutation run
* [PermutationWalk.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationWalk.lean): Counting ideal permutation completions for a fixed sequence of fresh queries
* [PermutationWalkCapacity.lean](ProtogaLattice/Proofs/Transcript/Duplex/PermutationWalkCapacity.lean): Capacity collision probability during sequential forward permutation queries
* [RateSwap.lean](ProtogaLattice/Proofs/Transcript/Duplex/RateSwap.lean): Relabeling the rate at capacity-tagged permutation states
* [Separation.lean](ProtogaLattice/Proofs/Transcript/Duplex/Separation.lean): One permutation for the transcript and the tree: challenges and domain separation
* [Squeeze.lean](ProtogaLattice/Proofs/Transcript/Duplex/Squeeze.lean): The sponge's squeeze is a walk of its permutation
* [Trace.lean](ProtogaLattice/Proofs/Transcript/Duplex/Trace.lean): The duplex sponge's trace in the adding mode, and its backtracking

`ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/`

* [Calls.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Calls.lean): The compiled verifier's permutation calls
* [Codable.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Codable.lean): Codable games
* [CodecExists.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/CodecExists.lean): A game with finite messages and draws of a power size has a codec
* [Complete.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Complete.lean): Perfect completeness of a game compiled over the duplex sponge
* [Composed.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Composed.lean): The compiled game composed with a bound on its accepted runs
* [JointAux.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointAux.lean): The compiled game followed by a check of the adversary's own data
* [JointChecked.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointChecked.lean): The compiled game followed by a check on the same permutation
* [JointSound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointSound.lean): The compiled game against provers that query the same permutation
* [JointValue.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/JointValue.lean): The value of the provers with positions that query the permutation
* [Lazy.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Lazy.lean): A uniform permutation against independent uniform answers
* [LazyComp.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/LazyComp.lean): A potential that reads the rest of the computation
* [Node.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Node.lean): The node a sponge state names
* [OffTagHash.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/OffTagHash.lean): The sponge's hashes and a hash tree's paths query off the tag
* [SimBound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimBound.lean): The simulator bounds the computation it simulates
* [SimChain.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimChain.lean): The simulator's chain of draws gives the rate that `chain` reads
* [SimDraw.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimDraw.lean): The simulator's restoration at a draw gives uniform elements
* [SimScore.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimScore.lean): The score of a prover with coins, and the mean over the rates it holds back
* [SimSound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimSound.lean): The compiled verifier against one explicit interactive prover
* [SimStage.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/SimStage.lean): One answer of the simulator at the block of a site
* [Simulate.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Simulate.lean): The simulator of the compiled game
* [Simulator.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Simulator.lean): The simulator of a compiled verifier, as one prover with coins
* [Sound.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Sound.lean): The compiled game is as sound as its state-restoration experiment
* [Split.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Split.lean): A challenge read over several permutation answers
* [Sponge.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/Sponge.lean): The sponge's calls among known pairs
* [WireLength.lean](ProtogaLattice/Proofs/Transcript/Duplex/GameCompile/WireLength.lean): A codec with stated lengths, and the calls of the compiled verifier under it

`ProtogaLattice/Proofs/Transcript/Encoding/`

* [Law.lean](ProtogaLattice/Proofs/Transcript/Encoding/Law.lean): The law of a challenge decoded from five field elements
* [Spec.lean](ProtogaLattice/Proofs/Transcript/Encoding/Spec.lean): The byte interfaces are correct
* [SpongeOutput.lean](ProtogaLattice/Proofs/Transcript/Encoding/SpongeOutput.lean): Bytes and the sponge's output

`ProtogaLattice/Proofs/Transcript/FiatShamir/`

* [Permutation.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/Permutation.lean): Bijectivity of the v1 Poseidon2 block permutation
* [PermutationBlocks.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/PermutationBlocks.lean): Poseidon2 as a permutation of the blocks of the field
* [Spec.lean](ProtogaLattice/Proofs/Transcript/FiatShamir/Spec.lean): The transcript's bytes are unambiguous, and its samplers land in their sets

`ProtogaLattice/Proofs/Transcript/HashTree/`

* [Anatomy.lean](ProtogaLattice/Proofs/Transcript/HashTree/Anatomy.lean): The calls of one sponge hash
* [Closed.lean](ProtogaLattice/Proofs/Transcript/HashTree/Closed.lean): The reader's error in closed form
* [Complete.lean](ProtogaLattice/Proofs/Transcript/HashTree/Complete.lean): Completeness of the hash tree's authentication paths
* [Extract.lean](ProtogaLattice/Proofs/Transcript/HashTree/Extract.lean): The reader returns every leaf a verifying path opens
* [Game.lean](ProtogaLattice/Proofs/Transcript/HashTree/Game.lean): The reader's error over a uniform permutation
* [Reader.lean](ProtogaLattice/Proofs/Transcript/HashTree/Reader.lean): Reading a hash tree's leaves out of a trace of permutation queries
* [Root.lean](ProtogaLattice/Proofs/Transcript/HashTree/Root.lean): Recomputing the root of a hash tree: its result, its calls and its trace
* [RootCount.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootCount.lean): A commitment's leaf calls and node calls, counted
* [RootDistinct.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootDistinct.lean): A commitment's leaf calls and node calls, counted once for each content
* [RootLower.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootLower.lean): How few calls compute a tree's root
* [RootSensitive.lean](ProtogaLattice/Proofs/Transcript/HashTree/RootSensitive.lean): A root is sensitive at every call it makes on a collision-free oracle
* [Stable.lean](ProtogaLattice/Proofs/Transcript/HashTree/Stable.lean): The word under a root does not change once the root is fixed
* [StableBound.lean](ProtogaLattice/Proofs/Transcript/HashTree/StableBound.lean): The word under a root is stable over a uniform permutation
* [Unqueried.lean](ProtogaLattice/Proofs/Transcript/HashTree/Unqueried.lean): The reader on the adversary's queries alone

`ProtogaLattice/Spec/Accumulation/Hash/`

* [Agreement.lean](ProtogaLattice/Spec/Accumulation/Hash/Agreement.lean): The generator of the accumulation step's fold
* [CCS.lean](ProtogaLattice/Spec/Accumulation/Hash/CCS.lean): A CCS over `ℤ_q` as a system of polynomial equations
* [CertificateLog.lean](ProtogaLattice/Spec/Accumulation/Hash/CertificateLog.lean): A chain of certificates of the compiled accumulation step
* [ClaimGap.lean](ProtogaLattice/Spec/Accumulation/Hash/ClaimGap.lean): How far a claim is from true
* [Code.lean](ProtogaLattice/Spec/Accumulation/Hash/Code.lean): One code for the commitment and for the accumulation relation
* [Compiled.lean](ProtogaLattice/Spec/Accumulation/Hash/Compiled.lean): The accumulation step compiled to a non-interactive argument over one permutation
* [CompiledPath.lean](ProtogaLattice/Spec/Accumulation/Hash/CompiledPath.lean): The compiled step's path of the game, and the bad sets fixed at each squeeze
* [Decider.lean](ProtogaLattice/Spec/Accumulation/Hash/Decider.lean): The decider of hash-based accumulation
* [EquationSystem.lean](ProtogaLattice/Spec/Accumulation/Hash/EquationSystem.lean): Systems of polynomial equations and their bundled form
* [Extract.lean](ProtogaLattice/Spec/Accumulation/Hash/Extract.lean): The extractor of one step of hash-based accumulation
* [Family.lean](ProtogaLattice/Spec/Accumulation/Hash/Family.lean): Many instances of one system of polynomial equations, and padding to a power of two
* [Fields.lean](ProtogaLattice/Spec/Accumulation/Hash/Fields.lean): The base field and the challenge field
* [Game.lean](ProtogaLattice/Spec/Accumulation/Hash/Game.lean): One step of hash-based accumulation as a public-coin game
* [Instance.lean](ProtogaLattice/Spec/Accumulation/Hash/Instance.lean): The accumulation relation on a hash tree and a Reed-Solomon code
* [OnSystem.lean](ProtogaLattice/Spec/Accumulation/Hash/OnSystem.lean): A compiled step on another equation system, and with another transcript tag
* [PartialFold.lean](ProtogaLattice/Spec/Accumulation/Hash/PartialFold.lean): Partial folds of a family
* [PolyFn.lean](ProtogaLattice/Spec/Accumulation/Hash/PolyFn.lean): Polynomial functions of bounded degree in one variable
* [Prover.lean](ProtogaLattice/Spec/Accumulation/Hash/Prover.lean): The honest prover of one accumulation step, as a function
* [Relation.lean](ProtogaLattice/Spec/Accumulation/Hash/Relation.lean): The accumulation relation of hash-based accumulation
* [Rounds.lean](ProtogaLattice/Spec/Accumulation/Hash/Rounds.lean): The rounds of the two sum-checks of hash-based accumulation
* [SpotDecider.lean](ProtogaLattice/Spec/Accumulation/Hash/SpotDecider.lean): A spot-check decider for a hash accumulator
* [Step.lean](ProtogaLattice/Spec/Accumulation/Hash/Step.lean): The algebra of one step of hash-based accumulation
* [Verifier.lean](ProtogaLattice/Spec/Accumulation/Hash/Verifier.lean): The interactive verifier of one step of hash-based accumulation

`ProtogaLattice/Spec/Accumulation/Hash/Compiled/`

* [Prover.lean](ProtogaLattice/Spec/Accumulation/Hash/Compiled/Prover.lean): The honest prover of the compiled step, as a function

`ProtogaLattice/Spec/CCS/Encoding/`

* [Coeff.lean](ProtogaLattice/Spec/CCS/Encoding/Coeff.lean): DR-010: a CCS over `ℤ_q` on a committed digit witness
* [Public.lean](ProtogaLattice/Spec/CCS/Encoding/Public.lean): A CCS with public columns: the private CCS, the instance CCS and the verifier's term

`ProtogaLattice/Spec/CCS/Linearization/`

* [Linearize.lean](ProtogaLattice/Spec/CCS/Linearization/Linearize.lean): A CCS over a field and its polynomial

`ProtogaLattice/Spec/Compression/`

* [Accumulator.lean](ProtogaLattice/Spec/Compression/Accumulator.lean): What the runs' claims of the compression argument share
* [Argument.lean](ProtogaLattice/Spec/Compression/Argument.lean): Compression layer
* [Profile.lean](ProtogaLattice/Spec/Compression/Profile.lean): Akita commitment profiles for the six registered kind-15 key30 rows

`ProtogaLattice/Spec/Compression/Akita/Digits/`

* [Game.lean](ProtogaLattice/Spec/Compression/Akita/Digits/Game.lean): Uniform soundness of the Akita root digit-range check

`ProtogaLattice/Spec/Compression/Akita/Factorization/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Factorization/Relation.lean): Akita's equality-factored sumcheck round

`ProtogaLattice/Spec/Compression/Akita/Integer/`

* [Game.lean](ProtogaLattice/Spec/Compression/Akita/Integer/Game.lean): Uniform-challenge soundness of the terminal integer norm check

`ProtogaLattice/Spec/Compression/Akita/Openings/`

* [OpeningStatement.lean](ProtogaLattice/Spec/Compression/Akita/Openings/OpeningStatement.lean): The three ordered Akita claim groups for a registered kind-15 file

`ProtogaLattice/Spec/Compression/Akita/Recursive/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Recursive/Relation.lean): Public Stage 2 terms of the first recursive key30 child

`ProtogaLattice/Spec/Compression/Akita/Recursive/Matrix/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Recursive/Matrix/Relation.lean): Ordinary relation-matrix terms at the first recursive cubic endpoint

`ProtogaLattice/Spec/Compression/Akita/RingSwitch/`

* [Geometry.lean](ProtogaLattice/Spec/Compression/Akita/RingSwitch/Geometry.lean): Root quotient-lift geometry and pooled challenge sizes
* [Protocol.lean](ProtogaLattice/Spec/Compression/Akita/RingSwitch/Protocol.lean): Root ring-switch point replay

`ProtogaLattice/Spec/Compression/Akita/StageOne/`

* [Protocol.lean](ProtogaLattice/Spec/Compression/Akita/StageOne/Protocol.lean): Accepted root digit-range leaf

`ProtogaLattice/Spec/Compression/Akita/StageThree/`

* [Protocol.lean](ProtogaLattice/Spec/Compression/Akita/StageThree/Protocol.lean): Ordinary root setup sumcheck, from the Stage 2 witness to the setup-prefix evaluation

`ProtogaLattice/Spec/Compression/Akita/StageTwo/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/StageTwo/Relation.lean): Akita's Stage 2 relation for the coefficient-packing, infinity-norm route

`ProtogaLattice/Spec/Compression/Akita/Successor/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Successor/Relation.lean): Akita's root successor commitment and ring-switch challenge

`ProtogaLattice/Spec/Compression/Akita/Terminal/Relation/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Akita/Terminal/Relation/Relation.lean): Raw level-six relation and evaluation-trace rows

`ProtogaLattice/Spec/Compression/Argument/`

* [Relation.lean](ProtogaLattice/Spec/Compression/Argument/Relation.lean): The aggregate relation at the challenges of a kind-15 file
* [Syntax.lean](ProtogaLattice/Spec/Compression/Argument/Syntax.lean): The complete kind-15 aggregate argument syntax

`ProtogaLattice/Spec/Compression/Commit/`

* [Protocol.lean](ProtogaLattice/Spec/Compression/Commit/Protocol.lean): A protocol with committed tables: the ideal game and the committed game

`ProtogaLattice/Spec/Compression/Game/`

* [Game.lean](ProtogaLattice/Spec/Compression/Game/Game.lean): A public-coin game against an adaptive prover
* [Law.lean](ProtogaLattice/Spec/Compression/Game/Law.lean): The law of a game's outcome under a strategy
* [Restoration.lean](ProtogaLattice/Spec/Compression/Game/Restoration.lean): The state-restoration experiment of a game

`ProtogaLattice/Spec/Compression/Run/`

* [Statement.lean](ProtogaLattice/Spec/Compression/Run/Statement.lean): Registered run statements in the kind-15 prefix

`ProtogaLattice/Spec/Compression/Transcript/`

* [Schedule.lean](ProtogaLattice/Spec/Compression/Transcript/Schedule.lean): The transcript schedule of the standard kind-15 argument

`ProtogaLattice/Spec/Compression/Transfer/`

* [Lane.lean](ProtogaLattice/Spec/Compression/Transfer/Lane.lean): False-history experiment for a compressed v1 final proof

`ProtogaLattice/Spec/Compression/Verifier/`

* [Game.lean](ProtogaLattice/Spec/Compression/Verifier/Game.lean): The compression verifier as a public-coin game
* [Model.lean](ProtogaLattice/Spec/Compression/Verifier/Model.lean): The compression argument as data

`ProtogaLattice/Spec/FPrime/`

* [Transition.lean](ProtogaLattice/Spec/FPrime/Transition.lean): The augmented transition for a single application function

`ProtogaLattice/Spec/Folding/Boot/`

* [Basic.lean](ProtogaLattice/Spec/Folding/Boot/Basic.lean): PGL-Boot: the verifier of Figure 3, completeness and deterministic soundness

`ProtogaLattice/Spec/Folding/DigitReset/`

* [Digits.lean](ProtogaLattice/Spec/Folding/DigitReset/Digits.lean): Balanced ternary splitting and witness bounds for a 64-fold interval

`ProtogaLattice/Spec/Folding/Lane/`

* [Acc.lean](ProtogaLattice/Spec/Folding/Lane/Acc.lean): DR-030: the stacked accumulator on the lane cube
* [FrontEnd.lean](ProtogaLattice/Spec/Folding/Lane/FrontEnd.lean): DR-030: the stacked front end on the lane cube
* [Refresh.lean](ProtogaLattice/Spec/Folding/Lane/Refresh.lean): The refresh front end on the lane cube: range-checked children at a radix
* [RefreshStep.lean](ProtogaLattice/Spec/Folding/Lane/RefreshStep.lean): The refresh step on the lane cube: range-checked children, then one fold of `K + 1` inputs
* [Schedule.lean](ProtogaLattice/Spec/Folding/Lane/Schedule.lean): DR-030: the run on the lane cube, the honest prover's tree and run, complete
* [Step.lean](ProtogaLattice/Spec/Folding/Lane/Step.lean): DR-030: the stacked step on the lane cube

`ProtogaLattice/Spec/Folding/Merged/`

* [Acc.lean](ProtogaLattice/Spec/Folding/Merged/Acc.lean): DR-015: the accumulator with a carried point
* [FrontEnd.lean](ProtogaLattice/Spec/Folding/Merged/FrontEnd.lean): DR-015: one sum-check for Π_NC, Π_CCS and the accumulator's claims

`ProtogaLattice/Spec/Folding/PGLFold/`

* [Verifier.lean](ProtogaLattice/Spec/Folding/PGLFold/Verifier.lean): PGL-Fold: the verifier of Figure 2

`ProtogaLattice/Spec/Folding/SlackFold/`

* [Basic.lean](ProtogaLattice/Spec/Folding/SlackFold/Basic.lean): DR-001: PGL-Fold with a homogenizing slack, completeness and deterministic soundness

`ProtogaLattice/Spec/Folding/Stack/`

* [Acc.lean](ProtogaLattice/Spec/Folding/Stack/Acc.lean): The stacked accumulator: one claim in `R ⊗ E` under ring multipliers
* [FrontEnd.lean](ProtogaLattice/Spec/Folding/Stack/FrontEnd.lean): The stacked step's front end: the merged sum-check, then one claim per instance
* [Schedule.lean](ProtogaLattice/Spec/Folding/Stack/Schedule.lean): The stacked step's run: the honest prover's tree and run, complete
* [Step.lean](ProtogaLattice/Spec/Folding/Stack/Step.lean): The stacked step: the stacked front end, then DR-001's fold at degree `1` on the stacked rows

`ProtogaLattice/Spec/Folding/TwoSlot/`

* [ReverseStages.lean](ProtogaLattice/Spec/Folding/TwoSlot/ReverseStages.lean): Reverse-walk visits and stage failure events
* [Schedule.lean](ProtogaLattice/Spec/Folding/TwoSlot/Schedule.lean): SuperNeo's two-slot schedule and refresh of the refresh slot
* [SchedulePending.lean](ProtogaLattice/Spec/Folding/TwoSlot/SchedulePending.lean): The pending fresh instances of each kind under the two-slot schedule

`ProtogaLattice/Spec/Folding/V1/`

* [Schedule.lean](ProtogaLattice/Spec/Folding/V1/Schedule.lean): Schedules of folds and boots
* [Step.lean](ProtogaLattice/Spec/Folding/V1/Step.lean): Corollary 1: a range proof on each fresh input, then DR-001's fold

`ProtogaLattice/Spec/IVC/Compiler/`

* [CCS.lean](ProtogaLattice/Spec/IVC/Compiler/CCS.lean): Reversible arithmetic CCS for HyperNova Definition 12
* [Model.lean](ProtogaLattice/Spec/IVC/Compiler/Model.lean): Uniform field-circuit compiler and update cost experiments
* [Public.lean](ProtogaLattice/Spec/IVC/Compiler/Public.lean): HyperNova Definition 12 public-instance encoding for four-word state transitions

`ProtogaLattice/Spec/IVC/Scheme/`

* [Construction2.lean](ProtogaLattice/Spec/IVC/Scheme/Construction2.lean): HyperNova's Construction 2 for one function, and DR-018's knowledge statement
* [DirectClose.lean](ProtogaLattice/Spec/IVC/Scheme/DirectClose.lean): The direct close of variant R at the abstract level
* [Experiment.lean](ProtogaLattice/Spec/IVC/Scheme/Experiment.lean): A game's draws as an adversary's uniform tape
* [Readings.lean](ProtogaLattice/Spec/IVC/Scheme/Readings.lean): Extraction from a reading of every step
* [StackV1.lean](ProtogaLattice/Spec/IVC/Scheme/StackV1.lean): The IVC's state hash pattern and its reasons to reject
* [Targets.lean](ProtogaLattice/Spec/IVC/Scheme/Targets.lean): DR-018's targets over the step on the lane cube in one slot
* [TwoSlot.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlot.lean): The two-slot IVC as an instance of Construction 2
* [TwoSlotCertificate.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotCertificate.lean): The two-slot IVC with a certificate log: the final verifier of variant L
* [TwoSlotCertificateRange.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotCertificateRange.lean): In-range collisions and the extractor of variant L as a function of the trace
* [TwoSlotHonestLog.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotHonestLog.lean): The honest prover's certificate log
* [TwoSlotIdealAbstract.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotIdealAbstract.lean): The ideal scheme of variant R at the abstract level, with the minimal final verifier
* [TwoSlotR.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotR.lean): Variant R of the two-slot IVC: the state, the hashes, the transitions and the final verifiers
* [TwoSlotRDirectClose.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRDirectClose.lean): Variant R: the direct close, its two final verifiers and its honest prover
* [TwoSlotRProver.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRProver.lean): Variant R: the honest certifier and the number of refresh folds
* [TwoSlotRProverExplicit.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRProverExplicit.lean): Variant R: the honest prover as a function
* [TwoSlotRSlotCompression.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRSlotCompression.lean): Variant R: the compression argument in place of the two lattice slot witnesses
* [TwoSlotRTags.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotRTags.lean): The capacities of a certificate's hashes in variant R
* [TwoSlotV1.lean](ProtogaLattice/Spec/IVC/Scheme/TwoSlotV1.lean): The two-slot IVC over the light and the refresh step on the lane cube
* [V1.lean](ProtogaLattice/Spec/IVC/Scheme/V1.lean): DR-018's IVC over the step on the lane cube in one slot

`ProtogaLattice/Spec/Nebula/Memory/`

* [MemoryTrace.lean](ProtogaLattice/Spec/Nebula/Memory/MemoryTrace.lean): The memory-event model of the WASM relation's Rocq proof
* [Plan.lean](ProtogaLattice/Spec/Nebula/Memory/Plan.lean): The memory plan: its geometry, its images and their rules
* [Records.lean](ProtogaLattice/Spec/Nebula/Memory/Records.lean): The memory records: accesses, slots, tuples and multisets
* [Reference.lean](ProtogaLattice/Spec/Nebula/Memory/Reference.lean): The reference memory: cells, accesses, executions and snapshots
* [Rows.lean](ProtogaLattice/Spec/Nebula/Memory/Rows.lean): The memory rows of one step and their running products
* [Setup.lean](ProtogaLattice/Spec/Nebula/Memory/Setup.lean): The verifier setup of a memory check
* [SlotPlan.lean](ProtogaLattice/Spec/Nebula/Memory/SlotPlan.lean): The slot plan rules and the order of a row's events
* [WholeRun.lean](ProtogaLattice/Spec/Nebula/Memory/WholeRun.lean): The whole-run memory check: one open, the steps' operation slots, one close

`ProtogaLattice/Spec/Parameters/`

* [Binding.lean](ProtogaLattice/Spec/Parameters/Binding.lean): v1's binding route: the binding break's bound, its MSIS instance and the extractor's search
* [Knowledge.lean](ProtogaLattice/Spec/Parameters/Knowledge.lean): v1's knowledge errors: rounds, `Er(k; N)` and tree sizes
* [LaneSecurity.lean](ProtogaLattice/Spec/Parameters/LaneSecurity.lean): Knowledge errors and extraction for the interactive v1 lane fold
* [Memory.lean](ProtogaLattice/Spec/Parameters/Memory.lean): The memory geometries of the WASM sizes and their fingerprint bits at v1
* [ModuleSISGame.lean](ProtogaLattice/Spec/Parameters/ModuleSISGame.lean): Module-SIS experiment shared with Paper 2, Definition 10.1 and Theorem 10.2
* [Modulus.lean](ProtogaLattice/Spec/Parameters/Modulus.lean): v1's modulus: DR-022's prime `2^64 − 59`
* [Profile.lean](ProtogaLattice/Spec/Parameters/Profile.lean): v1's parameters: derived bounds, sizes, validity and the MSIS instances
* [Ring.lean](ProtogaLattice/Spec/Parameters/Ring.lean): v1's ring: `F_q[X]/(X^64 + 1)` over `2^64 − 59`, and Akita's rings `X^d + 1`
* [TwoSlot.lean](ProtogaLattice/Spec/Parameters/TwoSlot.lean): Norm bounds of the two-slot schedule at `T = 128` and cap `64`
* [V1.lean](ProtogaLattice/Spec/Parameters/V1.lean): v1's parameter profile

`ProtogaLattice/Spec/Security/Evidence/`

* [PrimitiveOutputCutoff.lean](ProtogaLattice/Spec/Security/Evidence/PrimitiveOutputCutoff.lean): Exact zero advantage below the minimum lengths of framed primitive evidence

`ProtogaLattice/Spec/Security/ModuleSIS/`

* [Experiment.lean](ProtogaLattice/Spec/Security/ModuleSIS/Experiment.lean): The stateless Module-SIS oracle on column-first coefficient matrices
* [FramedMSIS.lean](ProtogaLattice/Spec/Security/ModuleSIS/FramedMSIS.lean): Removing the application from canonical DR-018 A3 evidence
* [Oracle.lean](ProtogaLattice/Spec/Security/ModuleSIS/Oracle.lean): Uniform-matrix oracle success for Paper 2, Definition 10.1
* [Read.lean](ProtogaLattice/Spec/Security/ModuleSIS/Read.lean): Reading a Paper 2 integer witness from a solver's output tape
* [ReductionRun.lean](ProtogaLattice/Spec/Security/ModuleSIS/ReductionRun.lean): Shared raw-tape interface for the Paper 2 reduction and PGL machine
* [Reply.lean](ProtogaLattice/Spec/Security/ModuleSIS/Reply.lean): Framing raw solver bits for the fixed-width Paper 2 reply
* [Tapes.lean](ProtogaLattice/Spec/Security/ModuleSIS/Tapes.lean): The finite tape contents of a Paper 2 outer-machine step
* [Width.lean](ProtogaLattice/Spec/Security/ModuleSIS/Width.lean): Reading the Paper 2 reply width from the reduction's public input
* [Wire.lean](ProtogaLattice/Spec/Security/ModuleSIS/Wire.lean): Paper 2 integer witness encoding (formal-math, PaperDefs/Common/Encodings.lean)

`ProtogaLattice/Spec/Security/Oracle/`

* [Oracle.lean](ProtogaLattice/Spec/Security/Oracle/Oracle.lean): Adaptive oracle computations and the random oracle's escape bound

`ProtogaLattice/Spec/Security/Oracle/Keys/`

* [IdealKeyDistribution.lean](ProtogaLattice/Spec/Security/Oracle/Keys/IdealKeyDistribution.lean): Coupling the ideal DR-011 sampler to uniform coefficients
* [IdealKeyOracle.lean](ProtogaLattice/Spec/Security/Oracle/Keys/IdealKeyOracle.lean): DR-011 queries to one ideal SHAKE oracle
* [KeyOracleGame.lean](ProtogaLattice/Spec/Security/Oracle/Keys/KeyOracleGame.lean): DR-011 key access in VCVio

`ProtogaLattice/Spec/Security/StateHash/`

* [Domains.lean](ProtogaLattice/Spec/Security/StateHash/Domains.lean): Message lengths at the two DR-008 domains used by state-hash binding
* [FramedStateHash.lean](ProtogaLattice/Spec/Security/StateHash/FramedStateHash.lean): Canonical fields and output capacity for the framed DR-018 state-hash game
* [Ideal.lean](ProtogaLattice/Spec/Security/StateHash/Ideal.lean): The ideal-function comparison for DR-018 A2
* [KeyedStateHash.lean](ProtogaLattice/Spec/Security/StateHash/KeyedStateHash.lean): State-hash evidence tied to the setup used by reverse extraction

`ProtogaLattice/Spec/Transcript/Code/`

* [Agreement.lean](ProtogaLattice/Spec/Transcript/Code/Agreement.lean): Mutual correlated agreement
* [AgreementInstance.lean](ProtogaLattice/Spec/Transcript/Code/AgreementInstance.lean): Mutual correlated agreement at v1's radius
* [Basic.lean](ProtogaLattice/Spec/Transcript/Code/Basic.lean): Codes: distance, erasure correction and linear codes
* [Commit.lean](ProtogaLattice/Spec/Transcript/Code/Commit.lean): Committing an interleaved word in a hash tree
* [Extension.lean](ProtogaLattice/Spec/Transcript/Code/Extension.lean): The extension code of a linear code
* [Interleave.lean](ProtogaLattice/Spec/Transcript/Code/Interleave.lean): Interleaved codes
* [ReedSolomon.lean](ProtogaLattice/Spec/Transcript/Code/ReedSolomon.lean): The Reed-Solomon code on distinct points

`ProtogaLattice/Spec/Transcript/Duplex/`

* [GameCompile.lean](ProtogaLattice/Spec/Transcript/Duplex/GameCompile.lean): A public-coin game compiled over the duplex sponge
* [Model.lean](ProtogaLattice/Spec/Transcript/Duplex/Model.lean): DR-008's duplex sponge, as a computation that calls its permutation

`ProtogaLattice/Spec/Transcript/FiatShamir/`

* [Transcript.lean](ProtogaLattice/Spec/Transcript/FiatShamir/Transcript.lean): v1's Fiat–Shamir transcript: operations, frames, requests and samplers

`ProtogaLattice/Spec/Transcript/HashTree/`

* [Root.lean](ProtogaLattice/Spec/Transcript/HashTree/Root.lean): The root of a hash tree as a computation on the permutation
* [Tree.lean](ProtogaLattice/Spec/Transcript/HashTree/Tree.lean): A Merkle tree on DR-008's duplex sponge

`PGLToMathlib/Algebra/MvPolynomial/`

* [Grid.lean](PGLToMathlib/Algebra/MvPolynomial/Grid.lean): Polynomials that vanish on a grid of a sampling set
* [SchwartzZippel.lean](PGLToMathlib/Algebra/MvPolynomial/SchwartzZippel.lean): The Schwartz–Zippel lemma over sampling sets

`PGLToMathlib/Data/Fintype/`

* [Perm.lean](PGLToMathlib/Data/Fintype/Perm.lean): Permutations that extend a partial injection

`PGLToMathlib/Data/Int/`

* [Digits.lean](PGLToMathlib/Data/Int/Digits.lean): Signed and balanced digits of integers

`tests/Compression/`

* [CheckpointRegression.lean](tests/Compression/CheckpointRegression.lean): Checkpoint loss and rejection boundaries of the registered kind-15 verifier
* [CompressionAlgebra.lean](tests/Compression/CompressionAlgebra.lean): The compression algebra: ring equations at a point, batching and the committed key
* [CompressionGame.lean](tests/Compression/CompressionGame.lean): The compression games: public-coin games, state restoration and the sum-check
* [CompressionLane.lean](tests/Compression/CompressionLane.lean): The claims of the compression argument on the lane cube: soundness, completeness and the error at v1
* [CompressionLib.lean](tests/Compression/CompressionLib.lean): The compression libraries: cubes, roots, densities, sum-check rounds and logUp
* [CompressionVerifier.lean](tests/Compression/CompressionVerifier.lean): The compression verifier: its game and its soundness bound with ideal openings
* [GameCompile.lean](tests/Compression/GameCompile.lean): The compile theorem at a game of one message and one challenge
* [GameCompileComposed.lean](tests/Compression/GameCompileComposed.lean): The composed bound of the compiled verifier at two rounds
* [GameCompileHandles.lean](tests/Compression/GameCompileHandles.lean): A codec for a game with finite messages, and the direct close's game with handles
* [GameCompileJoint.lean](tests/Compression/GameCompileJoint.lean): The compiled verifier and an event of its queries on one permutation, at two rounds
* [GameCompileNecessity.lean](tests/Compression/GameCompileNecessity.lean): The compile bound fails without the condition on the draws
* [GameCompileNumbers.lean](tests/Compression/GameCompileNumbers.lean): The compiled bound at `2^64` queries, runs of six draws and density `2^-119`
* [GameCompileRate8.lean](tests/Compression/GameCompileRate8.lean): The compile theorem at rate 8 and capacity 4
* [GameCompileSimulator.lean](tests/Compression/GameCompileSimulator.lean): The simulator's bound at a game of one challenge
* [GameCompileSimulatorRound.lean](tests/Compression/GameCompileSimulatorRound.lean): The simulator's bound at a game with a message, against an adversary that queries
* [OpeningAssumption.lean](tests/Compression/OpeningAssumption.lean): Regressions for the assumption on the opening argument
* [OpeningCanonicalCodes.lean](tests/Compression/OpeningCanonicalCodes.lean): Canonical codes of the committed game at the two toy protocols
* [PrivateCoin.lean](tests/Compression/PrivateCoin.lean): A run with a coin of the experiment's own is the run of no prover without coins

`tests/Exec/`

* [ExecBatch8.lean](tests/Exec/ExecBatch8.lean): Eight-column prepared evaluation batch audits
* [ExecBlockHistory.lean](tests/Exec/ExecBlockHistory.lean): Block witness search on a cyclic application and a one-step v1 application
* [ExecBoot.lean](tests/Exec/ExecBoot.lean): PGL-Boot and DR-004's repaired boot as an executable reference
* [ExecCCS.lean](tests/Exec/ExecCCS.lean): A CCS over `ℤ_q` as an executable reference: satisfaction, θ, the encoding and the public state
* [ExecChallenge.lean](tests/Exec/ExecChallenge.lean): DR-023's challenge decoder: known answers and its law
* [ExecChange.lean](tests/Exec/ExecChange.lean): DR-039. Three Starstream spends under the v1 lane protocol
* [ExecCircuit.lean](tests/Exec/ExecCircuit.lean): The circuit framework: rows `a · b + s⁷ = c`, the bridge to v1's CCS, and Poseidon2 re-proved in it
* [ExecDirectFile.lean](tests/Exec/ExecDirectFile.lean): DR-038 direct file framing and replay on registered v1 one-step lanes
* [ExecDirectFresh.lean](tests/Exec/ExecDirectFresh.lean): Direct-assignment fresh-only compression targets and axiom audit
* [ExecDuplex.lean](tests/Exec/ExecDuplex.lean): DR-008's duplex against the Python reference
* [ExecFiatShamir.lean](tests/Exec/ExecFiatShamir.lean): v1's Fiat–Shamir transcript
* [ExecFold.lean](tests/Exec/ExecFold.lean): DR-001's fold at `k = 1` as an executable reference
* [ExecGadgets.lean](tests/Exec/ExecGadgets.lean): The circuit framework's first gadgets: bits, tests, selection, decomposition, the sampler of `C`
* [ExecGolden.lean](tests/Exec/ExecGolden.lean): The Poseidon2 circuit, the setup and the golden vector
* [ExecHash.lean](tests/Exec/ExecHash.lean): SHAKE128 and SHAKE256 known-answer tests
* [ExecHeterogeneousFresh.lean](tests/Exec/ExecHeterogeneousFresh.lean): Joint extraction for the live create circuit dimensions
* [ExecJointBlock.lean](tests/Exec/ExecJointBlock.lean): Audit of the compiled joint memory block
* [ExecJointDirect.lean](tests/Exec/ExecJointDirect.lean): Joint execution from the direct opening
* [ExecJointLive.lean](tests/Exec/ExecJointLive.lean): One registered compression format per vector of joint step counts
* [ExecJointMemory.lean](tests/Exec/ExecJointMemory.lean): Exact memory in one bounded application run
* [ExecJointRegistration.lean](tests/Exec/ExecJointRegistration.lean): Security of compressed joint application blocks
* [ExecJointSecurity.lean](tests/Exec/ExecJointSecurity.lean): Audit of joint knowledge and soundness for compressed proof files
* [ExecLane.lean](tests/Exec/ExecLane.lean): DR-030's executable step on the lane cube
* [ExecLaneCircuit.lean](tests/Exec/ExecLaneCircuit.lean): DR-030's F′ on the lane cube: its gadgets
* [ExecLaneFPrime.lean](tests/Exec/ExecLaneFPrime.lean): `F'` on the lane cube, its IVC and its package: DR-030's unit H4
* [ExecLaneFinal.lean](tests/Exec/ExecLaneFinal.lean): The compressed final verifier and IVC knowledge with compressed final proofs on the lane cube
* [ExecLaneKernels.lean](tests/Exec/ExecLaneKernels.lean): The lane prover's kernels as Lean identities
* [ExecLaneRefresh.lean](tests/Exec/ExecLaneRefresh.lean): The executable refresh step on the lane cube
* [ExecMemory.lean](tests/Exec/ExecMemory.lean): Memory checking for Starstream's runs on the IVC: the circuit, its block and Rust's cells
* [ExecMemoryClose.lean](tests/Exec/ExecMemoryClose.lean): DR-037's close: its targets and the axiom audit of every theorem of the close block
* [ExecMemoryModel.lean](tests/Exec/ExecMemoryModel.lean): Memory checking's model for Starstream's runs: Nebula's soundness, its bound and its game
* [ExecMemoryRun.lean](tests/Exec/ExecMemoryRun.lean): DR-037's memory run on v1's IVC: a step run and its one-step close, extracted together
* [ExecMemoryRunComplete.lean](tests/Exec/ExecMemoryRunComplete.lean): DR-037's whole-run step, block and run, complete
* [ExecMemorySpans.lean](tests/Exec/ExecMemorySpans.lean): DR-037's spans: their targets and the axiom audit of every theorem of the spans
* [ExecMerged.lean](tests/Exec/ExecMerged.lean): DR-015's merged sum-check, executable: the round messages, the closed forms and the prover
* [ExecOrbit63.lean](tests/Exec/ExecOrbit63.lean): Axiom audits for the scaled dyadic commitment transform
* [ExecPieceInner.lean](tests/Exec/ExecPieceInner.lean): Checks for the linked create's inner CBOR fields
* [ExecPieceMetadata.lean](tests/Exec/ExecPieceMetadata.lean): Canonical create metadata decoder checks
* [ExecPieceWire.lean](tests/Exec/ExecPieceWire.lean): Checks for the linked create proof envelope
* [ExecPoseidon2.lean](tests/Exec/ExecPoseidon2.lean): Poseidon2 known-answer tests
* [ExecRange.lean](tests/Exec/ExecRange.lean): DR-003's range proof as an executable reference
* [ExecRq.lean](tests/Exec/ExecRq.lean): The executable ring `R_q` and its byte interfaces
* [ExecRunCreate.lean](tests/Exec/ExecRunCreate.lean): DR-037's whole-run create: its frame of any number of runs and the axiom audit of its theorems
* [ExecTwoSlotReader.lean](tests/Exec/ExecTwoSlotReader.lean): Executable checks for slot selection, rejection and a refresh of the refresh slot

`tests/Meta/`

* [AccVerifierCompleteAxioms.lean](tests/Meta/AccVerifierCompleteAxioms.lean): Axiom audit for the completeness of the compiled accumulation verifier's circuit
* [AccVerifierSoundAxioms.lean](tests/Meta/AccVerifierSoundAxioms.lean): Axiom audit for the soundness of the compiled accumulation verifier's circuit
* [AccumulationAgreementAxioms.lean](tests/Meta/AccumulationAgreementAxioms.lean): Axiom audit for the agreement lemmas of the accumulation step's knowledge soundness
* [AccumulationCompiledAxioms.lean](tests/Meta/AccumulationCompiledAxioms.lean): Axiom audit for the compiled accumulation step
* [AccumulationCompiledBridgeAxioms.lean](tests/Meta/AccumulationCompiledBridgeAxioms.lean): Axiom audit for the path and the squeeze-event bridge of the compiled accumulation step
* [AccumulationCompiledCountAxioms.lean](tests/Meta/AccumulationCompiledCountAxioms.lean): Axiom audit for the counting side of the compiled accumulation step
* [AccumulationCompiledParseAxioms.lean](tests/Meta/AccumulationCompiledParseAxioms.lean): Axiom audit for the parsing of the compiled accumulation step's transcript
* [AccumulationCompiledPathAxioms.lean](tests/Meta/AccumulationCompiledPathAxioms.lean): Axiom audit for the squeeze events of the compiled accumulation step
* [AccumulationCompiledSoundAxioms.lean](tests/Meta/AccumulationCompiledSoundAxioms.lean): Axiom audit for the knowledge soundness of the compiled accumulation step
* [AccumulationDensitiesAxioms.lean](tests/Meta/AccumulationDensitiesAxioms.lean): Axiom audit for the stand-alone density lemmas of the hash accumulation step
* [AccumulationGameAxioms.lean](tests/Meta/AccumulationGameAxioms.lean): Axiom audit for the game of one step of hash-based accumulation
* [AccumulationJoinAxioms.lean](tests/Meta/AccumulationJoinAxioms.lean): Axiom audit for the join of the code commitment and the accumulation relation
* [AccumulationRelationAxioms.lean](tests/Meta/AccumulationRelationAxioms.lean): Axiom audit for the relations of hash-based accumulation
* [AccumulationRoundsAxioms.lean](tests/Meta/AccumulationRoundsAxioms.lean): Axiom audit for the round functions of the two sum-checks of hash-based accumulation
* [AccumulationSoundAxioms.lean](tests/Meta/AccumulationSoundAxioms.lean): Axiom audit for the knowledge soundness of one step of hash-based accumulation
* [AdaptiveSecurityAxioms.lean](tests/Meta/AdaptiveSecurityAxioms.lean): Axiom checks for the adaptive fold and history security games
* [AdaptiveSecurityStageAxioms.lean](tests/Meta/AdaptiveSecurityStageAxioms.lean): Axiom checks for adaptive fold and history lemmas, part 2
* [AuditNegative.lean](tests/Meta/AuditNegative.lean): What `#audit_axioms` rejects
* [AxiomAudit.lean](tests/Meta/AxiomAudit.lean): The fail-closed axiom audit command
* [CanonicalCodesAxioms.lean](tests/Meta/CanonicalCodesAxioms.lean): Axiom audit for the canonical codes and the composition of bounded machines
* [CertificateLongRunAxioms.lean](tests/Meta/CertificateLongRunAxioms.lean): Axiom audit for the certificate log and the long runs of the two-slot IVC under variant L
* [CloseConsistencyAxioms.lean](tests/Meta/CloseConsistencyAxioms.lean): Axiom audit for the accumulator's claims as one form in its coefficients and one opening
* [CloseConsistencyV1Axioms.lean](tests/Meta/CloseConsistencyV1Axioms.lean): Axiom audit for the check on the two tables at v1
* [CloseLaneAxioms.lean](tests/Meta/CloseLaneAxioms.lean): Axiom audit for the closing lane of variant R: its meaning, its size and the variant's hashes
* [CodeCommitmentAxioms.lean](tests/Meta/CodeCommitmentAxioms.lean): Axiom audit for linear codes, the interleaved code commitment and its extractor
* [CompileGroundworkAxioms.lean](tests/Meta/CompileGroundworkAxioms.lean): Axiom audit for the permutation-model groundwork of the Fiat-Shamir compilation
* [CompressedOpeningAxioms.lean](tests/Meta/CompressedOpeningAxioms.lean): Axiom checks for the Akita compressed opening verifier and soundness proofs
* [CoordinateClaimAxioms.lean](tests/Meta/CoordinateClaimAxioms.lean): Axiom audit for the coordinate claim: the tower, the subfield sum-check and the reduction
* [CorrelatedAgreementAxioms.lean](tests/Meta/CorrelatedAgreementAxioms.lean): Axiom audit for correlated agreement of Reed-Solomon codes within unique decoding
* [CubeCellsNonVacuity.lean](tests/Meta/CubeCellsNonVacuity.lean): Non-vacuity of the cube members' completeness
* [DirectCloseAccHonestAxioms.lean](tests/Meta/DirectCloseAccHonestAxioms.lean): Axiom audit for the honest prover of the direct close past the first refresh
* [DirectCloseAccSetupAxioms.lean](tests/Meta/DirectCloseAccSetupAxioms.lean): Axiom audit for the register and the setup of the direct close past the first refresh
* [DirectCloseAccumulatedAxioms.lean](tests/Meta/DirectCloseAccumulatedAxioms.lean): Axiom audit for the accumulator digests of a claim whose extraction is a history, and for
* [DirectCloseArguedAxioms.lean](tests/Meta/DirectCloseArguedAxioms.lean): Axiom audit for the final composition around any argument with public rounds
* [DirectCloseAxioms.lean](tests/Meta/DirectCloseAxioms.lean): Axiom audit for the direct close of variant R
* [DirectCloseCubedAxioms.lean](tests/Meta/DirectCloseCubedAxioms.lean): Axiom audit for the cube members, the second register and the count with cube members
* [DirectCloseFreeAxioms.lean](tests/Meta/DirectCloseFreeAxioms.lean): Axiom audit for the paths of a game, the main sum-check on two committed tables along a
* [DirectCloseHiddenAxioms.lean](tests/Meta/DirectCloseHiddenAxioms.lean): Axiom audit for the register that keeps each accumulator's points committed
* [DirectCloseHiddenHonestAxioms.lean](tests/Meta/DirectCloseHiddenHonestAxioms.lean): Axiom audit for the honest table of the register that keeps the points committed
* [DirectCloseHiddenSharedAxioms.lean](tests/Meta/DirectCloseHiddenSharedAxioms.lean): Axiom audit for the register with committed points and each `D` named once
* [DirectCloseHiddenSolvedAxioms.lean](tests/Meta/DirectCloseHiddenSolvedAxioms.lean): Axiom audit for the register whose message leaves out the values its last check is
* [DirectCloseHiddenSplitAxioms.lean](tests/Meta/DirectCloseHiddenSplitAxioms.lean): Axiom audit for the register with each `µ` named with its word and three elements in
* [DirectCloseHonestAxioms.lean](tests/Meta/DirectCloseHonestAxioms.lean): Axiom audit for the honest prover of the register of the direct close with drawn positions
* [DirectCloseIdealLaneAxioms.lean](tests/Meta/DirectCloseIdealLaneAxioms.lean): Axiom audit for the ideal closing lane of the direct close
* [DirectCloseModePin.lean](tests/Meta/DirectCloseModePin.lean): The mode of the closing lane: the five claims of the register in the deployed mode
* [DirectCloseMovedAxioms.lean](tests/Meta/DirectCloseMovedAxioms.lean): Axiom audit for the register with committed points on a rearranged table
* [DirectClosePairMainAxioms.lean](tests/Meta/DirectClosePairMainAxioms.lean): Axiom audit for the main sum-check on two committed tables and the committed tables of
* [DirectClosePastRefreshAxioms.lean](tests/Meta/DirectClosePastRefreshAxioms.lean): Axiom audit for the register with cubes past the first refresh
* [DirectCloseRegisterAxioms.lean](tests/Meta/DirectCloseRegisterAxioms.lean): Axiom audit for the closing lane in the register of the direct close
* [DirectCloseSetupAxioms.lean](tests/Meta/DirectCloseSetupAxioms.lean): Axiom audit for the register and the setup of the direct close with drawn positions
* [DirectCloseSimulatorAxioms.lean](tests/Meta/DirectCloseSimulatorAxioms.lean): Axiom audit for the simulator behind the compiled direct-close verifier
* [DirectCloseSolvedEveryAxioms.lean](tests/Meta/DirectCloseSolvedEveryAxioms.lean): Axiom audit for the lift of every prover of the game around an argument, and of a register with a reduced message
* [DirectCloseSolvedMovedAxioms.lean](tests/Meta/DirectCloseSolvedMovedAxioms.lean): Axiom audit for the register with every reduction of its message on a rearranged table
* [DirectCloseWitnessAxioms.lean](tests/Meta/DirectCloseWitnessAxioms.lean): Axiom audit for the witnesses of the final proof's table game
* [EncodeWeightsAxioms.lean](tests/Meta/EncodeWeightsAxioms.lean): Axiom audit for the claims on a codeword as linear forms in its message
* [ExecIVCAxioms.lean](tests/Meta/ExecIVCAxioms.lean): Axiom checks for Exec.IVC and Protocols.IVC lemmas
* [ExistsImplicationLint.lean](tests/Meta/ExistsImplicationLint.lean): Implications under an existential
* [ExplicitAudit.lean](tests/Meta/ExplicitAudit.lean): The fail-closed audit of explicit definitions
* [ExplicitAuditNegative.lean](tests/Meta/ExplicitAuditNegative.lean): What `#audit_explicit` rejects
* [FinalAlignedInstanceAxioms.lean](tests/Meta/FinalAlignedInstanceAxioms.lean): Axiom audit for the chain to an instance of the milestone for the final register
* [FinalArguedInstanceAxioms.lean](tests/Meta/FinalArguedInstanceAxioms.lean): Axiom audit for the truncated-table instance around any argument with public rounds
* [FinalCompositionAxioms.lean](tests/Meta/FinalCompositionAxioms.lean): Axiom audit for the final verifier and the conditional end-to-end bound
* [FinalHonestAxioms.lean](tests/Meta/FinalHonestAxioms.lean): Axiom audit for the honest families of the final composition
* [FinalKeyedAxioms.lean](tests/Meta/FinalKeyedAxioms.lean): Axiom audit for the keyed codes of the table game and the codes that extend others
* [FinalLevelAxioms.lean](tests/Meta/FinalLevelAxioms.lean): Axiom audit for the level and the numbers of the milestone of the final composition
* [FinalMilestoneAxioms.lean](tests/Meta/FinalMilestoneAxioms.lean): Axiom audit for the repaired milestone of the final composition
* [FinalPlanAxioms.lean](tests/Meta/FinalPlanAxioms.lean): Axiom audit for the plans of the games and the honest prover that plays them
* [FinalSeparatedAxioms.lean](tests/Meta/FinalSeparatedAxioms.lean): Axiom audit for the milestone with the honest machines at profiles of their own, and
* [FinalWitnessAxioms.lean](tests/Meta/FinalWitnessAxioms.lean): Axiom audit for the maps of game trees and the instance of the final composition
* [FreeObjectLint.lean](tests/Meta/FreeObjectLint.lean): Hypotheses on a free object
* [FreeRegisterAxioms.lean](tests/Meta/FreeRegisterAxioms.lean): Axiom audit for the game on any first table as the game of a register
* [GameCompileAxioms.lean](tests/Meta/GameCompileAxioms.lean): Axiom audit for the compilation of a public-coin game over the duplex sponge
* [GameCompileSimulatorAxioms.lean](tests/Meta/GameCompileSimulatorAxioms.lean): Axiom audit for the simulator of a compiled verifier as one prover with coins
* [HashTreeAxioms.lean](tests/Meta/HashTreeAxioms.lean): Axiom audit for the hash tree on the sponge and its straight-line reader
* [HistoryPhysicalAxioms.lean](tests/Meta/HistoryPhysicalAxioms.lean): Axiom checks for one-fold extraction on the physical permutation
* [HistoryReplayReductionAxioms.lean](tests/Meta/HistoryReplayReductionAxioms.lean): Axiom checks for clear-file history replay and recovery
* [HistoryStackingAxioms.lean](tests/Meta/HistoryStackingAxioms.lean): Axiom checks for the physical stacking challenge and its full-output retries
* [KeyAndFoldCostAxioms.lean](tests/Meta/KeyAndFoldCostAxioms.lean): Axiom checks for the finite machines used by the v1 cost claims
* [LaneRefreshAxioms.lean](tests/Meta/LaneRefreshAxioms.lean): Axiom audit for the refresh step on the lane cube
* [LaneRefreshExecAxioms.lean](tests/Meta/LaneRefreshExecAxioms.lean): Axiom audit for the non-interactive refresh step on the lane cube
* [NonVacuity.lean](tests/Meta/NonVacuity.lean): Non-vacuity of the soundness targets
* [Notation.lean](tests/Meta/Notation.lean): Notation shared by the test files
* [OpeningArgumentAxioms.lean](tests/Meta/OpeningArgumentAxioms.lean): Axiom audit for the assumption on the opening argument
* [PremiseAudit.lean](tests/Meta/PremiseAudit.lean): Claims theorem and premise audit command
* [PremiseCensus.lean](tests/Meta/PremiseCensus.lean): Explicit claims and their checked premise list
* [ProfileReductionAxioms.lean](tests/Meta/ProfileReductionAxioms.lean): Axiom checks for security reductions and machine costs
* [RStepAxioms.lean](tests/Meta/RStepAxioms.lean): Axiom audit for the step circuits of variant R
* [RStepIdealAxioms.lean](tests/Meta/RStepIdealAxioms.lean): Axiom audit for the ideal step circuits of variant R
* [RecursiveUpdateAxioms.lean](tests/Meta/RecursiveUpdateAxioms.lean): Axiom checks for recursive update machines
* [SimulatorFollowupsAxioms.lean](tests/Meta/SimulatorFollowupsAxioms.lean): Axiom audit for the simulator's bound at variant R's sizes, its numbers and its test
* [SpotDeciderAxioms.lean](tests/Meta/SpotDeciderAxioms.lean): Axiom audit for the spot-check decider of a hash accumulator
* [StatementLint.lean](tests/Meta/StatementLint.lean): Statement linters and their report
* [StatementLintTest.lean](tests/Meta/StatementLintTest.lean): What the statement linters report
* [StructurePropFieldLint.lean](tests/Meta/StructurePropFieldLint.lean): Structure fields that hold a proposition or a predicate
* [SystematicConsistencyAxioms.lean](tests/Meta/SystematicConsistencyAxioms.lean): Axiom audit for a message and its interpolant's coefficients, tied at one random point
* [TwoAccumulatorAxioms.lean](tests/Meta/TwoAccumulatorAxioms.lean): Axiom audit for the two-slot schedule, reader and reverse walk
* [TwoSlotChainAxioms.lean](tests/Meta/TwoSlotChainAxioms.lean): Axiom audit for the two-slot run on the lane cube
* [TwoSlotClassesAxioms.lean](tests/Meta/TwoSlotClassesAxioms.lean): Axiom audit for the machine classes at which the two-slot knowledge hypotheses hold
* [TwoSlotFoldKnowledgeAxioms.lean](tests/Meta/TwoSlotFoldKnowledgeAxioms.lean): Axiom audit for the two-slot fold's special soundness on trees and the open step above it
* [TwoSlotIdealAxioms.lean](tests/Meta/TwoSlotIdealAxioms.lean): Axiom audit for the ideal scheme of variant R at the abstract level
* [TwoSlotIdealNonVacuity.lean](tests/Meta/TwoSlotIdealNonVacuity.lean): Non-vacuity of the ideal scheme of variant R at the abstract level
* [TwoSlotInstanceAxioms.lean](tests/Meta/TwoSlotInstanceAxioms.lean): Axiom audit for the two-slot IVC on the lane cube and its checked-witness verifier
* [TwoSlotLongRunAxioms.lean](tests/Meta/TwoSlotLongRunAxioms.lean): Axiom audit for the additive one-fold knowledge assumption of the two-slot scheme and its long runs
* [TwoSlotRAxioms.lean](tests/Meta/TwoSlotRAxioms.lean): Axiom audit for the specification of variant R
* [TwoSlotRCompleteAxioms.lean](tests/Meta/TwoSlotRCompleteAxioms.lean): Axiom audit for the completeness of variant R
* [TwoSlotRGapsAxioms.lean](tests/Meta/TwoSlotRGapsAxioms.lean): Audit of variant R's counted final verifier, encoder-only code and commitment bounds
* [TwoSlotRHonestExtractAxioms.lean](tests/Meta/TwoSlotRHonestExtractAxioms.lean): Axiom audit for the extractor of variant R's ideal scheme on the honest claim
* [TwoSlotRProverExplicitAxioms.lean](tests/Meta/TwoSlotRProverExplicitAxioms.lean): Audit of the explicit honest prover of variant R
* [TwoSlotRResidualsAxioms.lean](tests/Meta/TwoSlotRResidualsAxioms.lean): Audit of variant R's honest run and commitment lower bounds
* [TwoSlotRStatementAxioms.lean](tests/Meta/TwoSlotRStatementAxioms.lean): Audit of variant R's whole-verifier calls, proof size and honest prover's calls
* [TwoSlotRWalkAxioms.lean](tests/Meta/TwoSlotRWalkAxioms.lean): Axiom audit for the extractor's walk on the honest claim of variant R
* [TwoSlotRefreshGadgetAxioms.lean](tests/Meta/TwoSlotRefreshGadgetAxioms.lean): Axiom audit for the refresh fold verifier of the two-slot step circuit
* [TwoSlotScheduledAxioms.lean](tests/Meta/TwoSlotScheduledAxioms.lean): Axiom audit for runs on the two-slot schedule and the rest block
* [TwoSlotSchemeAxioms.lean](tests/Meta/TwoSlotSchemeAxioms.lean): Axiom audit for the two-slot IVC scheme, its frame verifier and its norm bounds
* [TwoSlotStepAxioms.lean](tests/Meta/TwoSlotStepAxioms.lean): Axiom audit for the two-slot step circuits, their light verifier and their layouts
* [TwoSlotStepCompleteAxioms.lean](tests/Meta/TwoSlotStepCompleteAxioms.lean): Axiom audit for the completeness, the size and the span layout of the two-slot step circuits
* [TwoSlotV1ClosureAxioms.lean](tests/Meta/TwoSlotV1ClosureAxioms.lean): Axiom audit for the refresh step circuit's size and the two-slot step circuits at v1
* [UnusedPropHypLint.lean](tests/Meta/UnusedPropHypLint.lean): Unused propositional hypotheses of a theorem
* [WeightStructureAxioms.lean](tests/Meta/WeightStructureAxioms.lean): Axiom audit for the structure of the weight tables: which of them a sum-check can replace
* [WeightTableCostAxioms.lean](tests/Meta/WeightTableCostAxioms.lean): Axiom audit for the verifier's cost of the weight tables, in multiplications

`tests/Paper/`

* [AuthorPoints.lean](tests/Paper/AuthorPoints.lean): Two improvements to the paper: quotients in a basis, a smaller MSIS bound
* [Claims.lean](tests/Paper/Claims.lean): The paper's claims: Sections 2 and 5, Figures 2 and 3, Lemma 1 and Table 3
* [Counterexamples.lean](tests/Paper/Counterexamples.lean): Counterexamples to Section 5.2 as printed
* [Extraction.lean](tests/Paper/Extraction.lean): Extraction: rewinding, MSIS binding and explicit bounds
* [RangeProof.lean](tests/Paper/RangeProof.lean): Appendix C: the sumcheck, Π_NC and the Neo embedding
* [SchwartzZippel.lean](tests/Paper/SchwartzZippel.lean): Lemma 1: Schwartz–Zippel over a sampling set

`tests/Research/`

* [CycloRefresh.lean](tests/Research/CycloRefresh.lean): Axiom audit for the experimental Cyclo refresh proofs
* [SingleRefresh.lean](tests/Research/SingleRefresh.lean): Axiom audit for the single-accumulator host experiment
* [SingleWarp.lean](tests/Research/SingleWarp.lean): Axiom audit for the experimental WARP decoder

`tests/Research/CycloRefresh/`

* [Budget.lean](tests/Research/CycloRefresh/Budget.lean): Expected replay work and the loss from a fixed cutoff
* [Chain.lean](tests/Research/CycloRefresh/Chain.lean): Reverse induction through a single sequence of refreshes
* [Checkpoint.lean](tests/Research/CycloRefresh/Checkpoint.lean): Projecting a certified terminal outcome to the running commitment
* [Checks.lean](tests/Research/CycloRefresh/Checks.lean): Replay cutoffs, missing alternatives and a 209-step counter example
* [Composition.lean](tests/Research/CycloRefresh/Composition.lean): Application history and error bounds for paired reset transcripts
* [Fork.lean](tests/Research/CycloRefresh/Fork.lean): Opening eleven reset columns from aligned challenge pairs
* [Interval.lean](tests/Research/CycloRefresh/Interval.lean): Balanced ternary recovery in the shifted accumulator
* [Loss.lean](tests/Research/CycloRefresh/Loss.lean): Two-refresh extraction loss with checkpoint, range and timeout costs
* [Nested.lean](tests/Research/CycloRefresh/Nested.lean): The two-refresh replay schedule and its finite error and work bounds
* [Opening.lean](tests/Research/CycloRefresh/Opening.lean): Commitment and norm of the reconstructed parent opening
* [PathWork.lean](tests/Research/CycloRefresh/PathWork.lean): Lazy retry samples, bounded search and total cost with terminal decoding
* [Reduction.lean](tests/Research/CycloRefresh/Reduction.lean): Opening extraction at step 130 from certified, statement-bound terminal replays
* [Replay.lean](tests/Research/CycloRefresh/Replay.lean): Finite counting bounds for sparse replay searches
* [ReplayPath.lean](tests/Research/CycloRefresh/ReplayPath.lean): Cost and failure mass of replays reached through earlier successful forks
* [RoundTrip.lean](tests/Research/CycloRefresh/RoundTrip.lean): Recovery of all eleven inputs with different light suffixes
* [Scan.lean](tests/Research/CycloRefresh/Scan.lean): Bounded search for the first accepting replay
* [Schedule.lean](tests/Research/CycloRefresh/Schedule.lean): One-coordinate replay from the original transcript
* [Split.lean](tests/Research/CycloRefresh/Split.lean): The pending input at the split terminal and the missing one-step running slice
* [Suffix.lean](tests/Research/CycloRefresh/Suffix.lean): Accounting for a changed hard witness and light updates
* [Tail.lean](tests/Research/CycloRefresh/Tail.lean): Extracting light inputs and the hard witness from terminal challenge pairs
* [Transcript.lean](tests/Research/CycloRefresh/Transcript.lean): Public commitment equations on the two-refresh replay schedule
* [Transfer.lean](tests/Research/CycloRefresh/Transfer.lean): Transferring single-run error bounds to selected replays
* [TwoChecks.lean](tests/Research/CycloRefresh/TwoChecks.lean): Paired terminal results with different hard and light witnesses
* [TwoRefresh.lean](tests/Research/CycloRefresh/TwoRefresh.lean): Reconstructing the parent of the second refresh without a light witness log

`tests/Research/SingleRefresh/`

* [History.lean](tests/Research/SingleRefresh/History.lean): Application continuity and refresh counts for host-checked histories

`tests/Research/SingleWarp/`

* [Adaptive.lean](tests/Research/SingleWarp/Adaptive.lean): Adaptive cancellation bound for independent folding challenges
* [Checkpoints.lean](tests/Research/SingleWarp/Checkpoints.lean): Decoding partial observations and recovering previous openings
* [History.lean](tests/Research/SingleWarp/History.lean): Counting interval reads for a verified history with a terminal tail
* [Words.lean](tests/Research/SingleWarp/Words.lean): Detecting malformed input words in an ideal linear fold

`tests/V1/`

* [AccumulationCompiled.lean](tests/V1/AccumulationCompiled.lean): A small instance of the compiled accumulation step
* [AccumulationCompiledSound.lean](tests/V1/AccumulationCompiledSound.lean): Knowledge soundness of the compiled accumulation step at v1
* [AccumulationCompiledV1.lean](tests/V1/AccumulationCompiledV1.lean): The compiled accumulation step at v1, counted
* [AccumulationJoin.lean](tests/V1/AccumulationJoin.lean): The accumulation relation at v1
* [AccumulationRelation.lean](tests/V1/AccumulationRelation.lean): The two-slot step circuits at v1 as systems of polynomial equations
* [AccumulationRounds.lean](tests/V1/AccumulationRounds.lean): The degree of the first sum-check's rounds at v1
* [AccumulationSound.lean](tests/V1/AccumulationSound.lean): Knowledge soundness of one accumulation step at v1
* [AccumulationStepError.lean](tests/V1/AccumulationStepError.lean): The error terms of one accumulation step at v1
* [Binding.lean](tests/V1/Binding.lean): The binding route: v1's step at `k = 1` from a fraction of the challenges
* [CCSStep.lean](tests/V1/CCSStep.lean): DR-010: a CCS over `F_q`, its public columns and its fresh witnesses
* [Chain.lean](tests/V1/Chain.lean): S1 targets: does extraction compose across a schedule?
* [CodeCommitment.lean](tests/V1/CodeCommitment.lean): The code commitment: a Reed-Solomon code, a committed interleaved word, and its extractor
* [CompileGroundwork.lean](tests/V1/CompileGroundwork.lean): The permutation-model groundwork at v1's sponge
* [Corollary1.lean](tests/V1/Corollary1.lean): Definition 7 and Corollary 1
* [FrozenClaims.lean](tests/V1/FrozenClaims.lean): Transitive statement fingerprints for the v1 comparator targets
* [HashTree.lean](tests/V1/HashTree.lean): The hash tree on the sponge: completeness, the reader, and its error
* [Knowledge.lean](tests/V1/Knowledge.lean): Knowledge soundness: special soundness on trees, and v1's knowledge errors
* [LaneRefresh.lean](tests/V1/LaneRefresh.lean): The refresh step on v1's lane cube: counted, complete and extractable
* [LaneRun.lean](tests/V1/LaneRun.lean): DR-030: v1's run on the lane cube, its extraction at `κ = 17`, completeness and non-vacuity
* [LaneStep.lean](tests/V1/LaneStep.lean): DR-030: v1's step on the lane cube, its knowledge error, its trees and its binding route
* [MergedFrontEnd.lean](tests/V1/MergedFrontEnd.lean): DR-015: the accumulator with a carried point, the batching identity, `σ` and the merged front end
* [MergedStep.lean](tests/V1/MergedStep.lean): v1's step: the fold at degree `1` with `σ`, path independence and completeness
* [Nega64.lean](tests/V1/Nega64.lean): DR-022's ring `F_q[X]/(X^64 + 1)`: norms, challenges, units, digits and the range proof
* [Profile.lean](tests/V1/Profile.lean): v1's parameter profile
* [RGadgetCounts.lean](tests/V1/RGadgetCounts.lean): Variant R's sponge, path and position gadgets, counted
* [Repaired.lean](tests/V1/Repaired.lean): DR-004, the deferred boot: the gated system, sub-digits, completeness, non-vacuity and the profile
* [Schedule.lean](tests/V1/Schedule.lean): Schedules of folds and boots: completeness and the norm budget
* [SlackFold.lean](tests/V1/SlackFold.lean): DR-001: the slack-variable fold, and PGL-Boot on its accumulator
* [SpongeTrace.lean](tests/V1/SpongeTrace.lean): DR-013's permutation step: the sponge's trace, BackTrack, LookAhead and the bad event
* [StackChain.lean](tests/V1/StackChain.lean): DR-027: the stacked light chain
* [StackRun.lean](tests/V1/StackRun.lean): The stacked run: the model, completeness and non-vacuity
* [StepNonVacuity.lean](tests/V1/StepNonVacuity.lean): Non-vacuity of Corollary 1's soundness target
* [Tower4.lean](tests/V1/Tower4.lean): The concrete challenge field of v1: `F_q[v]/(v^4 − 2)`
* [TwoSlotCertificate.lean](tests/V1/TwoSlotCertificate.lean): The certificate log at v1
* [TwoSlotCertificateComplete.lean](tests/V1/TwoSlotCertificateComplete.lean): Completeness of the certificate log at v1, for any number of columns from `2^19`
* [TwoSlotCertificateFirstFail.lean](tests/V1/TwoSlotCertificateFirstFail.lean): The long-run theorem of variant L at v1, with one step error a chain
* [TwoSlotCertificateNonVacuity.lean](tests/V1/TwoSlotCertificateNonVacuity.lean): Non-vacuity of the joint statement of variant L at v1
* [TwoSlotCertificateRun.lean](tests/V1/TwoSlotCertificateRun.lean): Completeness of the certificate log at v1, at every chain bound
* [TwoSlotChain.lean](tests/V1/TwoSlotChain.lean): The two-slot run on v1's lane cube: extraction, norms, the honest run and non-vacuity
* [TwoSlotClasses.lean](tests/V1/TwoSlotClasses.lean): Machine classes at which the class hypotheses of the two-slot knowledge theorem hold at v1
* [TwoSlotClosed.lean](tests/V1/TwoSlotClosed.lean): The two-slot IVC at v1 over its two step circuits, with no step-circuit hypothesis
* [TwoSlotIVC.lean](tests/V1/TwoSlotIVC.lean): The two-slot IVC over the steps on the lane cube at v1's sizes, with `K = 9` and `K = 10`
* [TwoSlotLongRun.lean](tests/V1/TwoSlotLongRun.lean): Long runs of the two-slot IVC at v1 from one additive knowledge assumption on a fold
* [TwoSlotNumbers.lean](tests/V1/TwoSlotNumbers.lean): Two-slot norm bounds at nine and ten digits, and the fold verifier on a toy scheme
* [TwoSlotSchedule.lean](tests/V1/TwoSlotSchedule.lean): Base step, alternating slots and consecutive refreshes
* [TwoSlotStep.lean](tests/V1/TwoSlotStep.lean): The light step circuit of the two-slot IVC at v1's sizes
* [TwoSlotStepCount.lean](tests/V1/TwoSlotStepCount.lean): The steps of each kind at v1's cap of 64, in closed form

`tests/V1R/`

* [AccVerifierCount.lean](tests/V1R/AccVerifierCount.lean): The compiled accumulation verifier's circuit at variant R's sizes
* [AccVerifierR.lean](tests/V1R/AccVerifierR.lean): The verifier's circuit at the compiled step of variant R
* [AccumulationCompiledR.lean](tests/V1R/AccumulationCompiledR.lean): The compiled accumulation step at variant R's sizes
* [AccumulationStepR.lean](tests/V1R/AccumulationStepR.lean): One accumulation step at variant R's sizes
* [CertTagsR.lean](tests/V1R/CertTagsR.lean): The parameter words and certificate tags of variant R at v1, and the form of a deployed target
* [DirectCloseNumbers.lean](tests/V1R/DirectCloseNumbers.lean): The direct close of variant R at v1: the error and the calls in closed form
* [RStepCount.lean](tests/V1R/RStepCount.lean): The step circuits of variant R at variant R's sizes
* [RStepCountTen.lean](tests/V1R/RStepCountTen.lean): The refresh circuits of variant R with 10 children
* [TwoSlotIvcSound.lean](tests/V1R/TwoSlotIvcSound.lean): The two-slot IVC at the v1 sizes: the top soundness statement
* [TwoSlotIvcSoundToy.lean](tests/V1R/TwoSlotIvcSoundToy.lean): The two-slot IVC on bytes: a toy row at which the verifier accepts, and is broken
* [TwoSlotRAlignedTableGameTransfer.lean](tests/V1R/TwoSlotRAlignedTableGameTransfer.lean): Variant R at its sizes: the open obligation of the table game of the register with every
* [TwoSlotRApplicationComplete.lean](tests/V1R/TwoSlotRApplicationComplete.lean): Completeness of variant R at its sizes for every run of the application
* [TwoSlotRApplicationRun.lean](tests/V1R/TwoSlotRApplicationRun.lean): The application's run of variant R at its sizes, at each scheme and number of children
* [TwoSlotRBlockFit.lean](tests/V1R/TwoSlotRBlockFit.lean): Arithmetic on the measured dimensions: no block is defined
* [TwoSlotRCommitLower.lean](tests/V1R/TwoSlotRCommitLower.lean): Variant R at its sizes: how few calls compute a commitment
* [TwoSlotRCubeCount.lean](tests/V1R/TwoSlotRCubeCount.lean): Variant R at its sizes: the rows with a seventh power, and the room for their cubes
* [TwoSlotRDirectClose.lean](tests/V1R/TwoSlotRDirectClose.lean): The ideal direct close of variant R at its sizes: the error in closed form
* [TwoSlotRDirectCloseAccCubed.lean](tests/V1R/TwoSlotRDirectCloseAccCubed.lean): Variant R past the first refresh: the register with cube and tower members, degree 4
* [TwoSlotRDirectCloseAccEvery.lean](tests/V1R/TwoSlotRDirectCloseAccEvery.lean): Variant R at its sizes: every prover past the first refresh, and the terms on Poseidon2
* [TwoSlotRDirectCloseAccHonest.lean](tests/V1R/TwoSlotRDirectCloseAccHonest.lean): Variant R at its sizes: the setup past the first refresh accepts an accepted claim
* [TwoSlotRDirectCloseAccLogged.lean](tests/V1R/TwoSlotRDirectCloseAccLogged.lean): Variant R at its sizes: an honest run with legal positions past the first refresh
* [TwoSlotRDirectCloseAccOpen.lean](tests/V1R/TwoSlotRDirectCloseAccOpen.lean): Variant R at its sizes: the family of instances that a seed keys
* [TwoSlotRDirectCloseAccSetup.lean](tests/V1R/TwoSlotRDirectCloseAccSetup.lean): Variant R at its sizes: the constructed setup for a run past its first refresh
* [TwoSlotRDirectCloseAligned.lean](tests/V1R/TwoSlotRDirectCloseAligned.lean): Variant R past the first refresh: the cells committed before the challenges in aligned blocks
* [TwoSlotRDirectCloseAlignedFree.lean](tests/V1R/TwoSlotRDirectCloseAlignedFree.lean): Variant R past the first refresh: the game whose first committed table is any table of the
* [TwoSlotRDirectCloseAlignedFreeAnchors.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeAnchors.lean): Variant R past the first refresh, the game on any first table: the accumulators of a claim
* [TwoSlotRDirectCloseAlignedFreeClear.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeClear.lean): Variant R past the first refresh: the output of a play on any first table is a function of
* [TwoSlotRDirectCloseAlignedFreeEvery.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeEvery.lean): Variant R at its sizes: every prover of the game on any first table of the aligned blocks,
* [TwoSlotRDirectCloseAlignedFreeHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeHonest.lean): Variant R past the first refresh: the game whose first committed table is any table accepts
* [TwoSlotRDirectCloseAlignedFreeIdeal.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeIdeal.lean): Variant R at its sizes: the ideal closing lane for the game on any first table of the
* [TwoSlotRDirectCloseAlignedFreeRegister.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeRegister.lean): Variant R past the first refresh: the game on any first table of the aligned blocks is the
* [TwoSlotRDirectCloseAlignedFreeWitness.lean](tests/V1R/TwoSlotRDirectCloseAlignedFreeWitness.lean): Variant R at its sizes: one honest prover of the game on any first table with the ideal
* [TwoSlotRDirectCloseAlignedGroups.lean](tests/V1R/TwoSlotRDirectCloseAlignedGroups.lean): Variant R past the first refresh: the committed tables of the register on an aligned map
* [TwoSlotRDirectCloseAlignedGroupsHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedGroupsHonest.lean): Variant R at its sizes: runs that the game on two committed tables accepts, with the
* [TwoSlotRDirectCloseAlignedHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedHonest.lean): Variant R at its sizes: the register on an aligned map accepts the honest prover
* [TwoSlotRDirectCloseAlignedShared.lean](tests/V1R/TwoSlotRDirectCloseAlignedShared.lean): Variant R at its sizes: the register with each `D` named once, on an aligned map
* [TwoSlotRDirectCloseAlignedSolved.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolved.lean): Variant R past the first refresh: the register with every reduction of its message, on an
* [TwoSlotRDirectCloseAlignedSolvedEvery.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedEvery.lean): Variant R at its sizes: every prover of the game of the register with every reduction of its
* [TwoSlotRDirectCloseAlignedSolvedHonest.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedHonest.lean): Variant R at its sizes: the register with every reduction of its message, on an aligned
* [TwoSlotRDirectCloseAlignedSolvedIdeal.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedIdeal.lean): Variant R at its sizes: the ideal closing lane for the register with every reduction of its
* [TwoSlotRDirectCloseAlignedSolvedLogged.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedLogged.lean): Variant R at its sizes: an honest run with legal positions of the game of the register with
* [TwoSlotRDirectCloseAlignedSolvedWitness.lean](tests/V1R/TwoSlotRDirectCloseAlignedSolvedWitness.lean): Variant R at its sizes: one honest prover of the reduced register with the ideal lane over
* [TwoSlotRDirectCloseCanonicalCodes.lean](tests/V1R/TwoSlotRDirectCloseCanonicalCodes.lean): Variant R at its sizes: the canonical codes of the table game of the deployed register
* [TwoSlotRDirectCloseCoin.lean](tests/V1R/TwoSlotRDirectCloseCoin.lean): Variant R at its sizes: the compact game of the direct close with drawn positions
* [TwoSlotRDirectCloseCoinChecked.lean](tests/V1R/TwoSlotRDirectCloseCoinChecked.lean): Axiom audit for the compiled direct close followed by the ideal check
* [TwoSlotRDirectCloseCoinCompiled.lean](tests/V1R/TwoSlotRDirectCloseCoinCompiled.lean): Variant R: the direct close's game compiled over a duplex sponge, at the tree's setups
* [TwoSlotRDirectCloseCoinRuns.lean](tests/V1R/TwoSlotRDirectCloseCoinRuns.lean): Variant R: the runs of draws of the direct close's game, audited
* [TwoSlotRDirectCloseCoinWire.lean](tests/V1R/TwoSlotRDirectCloseCoinWire.lean): Axiom audit for the lengths of the direct close's proof string
* [TwoSlotRDirectCloseCompact.lean](tests/V1R/TwoSlotRDirectCloseCompact.lean): Variant R at its sizes: the compact compression game of the direct close
* [TwoSlotRDirectCloseComposed.lean](tests/V1R/TwoSlotRDirectCloseComposed.lean): Variant R at its sizes: the direct close's game and the ideal extractor in one experiment
* [TwoSlotRDirectCloseCompressedHonest.lean](tests/V1R/TwoSlotRDirectCloseCompressedHonest.lean): Variant R at its sizes: the class of the open proposition holds an honest family
* [TwoSlotRDirectCloseCompressedTransfer.lean](tests/V1R/TwoSlotRDirectCloseCompressedTransfer.lean): Variant R at its sizes: the open obligation of the table game of the deployed register
* [TwoSlotRDirectCloseCompression.lean](tests/V1R/TwoSlotRDirectCloseCompression.lean): Variant R at its sizes: the compression game of the direct close
* [TwoSlotRDirectCloseCubed.lean](tests/V1R/TwoSlotRDirectCloseCubed.lean): Variant R at its sizes: the register with cube members, a sum-check of degree 4
* [TwoSlotRDirectCloseCubedHonest.lean](tests/V1R/TwoSlotRDirectCloseCubedHonest.lean): Variant R at its sizes: the register with cube members accepts the honest prover
* [TwoSlotRDirectCloseGameComplete.lean](tests/V1R/TwoSlotRDirectCloseGameComplete.lean): Variant R at its sizes: the direct close's game accepts the honest prover
* [TwoSlotRDirectCloseHidden.lean](tests/V1R/TwoSlotRDirectCloseHidden.lean): Variant R past the first refresh: the register that keeps the accumulators' points committed
* [TwoSlotRDirectCloseHiddenCells.lean](tests/V1R/TwoSlotRDirectCloseHiddenCells.lean): Variant R past the first refresh: the cells of the register that keeps the points committed
* [TwoSlotRDirectCloseHiddenHonest.lean](tests/V1R/TwoSlotRDirectCloseHiddenHonest.lean): Variant R at its sizes: the register with committed points accepts the honest prover
* [TwoSlotRDirectCloseHiddenShared.lean](tests/V1R/TwoSlotRDirectCloseHiddenShared.lean): Variant R past the first refresh: the register with committed points and each `D` named once
* [TwoSlotRDirectCloseHiddenSolved.lean](tests/V1R/TwoSlotRDirectCloseHiddenSolved.lean): Variant R past the first refresh: the register whose message leaves out two values of each
* [TwoSlotRDirectCloseHiddenSplit.lean](tests/V1R/TwoSlotRDirectCloseHiddenSplit.lean): Variant R past the first refresh: the register with committed points, each `µ` named with
* [TwoSlotRDirectCloseHonest.lean](tests/V1R/TwoSlotRDirectCloseHonest.lean): Variant R at its sizes: the constructed setup accepts what the clear final verifier accepts
* [TwoSlotRDirectCloseIdealLane.lean](tests/V1R/TwoSlotRDirectCloseIdealLane.lean): Variant R at its sizes: the ideal closing lane past the first refresh
* [TwoSlotRDirectCloseIdealLaneJoint.lean](tests/V1R/TwoSlotRDirectCloseIdealLaneJoint.lean): Variant R at its sizes: the ideal lane's bound on the lift alone
* [TwoSlotRDirectCloseIdealLaneRegression.lean](tests/V1R/TwoSlotRDirectCloseIdealLaneRegression.lean): The ideal closing lane: regression tests from its review
* [TwoSlotRDirectCloseIdealLaneWitness.lean](tests/V1R/TwoSlotRDirectCloseIdealLaneWitness.lean): Variant R at its sizes: one honest prover of the ideal lane over the uniform permutation
* [TwoSlotRDirectCloseNonInteractive.lean](tests/V1R/TwoSlotRDirectCloseNonInteractive.lean): Variant R at its sizes: the non-interactive direct close
* [TwoSlotRDirectCloseOffTag.lean](tests/V1R/TwoSlotRDirectCloseOffTag.lean): Variant R at v1: the ideal direct close queries off the tag of the final proof's sponge
* [TwoSlotRDirectCloseRun.lean](tests/V1R/TwoSlotRDirectCloseRun.lean): The direct close of variant R at its sizes: the honest prover, and the claims with 9 children
* [TwoSlotRDirectCloseSetup.lean](tests/V1R/TwoSlotRDirectCloseSetup.lean): Variant R at its sizes: the constructed setup of the game with drawn positions
* [TwoSlotRDirectCloseSimulator.lean](tests/V1R/TwoSlotRDirectCloseSimulator.lean): Variant R at its sizes: the compiled direct close against the simulator of its adversary
* [TwoSlotRDirectCloseTableCut.lean](tests/V1R/TwoSlotRDirectCloseTableCut.lean): Variant R at its sizes: no prover of the table game escapes by a table past `2^29` cells
* [TwoSlotRDirectCloseTen.lean](tests/V1R/TwoSlotRDirectCloseTen.lean): The direct close of variant R with 10 children
* [TwoSlotRDirectCloseTransfer.lean](tests/V1R/TwoSlotRDirectCloseTransfer.lean): The direct close at v1: the deployed instance meets the hypotheses of its open proposition
* [TwoSlotRDirectCloseTransferTen.lean](tests/V1R/TwoSlotRDirectCloseTransferTen.lean): The direct close at v1 with ten children: the hypotheses of its open proposition hold
* [TwoSlotRDirectCloseVerifier.lean](tests/V1R/TwoSlotRDirectCloseVerifier.lean): The clear direct close of variant R at its sizes: the verifier's calls and the proof's size
* [TwoSlotRExplicitTen.lean](tests/V1R/TwoSlotRExplicitTen.lean): Variant R with 10 children: the honest prover as a function and as an adversary
* [TwoSlotRFinalAlignedCodes.lean](tests/V1R/TwoSlotRFinalAlignedCodes.lean): Variant R at its sizes: the canonical codes of the game of the register of degree 4 on an
* [TwoSlotRFinalAlignedDegenerate.lean](tests/V1R/TwoSlotRFinalAlignedDegenerate.lean): Variant R at its sizes: degenerate parameters of the milestone of the register of degree 4
* [TwoSlotRFinalAlignedHonest.lean](tests/V1R/TwoSlotRFinalAlignedHonest.lean): Variant R at its sizes: an instance of the milestone of the register of degree 4 on an
* [TwoSlotRFinalAlignedMilestone.lean](tests/V1R/TwoSlotRFinalAlignedMilestone.lean): Variant R at its sizes: the milestone for the final verifier of the register with every
* [TwoSlotRFinalAlignedSolved.lean](tests/V1R/TwoSlotRFinalAlignedSolved.lean): Variant R at its sizes: the conditional end-to-end bound for the final verifier of the
* [TwoSlotRFinalAlignedWitness.lean](tests/V1R/TwoSlotRFinalAlignedWitness.lean): Variant R at its sizes: truncated tables as commitments for the register of degree 4 on an
* [TwoSlotRFinalComposition.lean](tests/V1R/TwoSlotRFinalComposition.lean): Variant R at its sizes: the conditional end-to-end bound for the final verifier
* [TwoSlotRFinalExplicit.lean](tests/V1R/TwoSlotRFinalExplicit.lean): Variant R at its sizes: the honest prover of a run as a definition, and the milestone at it
* [TwoSlotRFinalFreeCodes.lean](tests/V1R/TwoSlotRFinalFreeCodes.lean): Variant R at its sizes: the canonical codes of the game on any first table of the aligned
* [TwoSlotRFinalFreeDegenerate.lean](tests/V1R/TwoSlotRFinalFreeDegenerate.lean): Variant R at its sizes: degenerate parameters of the milestone of the game on any first
* [TwoSlotRFinalFreeHonest.lean](tests/V1R/TwoSlotRFinalFreeHonest.lean): Variant R at its sizes: an instance of the milestone of the game on any first table of the
* [TwoSlotRFinalFreeMilestone.lean](tests/V1R/TwoSlotRFinalFreeMilestone.lean): Variant R at its sizes: the milestone for the final verifier of the game on any first table
* [TwoSlotRFinalFreeSeparated.lean](tests/V1R/TwoSlotRFinalFreeSeparated.lean): Variant R at its sizes: the milestone of the game on any first table, with the honest
* [TwoSlotRFinalFreeSolved.lean](tests/V1R/TwoSlotRFinalFreeSolved.lean): Variant R at its sizes: the conditional end-to-end bound for the final verifier of the
* [TwoSlotRFinalFreeWitness.lean](tests/V1R/TwoSlotRFinalFreeWitness.lean): Variant R at its sizes: truncated tables as commitments for the game on any first table
* [TwoSlotRFinalHonest.lean](tests/V1R/TwoSlotRFinalHonest.lean): Variant R at its sizes: the honest families of the truncated tables
* [TwoSlotRFinalNonVacuity.lean](tests/V1R/TwoSlotRFinalNonVacuity.lean): Variant R at its sizes: the final verifier and its bound are not empty
* [TwoSlotRFinalWitness.lean](tests/V1R/TwoSlotRFinalWitness.lean): Variant R at its sizes: the final composition for truncated tables as commitments
* [TwoSlotRFreeTableGameTransfer.lean](tests/V1R/TwoSlotRFreeTableGameTransfer.lean): Variant R at its sizes: the open obligation of the table game on any first table of the
* [TwoSlotRHonest.lean](tests/V1R/TwoSlotRHonest.lean): Variant R at its sizes: the honest prover as an adversary of the ideal scheme
* [TwoSlotRHonestExact.lean](tests/V1R/TwoSlotRHonestExact.lean): Variant R at its sizes: the extractor returns the honest run
* [TwoSlotRIdeal.lean](tests/V1R/TwoSlotRIdeal.lean): The ideal scheme of variant R at its sizes: the error in closed form
* [TwoSlotRIdealRun.lean](tests/V1R/TwoSlotRIdealRun.lean): The ideal scheme of variant R at its sizes, over the ideal step circuits
* [TwoSlotRIdealTen.lean](tests/V1R/TwoSlotRIdealTen.lean): The ideal scheme of variant R with 10 children, over the ideal step circuits
* [TwoSlotRInstance.lean](tests/V1R/TwoSlotRInstance.lean): The instance of variant R at its sizes, and the certificate of its base step
* [TwoSlotRNonVacuity.lean](tests/V1R/TwoSlotRNonVacuity.lean): Non-vacuity of deployed variant R's completeness at its sizes
* [TwoSlotROpenAttacks.lean](tests/V1R/TwoSlotROpenAttacks.lean): The open propositions of the two-slot scheme: degenerate parameters refute them
* [TwoSlotROpeningChannel.lean](tests/V1R/TwoSlotROpeningChannel.lean): The opening verifier's transcript and Stage 1: small instances and the audit
* [TwoSlotROpeningFinalProof.lean](tests/V1R/TwoSlotROpeningFinalProof.lean): The bytes of the final proof on the aligned maps
* [TwoSlotROpeningInstance.lean](tests/V1R/TwoSlotROpeningInstance.lean): The final verifier's parameters at the register's game, with the two transcripts' audit
* [TwoSlotROpeningPinned.lean](tests/V1R/TwoSlotROpeningPinned.lean): The pinned opening rows: the first nonces of a measured proof, and the audit
* [TwoSlotROpeningStream.lean](tests/V1R/TwoSlotROpeningStream.lean): The byte format of an opening proof: a toy stream and the audit
* [TwoSlotROpeningVerifier.lean](tests/V1R/TwoSlotROpeningVerifier.lean): The opening verifier as steps: small instances and the audit
* [TwoSlotRProverExplicit.lean](tests/V1R/TwoSlotRProverExplicit.lean): Variant R at its sizes: completeness for the honest prover as a function
* [TwoSlotRRun.lean](tests/V1R/TwoSlotRRun.lean): Deployed variant R at its sizes: completeness, the final verifier's calls and the bridge
* [TwoSlotRSharedLane.lean](tests/V1R/TwoSlotRSharedLane.lean): Variant R at its sizes: the shared step lanes of the compact direct close
* [TwoSlotRSizeChain.lean](tests/V1R/TwoSlotRSizeChain.lean): Variant R past the first refresh: what the size chain of DR-051 does not cover
* [TwoSlotRSlotCompression.lean](tests/V1R/TwoSlotRSlotCompression.lean): Variant R at its sizes: the compression argument in place of the two lattice slot witnesses
* [TwoSlotRSlotCompressionRun.lean](tests/V1R/TwoSlotRSlotCompressionRun.lean): Variant R at its sizes: the compressed final verifier that runs the slot argument
* [TwoSlotRSteps.lean](tests/V1R/TwoSlotRSteps.lean): Both deployed step circuits of variant R at its sizes: the fit, soundness and completeness
* [TwoSlotRTagSeparation.lean](tests/V1R/TwoSlotRTagSeparation.lean): Variant R at v1: the certificates' capacities are separated
* [TwoSlotRTen.lean](tests/V1R/TwoSlotRTen.lean): Deployed variant R with 10 children: the step circuits, completeness and the bridge
* [TwoSlotRTransferApplication.lean](tests/V1R/TwoSlotRTransferApplication.lean): The open transfers of variant R give the application's own run
* [TwoSlotRTransferHonest.lean](tests/V1R/TwoSlotRTransferHonest.lean): Variant R at v1: the classes of the two open propositions on it hold an honest machine
* [TwoSlotRTransferPremises.lean](tests/V1R/TwoSlotRTransferPremises.lean): Variant R at v1: the deployed instance meets the hypotheses of the open proposition on it
* [TwoSlotRVerifier.lean](tests/V1R/TwoSlotRVerifier.lean): Deployed variant R at its sizes: the whole final verifier's calls and the final proof's size

`tests/V1RIdeal/`

* [RStepIdealCount.lean](tests/V1RIdeal/RStepIdealCount.lean): The ideal step circuits of variant R at variant R's sizes
<!-- /module-index -->

</details>

## Rules

* No `sorry`, `admit`, `axiom` declarations, `native_decide`, `ofReduceBool`, `unsafe`,
  `implemented_by` or `extern`, anywhere, including comments. The one exception is the lines of
  `tests/Meta/AuditNegative.lean` that end in `-- audit-negative fixture`.
* Cryptographic assumptions are never axioms. A theorem may take a named assumption as a
  hypothesis, and `STATUS.md` lists every target that does. `status.py` knows three names.
  `Params.MSISHardFor` no target takes. `Protocols.IVC.Assumption1`, DR-018's Assumption 1,
  `IVCLemma17`, v1's `V1LaneKnowledge` and the IVC's targets with compressed final proofs take.
  `Exec.IVC.Lane.AkitaKnowledge`, Akita's knowledge soundness (DR-028), the targets with Akita's
  openings take. The extraction theorems end in an explicit alternative instead: valid witnesses,
  or a Module-SIS solution at a stated instance, and for the IVC's knowledge also a collision of
  the state hash. DR-013's Fiat–Shamir assumption has
  no Lean statement yet. DR-018's Assumption 1 extends it to the IVC (`TRUST.md`, section 4).
* Every library theorem has an `#audit_axioms` line spelling its full name. The build fails on a
  name not written in full, on any axiom beyond `propext`, `Classical.choice` and `Quot.sound`, and
  on a compiled-body override reached outside the toolchain and its pinned dependencies, except
  for the verified constructor-tag pair. After adding test files, run
  `python3 scripts/qualify_audits.py` to write their audit names in full.
* Explicit lakefile roots, no globs; every module must be reachable from a root; files stay under
  1500 lines.

## Commands

For local proof edits, build the module you changed from this directory. Lake rebuilds its changed imports and writes the artifacts used by downstream modules.

```bash
lake build --wfail +ProtogaLattice.Proofs.History.Extraction.Adaptive.ChildStage
```

To time individual declarations during development, run [leanprof](https://github.com/unbalancedparentheses/leanprof) on the file with warm imports. Lean’s built-in profiler reports the time spent importing, elaborating and kernel-checking the file.

```bash
leanprof elab ProtogaLattice/Proofs/History/Extraction/Adaptive/ChildStage.lean
lake env lean -Dprofiler=true ProtogaLattice/Proofs/History/Extraction/Adaptive/ChildStage.lean
```

For initial setup and full verification, run the following commands from this directory.

```bash
lake exe cache get
```

```bash
lake build
```

```bash
bash scripts/check.sh
```

```bash
lake exe pgl-vectors
```

```bash
lake exe pgl-lane-fs-vectors
```

```bash
lake exe pgl-lane-run-vectors
```

```bash
lake exe pgl-lane-golden
```

```bash
lake env lean --run scripts/params_vectors.lean
```

```bash
lake exe pgl-circuit-vectors
```

```bash
lake exe pgl-lane-package
```

```bash
python3 ../vectors/lane_package_check.py --pack
```

```bash
lake exe pgl-memory-run
```

```bash
python3 ../vectors/memory_run_check.py --pack
```

```bash
python3 scripts/module_index.py
```

```bash
python3 scripts/doc_names.py
```

`lake build` builds the library, the tests and `pgl-vectors`. `module_index.py` regenerates the module
index above after a module is added, moved or retitled. `doc_names.py` checks that every Lean name
the decision records, the errata, `paper/recursion-costs.md`, `TRUST.md`, `AUDIT.md`, `SPEC.md`,
the READMEs and the vector files cite exists.
`pgl-vectors` rewrites `../vectors/rq/`. `pgl-lane-fs-vectors` and `pgl-lane-run-vectors`
rewrite `../vectors/lane_fs/` and `../vectors/lane_run/`, v1's step, DR-030's on the lane cube,
compiled, since they run the executable reference's provers. `pgl-lane-golden` rewrites DR-009's
golden vector, compiled: the circuit and the setup in `../vectors/golden/poseidon2/`, and the run on
v1's step in `../vectors/lane_golden/poseidon2/`.
`scripts/params_vectors.lean` rewrites `../vectors/params/v1.json`, v1's numbers for
`paper/checks/v1_security.py`, with the step's errors and sizes on the lane cube.
`pgl-circuit-vectors` rewrites `../vectors/circuit/`, one vector per gadget of DR-018's circuits,
compiled.
`pgl-lane-package` writes DR-030's `F'` on the lane cube into `../vectors/lane_package/`, compiled, at
`κ = 17` on `2^19` ring elements, its CCS of `2^25` rows and `2^17` columns, in 75 s (measured,
2026-11-23, one run, beside another emitter). `lane_package_check.py --pack` compresses its binary files
and checks the package.
`pgl-memory-run` writes DR-037's whole-run step and close blocks of the first test plan, with an
honest run of four steps and the joined cells of one row on the step block, into
`../vectors/memory_run/` in 88 s, and `memory_run_check.py --pack` compresses its binary files and
checks them (measured 2026-12-07, one run).
`../vectors/README.md` describes the files and how to update their manifest.
`../vectors/ivc/` comes from Rust, after the lane package (`../vectors/README.md`).

CI (`../.github/workflows/lean.yml`) runs every command above except `module_index.py`, fails if a
regenerated vector differs from the committed one, then checks the vectors against their manifest
and runs the independent checkers `../vectors/golden_check.py`, `lane_fs_check.py`,
`lane_run_check.py`, `lane_golden_check.py`, `rq_check.py` and `circuit_check.py`.
`../.github/workflows/rust.yml` regenerates `../vectors/ivc/`, a run of 64 steps in one slot, and
runs `ivc_check.py`.

### Check the Paper 2 reduction

From this directory, run `bash scripts/check_paper2.sh /path/to/formal-math` with
an unmodified checkout at `487d55985d80f85f6b749248c513ec43eae38336`.
This separate check compiles the v1 modulus and Module-SIS experiment with the
paper’s Lean toolchain and applies Theorem 10.2 to the same success predicate
used in `Claims.KeyOracle.msis_paper2`. The reduction’s time is polynomial in the input
length and `2^19 + ceil(1/δ)`. At uniform success δ = 2⁻¹⁰⁰ the certified approximation factor lies strictly between 2⁵³ and 2⁵⁴. This factor bounds vector lengths relative to the lattice minima.

On each run, let T be the program’s RAM step limit, H its startup charge, W its
oracle width in bits, M the number of matrix calls and C the number of private
coin calls. The pinned checker proves that peak charged RAM space is at most
the actual RAM cost, which is at most T. A matrix call reads and writes
⌈W/64⌉ words each way. A coin call returns one 64-bit word. Including dispatch
and the oracle price gives the joint bound H + M(2⌈W/64⌉ + 2) + 3C ≤ T.
The random-bit charge is M(256 + b + 5376q) + 64C for b solver bits and q
raw-word requests per matrix call. [Run and randomness bounds](scripts/paper2_v1.lean)

The [external checker](scripts/paper2_v1.lean) runs the reduction with fixed-width
oracle replies derived from the solver’s output bits. For every valid query word,
the parser recovers the indexed columns, rows, and coefficients and leaves the
padding untouched. The checker proves the exact encoded length for each matrix.
For a valid query word of width W, the remaining bits are all zero and their
count is W minus that encoded length. `KeyOracle.solver_matrix_input` bounds the
TM2 cost to read the indices and coefficients, consume the padding, and return
the 36,507,222,016-bit solver input in forward order. It uses 3,253 finite-control
units and at most 78,801,534,979 transitions plus one per padding bit.
A reply contains a given witness exactly when the solver emits its complete
canonical encoding and that encoding fits the word. `KeyOracle.solver_reply_word`
writes the full W-bit reply from S solver output bits in at most 2S + W + 3 TM2
transitions. It checks that exactly one binary tree fits in the word. A complete
tree of another type can be emitted, and the pinned checker proves that no
witness can be read from it unless the bits exactly encode that witness.
For a solver that takes T transitions on the supplied tape, `KeyOracle.solver_framed_cost`
includes the handoff to the writer and bounds the total by T + 4S + W + 7.
The writer specializes its finite control to W. The claim gives its control bound
separately for every width.

`KeyOracle.solver_paper_call` covers the complete call on one valid query. With
P padding bits and B fresh coin bits it takes at most T + 4S + W + P + 2B +
78,801,534,989 TM2 transitions. The solver receives the original B coins in order.
`KeyOracle.solver_expected_paper_call` gives a bound for each matrix after
averaging over those coins, using the admitted solver’s control and expected time.
The pinned Paper 2 theorem [reduction_tape_work](scripts/paper2_v1.lean) bounds the
expected sum of oracle work across the reduction’s adaptive execution by
U · ⌊(T − H)/(2⌈W/64⌉ + 2)⌋. Here U bounds each matrix call’s mean over fresh fair tapes
for padding lengths up to W. The call cost and the reply that selects the next
branch use the same tape. For the physical solver, taking W for the padding
argument of `KeyOraclePaperCall.meanBound` bounds every shorter padding length.
The [oracle_turing_reduction theorem](scripts/paper2_v1.lean) gives one
finite-state probabilistic oracle Turing machine for all these instances.
Its input encodes u in unary alongside the reduction arguments and the basis.
It halts by (input bits + 2)ᵈ, asks strings encoding valid matrix queries, and
preserves the worst-case success guarantee for every string oracle that obeys
the solver specification. The checker instantiates that guarantee with the
solver’s actual string reply on each fresh tape. A complete binary tree that
fits W passes through bit-for-bit, including a
tree that fails witness decoding. Oversized and malformed replies become the
empty string. Padding the string reproduces the physical word reply on the
same tape. On every execution of up to τ outer steps, let N count oracle calls,
Q count outgoing query bits, and A count incoming answer bits. The theorem
gives N ≤ τ, A ≤ NW, and Q + A + N ≤ τ + 2A. Each ordinary step can write
at most one new query-tape cell. An oracle call consumes the query and
replaces the tape with its answer, so later queries may reuse answer bits.
The simulation theorem leaves d existential and counts an oracle invocation as
one step. For each fixed W, `KeyOracle.solver_string_call` supplies a finite
TM2 machine on canonical, unpadded matrix queries. Read over a fresh fair
tape, its expected transition count is bounded by
`KeyOraclePaperCall.meanBound` with the word-padding and query-padding terms set to zero.

`KeyOracle.uniform_solver_call` gives one physical matrix-call machine for every W, under
the same solver admission hypothesis. Its width stack starts with W tokens. On each call it
parses the matrix, runs the admitted solver on its supplied coins, returns the exact
`replyString`, and restores the W tokens. Its control is at most the solver profile’s
control plus 3,391 units. The per-matrix expected transition bound
`KeyOracleUniformCall.meanBound` also holds across all W. Initializing the width stack
costs extra. Paper 2 defines W = 64 · (κ + u + 2)ᵉ, where e is the program’s width exponent and κ
counts the 64-bit words in the payload after the unary argument.
For the outgoing transfer, [QueryHandoff.fromRight](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PaperCall.lean)
copies each query onto a stack already holding a delimiter and fresh coins in exactly
2 · (query bits + 1) TM2 transitions, using 27 units of finite control. The pinned
checker verifies that this prefix is the string read by the outer machine and that
the sum of these transfer costs is at most 2 · (τ + A) on every run.
[ReplyHandoff.transfer](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PaperCall.lean) clears the old left
and residual right stacks in parallel, then installs the answer at head zero. With L and R
stored cells remaining and an a-bit answer, it takes exactly max(L, R) + 2a + 3 transitions,
including stored blank cells. The pinned checker bounds the sum of these return costs by
2τ + N + 3A for each supported run on each outer random tape.

The same reduction can draw one fair tape of τ + τb bits, where b is the solver’s randomness
per call. The outer machine gets the first τ bits. Each oracle call consumes the next b bits,
and ordinary steps leave those bits available. The pinned checker proves equality of the
joint output and query log with the adaptive oracle experiment, including early halts.
[SolverCoins.prepare_pool](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/PaperCall.lean) frames each block
in exactly 2b + 2 TM2 transitions and leaves the unused suffix in order. The machine uses
4b + 25 units of finite control.

[KeyOracleTapeLoader.load_pool](ProtogaLattice/Proofs/IVC/Verifier/Key/Oracle/TapeLoader.lean) starts from
the standard framed public input and flat random tape. It counts one outer bit per group of
b + 1 random bits and restores the input in order. The last τ bits become the outer tape.
The reversed prefix supplies the solver pool. The pinned checker proves this layout preserves
the joint law of the output and transcript. Loading an n-bit input costs 2n + 2τ + 4 TM2
transitions with 2b + 56 units of control. A single transition can move an entire fixed-size
group through nested stack instructions. On the canonical reduction input,
`KeyOracle.solver_width_base` restores all input bits and writes κ + u + 2 unary tokens
in n + u + κ + 4 transitions. The pinned checker identifies the width decoded from those bits
with the upstream program’s W. `KeyOracle.solver_width_loader` starts from that same input,
preserves its bits, and writes all W = 64 · (κ + u + 2)ᵉ tokens to the width stack. Its
finite control costs e + 483 units and its transition count is at most n + u + κ + 9W + 3e + 7.
For an outer machine with m tapes, `KeyOracle.outer_machine_steps` simulates each ordinary
transition in exactly 2m + 2 TM2 transitions. It first reads every head, then applies the
writes and moves selected from that snapshot. The pinned checker identifies the resulting
tape cells with Paper 2’s machine and checks the output and query transcript law when the
finite-stack interpreter handles oracle calls.

For a canonical matrix query, `KeyOracle.solver_invocation` reads the right-hand tape
through its first blank, takes b fresh bits from the solver pool, and runs the solver
with those bits. It preserves the remaining pool and returns a width-checked answer on
the solver’s output stack. Preparing and transferring an s-bit query and b coin bits
adds exactly 4b + 4s + 10 transitions, including the final halt.
`KeyOracle.solver_invocation_memory` verifies that removing that answer leaves precisely
the next invocation’s stack contents for the remaining query suffix and coin pool.
`KeyOracle.adaptive_matrix_run` simulates a terminating sequence of ordinary steps and
canonical matrix queries on one physical machine. The run starts with the outer tapes,
width and coin pool in place. Each call clears both old tape halves, installs the answer
at head zero and resumes. Beyond the invocation cost this takes the longer of the old
left half and the unread suffix, plus twice the answer length and five transitions.
The pinned Paper 2 checker proves that every random tape of the specified length
yields a terminating interpreter run whose queries all encode matrices.
For an outer program with m tapes, τ steps of fuel, b solver bits per call and reply width W,
`KeyOracle.adaptive_matrix_mean` bounds the expected physical transitions from the initialized
tapes through the final outer state by τ · max(2m + 10, C + 6W + 5), where
C is the solver’s per-matrix mean bound plus 4b + 10. The expectation uses the entire uniform
raw tape of τb + τ bits. Earlier answers may determine later queries. The bound amortizes query
reads and cleanup by charging tape growth to ordinary steps and installed replies.
`KeyOracle.adaptive_matrix_output` extends this run through a physical halt with the
result on a separate Boolean output stack. Reading stops at the first blank even when
more cells follow it. For an output of L bits, export adds exactly 2L + 3 transitions.
L is at most the input bit length plus 2τ.
`KeyOracle.adaptive_matrix_loader` starts on a single framed input and random tape.
It splits the outer and solver coins, computes W on the same input stack used by the tape loader,
and clears its scratch stacks. Its finite control costs 2b + e + 539 units, where e is the
width exponent. `KeyOracle.paper2_reduction_machine` connects those four stacks to the adaptive machine, exports
the result, and clears every auxiliary stack. One machine handles all inputs and fuel values for
the fixed outer program, solver, coin-block length and width exponent. Its expected transition
bound includes cleanup and averages over every uniform raw tape. The pinned checker verifies the canonical-path premise and identifies the same
raw-tape output law with Paper 2’s worst-case output law on encodings of solutions.
[Paper 2 proof of the raw-tape output law](scripts/paper2_v1.lean#L1100)
The resulting bound depends on the upstream program’s state count, width exponent and runtime
exponent. A numerical worst-case hardness estimate requires bounds for those quantities.
[Upstream simulation theorem](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/proof/QL/Consistency/Turing/Oracle.lean#L737-L750)
Protocol security also requires a SHAKE gap and a worst-case hardness bound.

`KeyOracle.seeded_paper2_solver` gives the uniform-matrix solver used by the machine
theorem a success lower bound starting from a deployed seeded run. The caller identifies the
driver on deployed SHAKE and supplies the SHAKE distinguishing gap. Driver fuel bounds
raw calls on every consistent oracle table. A tighter call bound can be supplied separately.
The lower bound deducts that gap, the sampler error, the mean driver simulation work on
winning tapes divided by one plus the inner cutoff, and the answer machine’s mean work bound
divided by one plus the outer cutoff. An exhausted or malformed driver report yields no
framed witness. Both cutoffs and the prover’s randomness budget remain parameters.
The pinned Paper 2 checker accepts the solver’s tape distribution by its mass on every bit
string. `KeyOraclePaperAnswer.fairTape_mass` proves that mass for the VCVio sampler.

For a valid module-lattice basis and positive residual uniform-solver success δ at most one,
the pinned proof counts the complete raw tapes whose output encodes a valid lattice solution.
Their fraction is at least 1 − 2⁻¹⁰⁸⁸ once the outer fuel covers the reduction.
`KeyOracle.paper2_machine_deadline` transfers that fraction to the machine’s canonical output
within any transition deadline D, deducting at most its mean transition bound divided by D + 1.
The same machine handles every valid input and deadline.
For a requested success s below a proved raw-tape success p, the theorem derives a
sufficient deadline of ⌊M / (p − s)⌋ transitions from the mean bound M. This bounds the
reduction’s running time. Pricing the seeded commitment also requires a hardness bound
for the resulting worst-case lattice problem at that time and finite control size.

`KeyOracle.deployed_driver_paper2` specializes the transfer to the oracle driver run against
deployed SHAKE on the seed and prover tape. Lean proves agreement on every tape and derives
the raw-call bound from the driver's fuel. Fuel counts driver instructions and oracle calls.
The SHAKE distinguishing gap remains an explicit assumption for this driver.

`KeyOracle.seeded_from_worst_case` combines the SHAKE driver and the physical machine
in one conditional bound. Choose a residual uniform-solver success δ with 0 < δ ≤ 1.
The pinned checker supplies the basis family, fuel, unary parameter, and output predicate
for the shared transfer premise. The hardness assumption quantifies over every finite machine
within the derived control bound. For each machine it requires some valid basis on which
the machine reaches at most the specified success by the derived deadline, with the reduction’s
random-tape length for that basis. Under that assumption the deployed driver's success is
strictly below δ plus the SHAKE gap, sampler error, and the two clock losses.
The upstream state count and simulation exponents remain parameters of this calculation.
[Pinned instantiation of the basis transfer](scripts/paper2_v1.lean#L1162)

`KeyOracle.seeded_derived_clocks` bounds the same driver's success strictly below
δ + the SHAKE gap + 2⁻¹¹³². Both simulation deadlines are derived. Every fresh oracle
answer moved into the cache consumes one tape entry, so the number of stored records
never exceeds the original tape length. The inner deadline covers that cache scan,
the largest valid matrix offset, and all driver steps up to its fuel. Input length, the pointwise transition bound, and the maximum number of pushes per
transition bound the output length and the witness conversion time on each winning tape. These deadlines preserve
every winning report and determine the solver profile used in the worst-case hardness assumption.
The adjustable-clock claim accounts for winning reports that time out at the chosen limits.
This theorem quantifies over a finite-fuel oracle driver. The machine coverage used to
apply it to an admitted attacker is given below.

`KeyOracle.admitted_attacker_cutoff` starts from every attacker admitted by the original
expected-time profile. For uniform 32-byte seeds and any output event, stopping its machine
at D transitions changes the event probability by at most T/(D + 1), where T bounds expected
transitions on 256 input bits. At T · 2ᵇ transitions it returns the original output on every
seed and tape, where b is the attacker's randomness at that input length. The theorem charges
the clocked machine's control and running time. It applies before translating the machine
into the oracle driver.

`KeyOracle.admitted_machine_instructions` covers the instruction translation for any
machine with finite stack alphabets. From preloaded stacks, each source transition takes
one target transition, including the transition to halt. Input, scratch and result ports
retain their original contents. A translated statement uses at most (w + 2) times its
original syntax nodes, where w bits encode every stack alphabet including the empty marker.
`KeyOracle.attacker_input` loads the concatenated seed and random tape from the driver's
result port, inserts the source machine's input delimiter, and reaches its encoded initial
configuration with all three ports empty. This takes one transition with exactly
(w + 3)(n + b) + w + 3 instruction nodes for n seed bits and b random bits.
`KeyOracle.attacker_output` reads one byte plane that distinguishes the two output symbols.
It restores the original bit order, halts with the bits on the result port, and takes 2m + 2
transitions for m output bits. `KeyOracle.attacker_driver` assembles the loader, instruction
translation and exporter in one driver. If the original machine returns m bits in t transitions,
the driver returns those same bits from its public start state in t + 2m + 3 transitions.
`KeyOracle.admitted_seeded_bound` applies to every admitted attacker. One driver and one
fuel cover every 32-byte seed and random tape for that attacker. The finite control of the
chosen driver enters the worst-case hardness hypothesis. `KeyOracle.attacker_driver_control`
bounds that driver’s states, stack alphabets, labels and instruction nodes using only the
source control cap, seed length and random-tape length. The exact deadline T·2ᵇ can make
the resulting resource bound large. The driver simulates the original computation locally,
including any embedded SHAKE computation. Bounding the deployed-to-ideal success gap for
this driver and pricing worst-case lattice hardness remain quantitative assumptions.

`KeyOracle.profile_msis_advantage` concludes the public `OpenSecurity.msis_advantage`
predicate for the whole admitted profile. For any deadline D, an attacker that finishes
within D source transitions keeps its output. At source control cap C, its initially empty
output stack holds at most DC bits after D transitions. The driver therefore needs at most
D + 2DC + 3 transitions. The theorem charges at most T/(D + 1)
additional success for longer runs. The composed bound also includes δ from the lattice
reduction, the assumed SHAKE gap, and the sampler loss. D can be chosen to balance that
error against the resources at which the hardness assumptions must hold.

`KeyOracle.compiled_shake_gap` measures what the SHAKE assumption requires of the generic
machine translation. On each seed and tape, even at timeout, the driver produces its report
without consulting the matrix oracle. `KeyOracle.fixed_report_uniform` gives the exact uniform probability for a fixed report. It is
q⁻¹⁰⁸⁸ when it decodes to a short nonzero vector and zero otherwise. Ideal word sampling adds at most 2⁻¹¹³². The least comparison gap is therefore
within q⁻¹⁰⁸⁸ + 2⁻¹¹³² of the driver's deployed success. In particular, assuming a small gap
for these drivers already assumes essentially the desired seeded hardness.
`KeyOracle.profile_from_compiled_shake_gap` quantifies this consequence for all admitted
machines and charges T/(D + 1) for the time cutoff. Conversely, `KeyOracle.compiled_gap_from_profile`
shows that direct seeded hardness implies the compiled gap bound with the same timeout allowance.
Direct seeded hardness, or a separate
argument relating internally computed SHAKE to consistent oracle calls, remains necessary
to assign a numerical security level along this route.
