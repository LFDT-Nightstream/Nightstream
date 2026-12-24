# What is trusted

Everything that, if wrong, could make a claim of this project false without a failing check. A
claim is a target in `formal/tests/` (a `def … : Prop` closed by a library theorem), a number in a
decision record, or a test vector. `formal/STATUS.md` lists every target with its axioms, the
named assumptions it takes and a fingerprint of the definitions it states. The layout follows
Plonky3-lean's `TRUST.md`.

[Differences between paper experiments and deployed v1](formal/DEVIATIONS.md)

## 1. The Lean kernel and toolchain

`formal/lean-toolchain` pins `leanprover/lean4:v4.36.0`. Every theorem is checked by the kernel.
The static gates reject `native_decide`, `ofReduceBool`, `implemented_by` and `extern` in project
source, except for marked rejection tests. Lean 4.36 also generates compiled constructor-tag
overrides. For a project type the audit checks that the kernel definition returns each constructor’s
ordinal and the runtime helper reads the same value’s tag directly. It rejects other compiled-body
overrides in the project dependency closure. `decide +kernel` runs in the kernel. Each
`@[csimp]` replacement is a kernel-checked equality between a definition and its faster body.

Compiled code is trusted only where nothing is proved. The `#guard` lines of the tests and the
executables in `formal/ProtogaLattice/Implementation/Export/` that write `vectors/` run on Lean's compiler and
runtime. A guard is a check, not a claim: no theorem rests on one, so a compiler bug could make a
guard pass or a vector wrong, but not a theorem false. A value that a claim needs is a theorem,
such as the proof's 5952 bytes (`V1LaneProofLen`). The vectors are values of the executable
reference, which agreement theorems equate to the specification, with these exceptions.
`vectors/params/v1.json` Lean emits from the profile's definitions. The assignments in
`vectors/circuit/` and `vectors/lane_package/` come from glue that fills each witness batch into
an array, which no theorem equates to the prover's fill (DR-018, Phases 3e-iii and 6b). Lean checks
every row on these assignments before it writes.
`vectors/ivc/` and `vectors/compressed/` (except `vectors/compressed/akita_root_descriptors.bin`,
which Lean emits in `formal/scripts/kind15_root_descriptors.lean`) come from Rust (DR-018, Phase 7c; DR-028, unit C8), and
`vectors/poseidon2/v1.json` from `paper/checks/poseidon2_params.py`. The rank-16 profile adds
Lean-emitted suites in `vectors/rq/toom8x4.json`, `vectors/compression_v2_binding/`,
`vectors/sampler_v2/`, `vectors/params/v2_key28.json`, `vectors/lane_fs_key28/`, and
`vectors/lane_package_key28/` (using the same checked witness-fill glue as `vectors/lane_package/`),
all of which carry a top-level `theorems` list. Every vector file that includes a `theorems` list
(whereas `vectors/kernels.json`, `params/v1.json`, `ivc/ivc_v1.json`, `compressed/compressed_v1.json`,
`poseidon2/v1.json`, and several older fixture files omit one) has its cited Lean names checked by
`formal/scripts/doc_names.py`. DR-027's unit F4
deleted DR-015's step's, DR-020's refresh's and the two-slot IVC's families. DR-030's unit H6e
deleted the families of DR-027's stacked step on the position cube, its `F'` and its IVC. Both
deleted the families' exporters and checkers too.

## 2. Mathlib and the build cache

Mathlib `v4.36.0`, at the commit locked in `formal/lake-manifest.json`. The targets are stated in
Mathlib's terms (`ZMod`, `MvPolynomial`, `Finset.card`, …), and a wrong Mathlib definition would
give a wrong claim.

`lake exe cache get` downloads prebuilt Mathlib `.olean` files, and `lake build` does not re-check
them. Re-checking the environment with `lean4checker`, or building Mathlib from source, removes
this layer.

The Linux comparator job exports four deployed v1 statements and replays the solution proofs with
Lean and the toolchain’s bundled Rust kernel, nanoda. The allowed axioms are propositional
extensionality, quotient soundness and classical choice. The shared statement module imports
PGL definitions. Review its statement changes together with the transitive fingerprints in the
status report. Agreement of the kernels leaves the interpretation of the protocol and its
correspondence to the Rust implementation to separate review.
[Frozen statements](formal/comparator/Trusted/V1.lean) · [Linux check](formal/scripts/check_comparator.sh)

## 3. The statements

A target is only as right as its statement. Each is a literal `def … : Prop` in Mathlib terms,
closed by a library theorem, so a proof that drifts no longer typechecks against it, but the
statement itself is read by people. `formal/STATUS.md` pins a fingerprint for each target: a hash
of every project definition its statement reaches. A change to a definition a claim depends on
changes the fingerprint, so CI fails until `STATUS.md` is regenerated, and the change shows in its
diff. The hash is of content, with proofs erased and each definition standing for its own hash, so
it does not move when a declaration moves or when Lean names a hoisted proof, a matcher or an
unnamed instance differently (`status.py --self-test` plants both cases).
`formal/scripts/doc_names.py` checks that every Lean name cited in the decision records, the
errata, this file, `AUDIT.md`, `SPEC.md`, `paper/recursion-costs.md`, the READMEs and the vector
files exists. Both scripts check themselves on
planted cases (`--self-test`, in CI). Two kinds of statement need the most care:

- **The paper as printed.** Targets in `formal/tests/Paper/` encode this project's reading of the
  paper pinned by SHA-256 in `paper/errata.py`. A misreading gives a true theorem about the wrong
  statement.
- **Numbers.** Targets that pin a parameter (`formal/tests/V1/Profile.lean`, `Knowledge.lean`,
  `Chain.lean`, `StackChain.lean`, `LaneStep.lean`, `LaneRun.lean` and `Binding.lean`) are checked
  by the kernel, but which number matters is decided in the decision records.

## 4. Assumptions and cited theorems

The [audited inventory](formal/STATUS.md) lists named assumptions for each target.
DR-018's Assumption 1 applies to the IVC history and memory reductions. Opening knowledge
enters the compressed-history results and the linked Starstream create soundness theorem.
The registered whole-run and Small create checkpoint results additionally require a checkpoint coupling.
The extraction theorems end in an explicit alternative instead:
valid witnesses, or a solution of Module-SIS at a stated instance, and for the IVC's knowledge also
a collision of the state hash. What makes them security claims lies outside Lean:

| What | Where it is used | Status |
|---|---|---|
| Module-SIS is hard at v1's instance `(κ, m, N, q, β) = (17, 2^19, 64, q, 16777216)` | The alternative output of every extraction: `V1LaneBindKnowledge`, `V1LaneStepTreeSS`, and the chain of `V1LaneFoldChain` and `V1LaneKnowledge`, whose every node is at most 12484608 and within `chainMSIS` = 16777216, on the circuit's key of `2^19` ring elements, which `V1MSIS` pins (DR-027, "Dropping the refresh"; DR-030, section 4; DR-033, item 5). Without the refresh it is v1's largest bound. `V1LaneBindKnowledge` covers keys up to this width, `2^19`, and a solution on a narrower key pads to one on a key of this width that begins with it (`MSISPadWidth`) | Estimated (section 5): by `msis_cost.py`, which CI runs and which agrees to 0.005 bit in each cost model with the lattice estimator's run at v1's rank, bounds and key of `2^19` ring elements, the chain's bound 16777216 included. At κ = 17 that bound gives 177.40 bits in the estimator's default model and 137.27 in ADPS16 quantum core-SVP on v1's key (computed, DR-033). κ = 16 would give 126.14 there, and at least 120 on every bound (computed); v1 keeps κ = 17. `Params.MSISHardFor` names the owner's verdict; for a verdict antitone in the bound, hardness at the chain's instance gives it (`V1MSIS`) |
| AFK22's Theorems 1 and 3 (Attema, Fehr and Klooß, J. Cryptology 36(4), 2023): special soundness on trees gives knowledge soundness with error `Er(k; N)`, by an extractor of `K = ∏_i k_i` expected prover calls, and `(Q + 1) Er` after Fiat–Shamir against `Q`-query provers | DR-012's 120-bit count: one step's `Er` lies between `235/2^128` and `237/2^128`, below `2^−120` (`V1LaneKnowledgeErrors`) | Cited, not stated. Lean proves the premise, the whole step on the lane cube special sound on trees at the arities counted (`V1LaneStepTreeSS`). The extractor needs `2^38 · 3 · 9^25` expected prover calls, between `2^118` and `2^119` (`V1LaneKnowledgeErrors`), about `2^118.83` (computed). Module-SIS gives 137.27 bits in ADPS16 quantum core-SVP at the chain's bound on v1's key (the row above), so a reduction through this extractor keeps about 18.4 of them (computed), far below the target, and this route gives no concrete knowledge bound at 120 bits. Only the binding route does, with no assumption beyond MSIS: threshold below `3/2^121`, about `2^−119.49` at v1's CCS (computed), and fewer than 365 expected prover calls for any shape within the 255-unit budget, 346.09 at v1's (`V1LaneBindKnowledge`, `V1LaneBindArithmetic`; `step_security.py`, computed) |
| Challenges uniform in `E` and `C` (DR-027, The review, risk 2) | Every knowledge error and the binding route's threshold, so the step's margin: at `2^19` it spends 236 of the 255 units that keep a sum below `2^−120` at `\|E\| = q²` (`V1LaneBindShapes`) | Assumed with the next two rows. Lean states every error for uniform challenges: `V1LaneKnowledgeErrors` counts each challenge's bad values out of `\|E\| = q²` or `\|C\| = 5^64`. The transcript draws an element of `E` as two field elements of the sponge, which is uniform on `E` when they are (inferred), and a challenge of `C` within `2^−173` of the uniform law from uniform elements (`V1DrawLaw`). DR-027's stacked step rested on the same assumption (DR-027, The review) |
| Fiat–Shamir for the non-interactive step that Rust runs | The deployed verifier | Not proved. Lean proves what the verifier accepts (`LaneFSVerifyAccepts`: DR-027's stacked front end on the lane cube at the challenges the transcript gives, then the fold's output at degree 1), why it rejects (`laneFsCheck_eq_error_iff`, `LaneFSRejectsLength`) and completeness (`LaneFSHonest`). For the AFK22 route, `(Q + 1) Er < (Q + 1)/2^120` for Q queries is arithmetic on the cited theorem, and Lean proves it at v1's step, whose `Er` is below `237/2^128` (`V1FiatShamirErrors`, `V1LaneKnowledgeErrors`). It gives no concrete level, since that theorem's extractor makes about `2^118.83` prover calls, which leave about 18.4 of the 137.27 bits that Module-SIS gives in ADPS16 quantum core-SVP at the chain's bound on v1's key of `2^19` ring elements (computed). For the binding route no published theorem gives Fiat–Shamir (DR-002). DR-013 (accepted) names the assumption, as SuperNeo does, against the actual verifier and the binding route's success event, and starts a proof. Lean proves the random oracle's escape bound (`OracleEscapeBound`, adapted from Ironwood), a uniform permutation's escape bound (`PermEscapeBound`), the capacity collisions (`CapCollisionBound`, specialized to v1 by `V1CapCollision`), that the sponge's calls are queries to the permutation's oracle (`SpongeOnPerm`), and that a step makes at most 177 of them at state width 0 (`V1LaneSpongeCalls`). Lean also proves the sponge's trace in DR-008's adding mode (`DuplexTrace`), that Chiesa and Orrù's BackTrack and LookAhead never err on a trace of a permutation with no capacity collision and that BackTrack keeps what it finds (`BackTrackUnique`), that after any adversary BackTrack at the sponge's own calls returns its root and blocks (`BackTrackHonest`), and that for Q ≤ q¹², BackTrack is stable outside a set of permutations whose share is bounded by the v1 collision term (`V1BackTrack`). The simulator of their proof (their sections 5.4 and 5.5), Lemma 5.1's bound, the experiment against the actual verifier, the challenges' bad sets and the forking step are not yet stated. Until they are, no number covers the non-interactive step (DR-013, decision 3 and Next) |
| DR-018's Assumption 1 (A1), that v1's non-interactive fold verifier is knowledge sound, with one error `ε` for every admitted adversary, even against a prover whose circuit computes Poseidon2 and the commitment. Since DR-027 that verifier is the stacked light fold below the cap, on the lane cube since DR-030, and v1 has no refresh | IVC knowledge soundness (`V1LaneKnowledge`, and with compressed final proofs `LaneFinalKnowledge` and `V1LaneFinalKnowledge`, through `IVCLemma17`) | A named hypothesis, `Assumption1`, taken with Lemma 17's composition premise `Closed`. The [v1 computational claims](formal/ProtogaLattice/Claims/Security/Open/Security.lean) instantiate admission and efficiency with finite machine control, a bounded random tape and an expected transition bound on each encoded input. Table-free polynomial recursive updates and bounded child-tape composition are proved in `RecursiveUpdate.closure`, `RecursiveUpdate.adaptive_runtime`, and `RecursiveUpdate.adaptive_child_bounded`. Constructing a compact fold extractor and proving end-to-end (A1) soundness for the deployed verifier remain open under DR-018's (A4). (A1) extends DR-013's assumption, and Lean states neither DR-013's transfer nor a derivation of (A1) from it (DR-013, Status). No number bounds `ε`, and Lemma 17's rewinding gives no concrete level at 64 steps, so the claim there rests on (A1) as a heuristic (DR-018, item 5) |
| Akita's knowledge soundness with the error `εAkita` (DR-028, section 7) | The compressed final verifier with Akita's openings (`LaneFinalRealSound`) and the IVC's knowledge with compressed final proofs and Akita's openings (`LaneFinalRealKnowledge`, `V1LaneFinalKnowledge`) | A named hypothesis, `AkitaKnowledge`, in the shape of SuperNeo's `FinalVerifier.AkitaKnowledge`, which its `FinalVerifier.real_soundness` takes as a hypothesis and its `FinalHistory.real_soundness` takes for one prover (SuperNeo's Lean at `b4e170d`). It says that for every prover with Akita's openings there is a prover of the game with ideal openings and the same `Q` queries whose probability of the target's event is at most `εAkita` lower. The event is an accepted run that the verifier in the clear rejects with every witness of its `U_n` and its last fresh instance, or a false history of a run. With ideal openings Lean proves the rest. The verifier's bound is `Q · error` (`LaneFinalSound`), with `error` at most `2^−120` at v1 for up to 64 runs, 128 claims (`CompressLaneError`), and each run's knowledge error is `(L − 1) ε + Q · error` (`LaneFinalKnowledge`), since the compressed final proof has no last fold (DR-033, item 6). No number bounds `εAkita`. One premise of Akita's extractor, that challenge differences are units, is proved (`AkitaRingUnits`). Akita's Fiat-Shamir proof is in the classical random-oracle model only, and Akita is unaudited (DR-028, Open). For SuperNeo's parallel Lean formalization of Akita's key30 schedule, fold, and extraction, see SuperNeo PR #296 (`5fd5f2ae`); `formal/tests/Meta/PremiseAudit.lean` adopts its fail-closed premise audit (credited in `NOTICE`) |
| Runs of at most 64 steps | The IVC's run | Lean proves extraction backwards deterministically, every node's binding break bounded, over a run of at most 64 folds from the zero accumulator: a node with `j` folds below it at most `6T(8192 + 128 j)`, so every node at most 12484608 and within 16777216, and the witness at `8192 + (64 − d) · 128` at depth `d` (`V1LaneFoldChain`). For the IVC, `V1LaneKnowledge` proves knowledge soundness in Lemma 17's shape at v1 from (A1) and `Closed`, for every application block that fits, at the one size Lean emits, `2^19` (DR-030, DR-033). For every admitted adversary whose claims take at most `n` steps, `n` stages of efficient extractors leave at most an `n ε` share of its tapes and coins with an accepted claim and no valid extraction. A valid extraction is the application's witnesses of the run, a collision of the state hash or a Module-SIS solution at 16777216. Without (A1) nothing probabilistic covers a run, since nesting one step's binding-route extractor in the next multiplies the cost at every step (inferred, DR-002). The IVC verifier is proved to accept exactly what HyperNova's Construction 2 accepts over v1's step (`V1LaneVerifyAccepts`, in `LaneIVCTargets`), and at v1 every honest run of at most 64 steps (`V1LaneComplete`). It rejects a longer run (`SPEC.md`, Algorithm 5) |
| Whole-run memory checking in Lean, which no Rust code runs since DR-038 (DR-037, with DR-033's three copies over `F`): the run's three challenges uniform after its records | Memory checking on the IVC (`V1LaneRunMemory`, `V1LaneRunMemoryBlock`, `V1LaneRunMemoryJoined`) | Lean proves the whole-run check's deterministic soundness and completeness (`WholeRunMemorySound`, `WholeRunMemoryComplete`), the fingerprint of a tuple's word `v + 2^32 · t + 2^(32 + W_ts) · g`, at most `m` bad challenges a copy and an `(m / q)^3` share over three independent copies of `F` (`MemoryFingerprint`), the whole-run challenge game, where the records come after the run's one challenge and a retry that names other records exhibits a Poseidon2 transcript collision (`WholeRunMemoryGame`, `V1WholeRunMemoryGame`), and the memory round under state restoration, where the prover names the run's records and then draws its challenge: at most `Q (m_run / q)^3`, and on Small's geometry at most `2^−142` a query (`WholeRunMemoryRound`, `V1WholeRunMemoryRound`). On v1's IVC a bad challenge is an explicit alternative of the extraction, beside collisions of the state digest, the claim digest, the record chains and either lane's state hash, and Module-SIS solutions (`V1LaneRunMemory`). Not proved: that the deployed challenges, which the circuit derives from the chain roots by the Poseidon2 transcript, behave as the game's uniform draws. SuperNeo leaves the same step open. The memory check is two blocks of v1's rows, a step block of `n` Nebula steps and a close block, with the state digests and the record chains on DR-008's Poseidon2. They refine the whole-run step and close (`RunBlockRefines`, `CloseBlockRefines`). The cells of the step block, alone or, in DR-030's unit H7b2, joined to an application's cells that read its view (`RunBlock.joinCells`), and those of the close block define blocks with the same valid witnesses and next state (`RunBlock.memoryCells_block`, `RunBlock.joinCells_joined`). `V1LaneRunMemoryBlock` and `V1LaneRunMemoryJoined` prove, for every valid plan whose blocks fit the step, that the assembly on cells of `F'` alone and those cells is the CCS of v1's IVC with the block they define, and `V1LaneRunMemory` for the two lanes. The first test plan's step block fits from `2^17` columns (`RunFirstPlan`). On Starstream's Small geometry with 47 state words, the step block of one step takes 144,464 of v1's `2^19` ring elements with `F'`'s and the close block 229,660 (`RunBlockSmallFits`, `CloseBlockSmallFits`). Four forms give `z_{i+1}` of each block (`RunBlockNext`) |
| DR-008 models the Poseidon2 permutation as ideal, and DR-011 models SHAKE128 as a random oracle. For the IVC, the state hash is collision resistant, DR-018's (A2) | The transcript, the key and the IVC's state hash | For a public v1 gamma address, comparing one oracle reply to the locally computed duplex value succeeds with probability one on deployment and exactly 1/q² for an independent uniform entry (`HistoryExtraction.gamma_public_comparison`). The ideal gamma retry bound therefore needs a transfer specific to protocol success. Lean's Fiat–Shamir theorems hold for every hash (`LaneHash`). A collision of the state hash is an output of `V1LaneKnowledge`'s extraction, and `V1LaneStateHashBinds` (in `LaneIVCTargets`) makes it a collision of DR-008's sponge on two different inputs or of the accumulator digest on two different accumulators. On the framed A2 wire, one collision evidence string exists for every seed, with both counters and hash-key fields zero (`PrimitiveSecurity.state_hash_profile_limit`). Because `laneAccDigest` is unkeyed across seeds, a non-uniform affine-time TM2 wins even the keyed structured state-hash game with probability one across all 256-bit seeds without a per-seed lookup table (`PrimitiveSecurity.keyed_structured_polytime_limit`, `PrimitiveSecurity.keyed_hash_polytime_limit`, `PrimitiveSecurity.keyed_structured_branch_split`). For the checked kind-14 reporter’s canonical collision encoding, 1,554,732 control units and a time allowance of `n + 2` suffice for success one in the primitive game (`ClearFile.accumulator_report_limit`). These counting proofs neither compute colliding inputs nor show they arise in an accepted history. `PrimitiveSecurity.keyed_break_zero_on_state_branch` proves that this bypass has probability zero on the seed-keyed state branch, and `PrimitiveSecurity.compact_split_keyed_history` assumes a budgeted keyed-state bound. For each admitted attacker, a single admitted extractor must bound its probability of missing a report and its probability of returning a valid, reached accumulator collision from that attacker’s accepted statement. For the checked kind-14 extractor, `ClearFile.seeded_reached_accumulator` charges only reached collisions at iteration two or later, and `ClearFile.reached_accumulator_fold` recovers its checked fold openings. `ClearFile.seeded_prefix_descent` follows each accepted shorter file and charges the frequency at which a reached collision emits a rejected child. Quantitative bounds on that rejection frequency, replay loss and the deployed primitive advantages remain open. [A2 resource limit](formal/ProtogaLattice/Claims/Security/Primitives.lean) |
| The statement digest `pgl/pp` binds the key and the CCS | Strong Fiat–Shamir (DR-007 item 1): the challenges depend on the relation through `pp` | Proved up to a collision of DR-008's sponge, for setups of any shapes whose CCS words lie below `q`: the CCS's encoding is injective and begins with its shape, so two seeded setups with the same digest are the same seed, `κ`, `m`, shape and CCS, or the sponge collides (`PPBindsSetup`). For the golden circuit the word bound is a compiled `#guard`, not a theorem: the kernel does not reduce the circuit's generator (`decide +kernel` gets stuck after 154 s, measured 2026-10-25). The IVC's verifier derives `pp` itself from `F'`'s decider key (`LaneIVC.pp`; DR-011, accepted), as Rust's seeded setup does (`LaneSetup::new`). The `lane_fs/` vectors and the `lane_run/` runs use explicit keys and carry fixed bytes for `pp`. The golden run of `lane_golden/` derives its key and `pp` from a seed, as `F'`'s package does. Since DR-014 the CCS's words end with its state width, so `pp` binds the public columns too |

The Small create's direct-assignment verifier uses the single-group W24 Akita opening. The six-lane compression bound assumes that the opening binds the same witness table before the fresh challenges and preserves the query budget. Applying it to the pinned Rust verifier requires establishing that assumption for this row. [Compression bound and hypotheses](paper/decisions/DR-034-direct-fresh-compression.md#security)

## 5. Numbers computed outside Lean

The scripts in `paper/checks/` compute what Lean does not:

- **MSIS security in bits** (`msis_cost.py`, `v1_security.py`). Lean pins every MSIS instance
  (`V1MSIS`) and emits v1's (`vectors/params/v1.json`). `msis_cost.py` computes the lattice
  attack's block size, dimension and cost from the attack's formulas, in plain Python at 60 digits,
  in CI, and certifies each block size with its margin. It checks itself against the lattice
  estimator's run (`msis_estimates.py`, with Sage, not in CI) on all 24 recorded instances: the same
  block size and dimension, and each cost model's bits within 0.005. That run reproduces the
  paper's Table 5 and SuperNeo's published figure. It covers v1's instances on `X^64 + 1`: κ = 11
  to 21 at the chain's bound, 16,777,216, at v1's key width `2^19`, and the fold's, a run's first
  node's and the binding route's bounds at κ = 16 and 17 on `2^19`, which the estimator ran for
  DR-033's item 5 (computed). So v1's MSIS figures are the estimator's own, and CI rechecks them
  through `msis_cost.py` on every change. The formulas are a model of the best known attacks, not
  a proof, and the cost models differ by tens of bits at the same block size: at κ = 17, v1's key
  width of `2^19` and the chain's bound 16,777,216, v1's largest since DR-027, 177.40 bits by the
  estimator's default model, 151.26 in classical core-SVP and 137.27 in quantum core-SVP
  (computed, DR-033). This is the weakest layer of v1's security claim.
  `msis_estimates.json` records the estimator's commit and Sage's version.

  The deployed Module-SIS assumption bounds a solver that sees the 32-byte setup seed and can
  recompute the DR-011 matrix with SHAKE128. The application-framed and bare vector games
  transfer in both directions. `PrimitiveSecurity.framed_msis` charges for removing a header.
  `PrimitiveSecurity.framed_msis_converse` wraps any bare solver with a fixed application
  header of h bits, charging one additional transition and 2h + 3 control units with the
  same random tape. At a requested success probability, `PrimitiveSecurity.msis_framed_work`
  and `PrimitiveSecurity.msis_primitive_work` compare the least work in these games under
  any pricing relation that charges the translated profile. A successful direct solver emits
  exactly 2³¹ bits. At success probability s, its control size times its expected transition
  budget on 256-bit inputs must reach s · 2³¹, since its binary output stack starts empty
  (`PrimitiveSecurity.msis_work_output_floor`). This accounts for writing the vector. The
  computational hardness of finding its coefficients is a separate assumption. Malformed vectors lose in both
  games. An independent uniform matrix matches the
  recomputed first entry with probability `q⁻⁶⁴`. The VCVio sampler comparison bounds the
  padding loss between the ideal word sampler and a uniform matrix by `2⁻¹¹³²`, even when a
  solver chooses its vector after querying matrix entries. For a supplied attack budget,
  `KeyOracle.msis_budget` bounds success by `η + 2⁻¹¹³² + δ`. Each admitted attack needs an agreeing
  oracle solver in the resource class covered by the uniform-matrix hardness bound `η`.
  The bound `δ` covers the excess short-vector success on fixed SHAKE128 over ideal words.
  The generic machine translation computes its output locally on each seed and tape. It makes
  zero matrix-oracle calls, so its report is independent of the ideal matrix conditional on that
  seed and tape. Its least comparison gap is within `q⁻¹⁰⁸⁸ + 2⁻¹¹³²` of its deployed success
  (`KeyOracle.compiled_shake_gap`). Assuming a small gap for every translated driver therefore
  already supplies essentially the seeded hardness assumption. The uniform-matrix work estimate
  alone cannot justify that gap. `KeyOracle.profile_from_compiled_shake_gap` accounts for the
  additional timeout loss at any chosen simulation deadline.
  `KeyOracle.msis_paper2` feeds the external Paper 2 Theorem 10.2 check in
  `formal/scripts/check_paper2.sh` (against pinned `formal-math` `487d5598`, outside GitHub CI;
  `formal/scripts/check_formal_math_tm2.sh` separately checks its word-RAM-to-Mathlib-TM2
  simulation theorems). At `δ = 2⁻¹⁰⁰` and dimension 1,088, that reduction's SIVP approximation
  factor lies in `(2⁵³, 2⁵⁴)` (per-dimension root near 1.034), which is looser than practical
  lattice reduction and does not establish a concrete 100-bit worst-case SIVP bound.
- **Akita key30 MSIS security in bits** (`paper/checks/akita_msis.py`, `paper/checks/akita_msis_estimates.json`,
  run in CI by `.github/workflows/paper.yml`). `TerminalCubic.kind15_akita_msis_instances` pins the
  75 unique Akita commitment matrices across all six registered key30 schedules and their 24
  Pareto-dominating instances, cross-checked against all four pinned schedule files by
  `formal/scripts/kind15_profiles.lean`. Using `msis_cost.py`'s 60-digit formulas, all five L2
  instances score at least 173.57 bits in ADPS16 quantum core-SVP (175.43 bits at Lean's proved
  terminal comparison radius `61,877,599,001,600`), and all 70 L_inf instances score at least
  177.55 bits under the active-sublattice l2 bound (at least 107.86 bits ADPS16 quantum and
  144.47 bits MATZOV under the looser full-width l2 relaxation).
  For the separate kind-17 direct-fresh key30 schedules, widths 26 and 27 give 106.27
  ADPS16 quantum bits and 142.81 MATZOV bits under the full-width relaxation. These are
  single-matrix estimates. The protocol security claim also depends on reduction losses.
  A reported Module-SIS break carries a short nonzero kernel vector for the loaded terminal
  matrix. The catalog compares parameters across schedules. Using a hardness bound for
  a different matrix requires a reduction for the two key distributions.
  `TerminalCubic.kind15_registered_runs_verified` proves that an accepted kind-15 file
  uses the pinned v1 seed and replays all seven levels. The caller supplies the registered
  key, and the verifier compares its encoding with the exact key30 artifact. `TerminalCubic.kind15_registered_fixed_transfer` takes a checkpoint coupling for
  every attacker admitted by the machine profile, an ideal query budget and upper bounds
  on checkpoint misses, digest collisions, capacity collisions and terminal Module-SIS.
  A terminal hardness assumption must cover the fixed matrix, including key-specific advice
  and extraction costs. The clear-history rank-17 assumption averages over fresh DR-011 seeds.
  Constructing that coupling through levels 0–6 remains open. Uniformly sampled setup
  seeds in `OpenSecurity.seeded_compressed_opening_transfer` describe a hypothetical
  verifier family. The deployed key constructor accepts only bytes 0 through 31 in order.
  If some accepted file has no valid history, a machine with control at least its bit length
  plus 14 and time at least n+2 at each input length n can submit it with probability one.
  Under transfer, `CompressedTransferSupport.on_file` then forces ideal success plus transfer
  error to be at least one. Existence of such a file is a premise. A uniform asymptotic
  claim would need a security-parameter family and an advice model. A random-oracle
  claim would need to specify what is freshly sampled, when advice is fixed, and how
  the oracle experiment relates to deployed Keccak. Sampling a compression key at setup
  would change the registered key and verifier. None of these model changes is assumed here.
  [Fixed-file theorem](formal/ProtogaLattice/Proofs/Compression/Transfer/Support.lean) ·
  [Deployed key selection](crates/protogalattice/src/compress/key.rs)
  [Seeded assumption](formal/ProtogaLattice/Claims/Security/Open/Security.lean) ·
  [First-entry comparison](formal/ProtogaLattice/Claims/Security/Primitives.lean) ·
  [VCVio oracle games](formal/ProtogaLattice/Claims/Security/KeyOracle.lean)
- **Clear-history extraction.** For a budgeted attacker, the Lean reduction constructs
  the opening chain forward on the original seed and tapes. Its witness-history failure
  probability is at most the sum of the stage opening errors plus δstate + δacc + δsis. For kind 14, `HistoryExtraction.kind14_extraction` constructs the root for the pinned package from the
  attacker’s encoded application cells, spans, count, endpoint slices and optional file. Malformed
  requests contribute no accepted claim. Application admission checks the sparse cells and layout geometry.
  Honest proving separately requires one-lane columns to fit in every valid witness.
  At each reached prefix, `OneStage` requires a budgeted machine with canonical opening
  outputs and a bound on its failure for accepted pending folds. Deriving that assumption
  for the deployed noninteractive fold remains open.
  δstate and δsis are primitive success bounds at the computed reporter budgets.
  δacc bounds a reached accumulator collision of the same selected chain.
  The physical reader pays for the initial finite lookup and the conversion of a joint expected
  running time into a bound for each input, which can introduce a factor of 2^(256 + a(256))
  in transitions. To assess the 100-bit target, compose the primitive advantage bounds at the derived
  reporter costs, then lower-bound the attacker work required for a stated forgery probability. [Public history reduction](formal/ProtogaLattice/Claims/History/Extraction.lean)
- **v1's parameters from the target** (`v1_security.py`). The script derives them from the 120-bit
  target, DR-002's scope choices (`L = 64` folds per accumulator, fresh bound `B = 1`, `k = 1`),
  the CCS's shape (degree 7, 4 matrices, its rows the `2^25` lanes of `2^19` ring elements) and
  κ = 17, and asserts that they equal Lean's, read from `vectors/params/v1.json`, which Lean emits
  from the definitions the targets pin: the parameter words, the MSIS instances, the step's rounds
  through its knowledge errors as exact fractions and its tree size, the binding route's error,
  threshold and cap, and the proof's bytes and the accumulator's elements, all of DR-030's step on
  the lane cube. The step's knowledge error bounds the size. `2^21` is the largest key at which it
  stays below `2^−120`, at `2^−120.01`, and `2^22` gives `2^−119.96`. v1's key is `2^19`,
  SuperNeo's compression key (DR-033, item 5), at `2^−120.12` (computed). κ rests on the
  chain's bound, 16,777,216. κ = 17 was the smallest rank at 120 bits on a key of `2^21`, where
  κ = 16 gave 116.60 bits in quantum core-SVP (DR-030). On v1's key of `2^19` κ = 17 gives 137.27
  bits there, and κ = 16 gives 126.14 and meets 120 on every bound in all three cost models
  (computed, DR-033). v1 keeps κ = 17. SuperNeo keeps κ = 18 (read, its `crates/neo-params/src/lib.rs` at
  `e57744b`), and the owner allowed v1's rank to differ on 2026-11-19.
- **Poseidon2's parameters** (`poseidon2_params.py`): the round numbers for `x^7` from the
  reference's security rules, reproduced on published instances, ePrint 2026/1905's bound, which
  needs 19 partial rounds where the rule gives 22, DR-026's constants for `q` from the reference's Grain LFSR, and the
  reference's conditions on SuperNeo's diagonal, which `vectors/poseidon2/v1.json` pins with
  the constants. It also checks that DR-007's printed parameter words are the
  ones the transcript checks use.
- **Recursion costs** (`recursion_costs.py`, `merged_costs.py`), estimates by construction, of
  DR-030's step on the lane cube.
- **DR-030's cost model** (`hybrid_costs.py`), for a record the owner accepted on 2026-11-21. It
  reproduces Lean's sizes of the stacked verifier and of `F'` at κ = 18 and κ = 16, the step that
  DR-030 replaced, asserts v1's proof, accumulator and digest calls against Lean's
  (`vectors/params/v1.json`, `V1LaneSpongeCalls`), and asserts every number DR-030 marks computed.
  Its inputs are H0's measured kernel rates and Starstream's column census, held as constants.
  Estimates by construction, as the recursion costs are.
- **DR-032's row at degree 7** (`step_security.py`). It asserts the step's units, knowledge error,
  binding threshold, round message and proof length on the lane cube at the row
  `a · b + s^7 = c`, SuperNeo's gate, at v1's key of `2^19` ring elements (DR-026, DR-030, DR-032, DR-033), where they are
  Lean's (`V1LaneKnowledgeErrors`, `V1LaneBindArithmetic`, `V1LaneSizes`). Lean proves `F'`'s rows
  and columns on the lane cube in one slot (`LaneFPrimeV1`), and `lane_package_check.py` evaluates
  every used row of its package.

Each script asserts its own outputs, and paper CI runs them.

## 6. Rust

`crates/` is not proved. It is checked by differential testing against `vectors/`. Lean emits every
family but `ivc/`, `compressed/` and `poseidon2/`, and the Rust tests reproduce every family of v1
byte for byte, including the cases that must be rejected. Python implementations independent of
Lean's executable code check every family, v1's `rq/`, `ccs/`, `lane_fs/`, `lane_run/`, `golden/`,
`lane_golden/`, `circuit/`, `lane_package/`, `ivc/` and `compressed/`
(`vectors/*_check.py`), and `paper/checks/v1_security.py` checks `params`. `compressed_check.py`
checks every check that needs no transcript and treats Akita's bytes as opaque. `lane_package_check.py`
re-runs the package's witness program, checks every used row and recomputes `pp` over the
assembly's words (DR-018, Phases 3e-iii, 6b and 7a; DR-030, unit H6e). The reject cases of
`lane_fs/step_reject.json` and `lane_run/decide_reject.json` record why each one is rejected
(for a step, the verifier's own reason, `laneFsCheck`) and the outcomes of the final checks, and
every check is the only one that fails in some case, as is the canonical check in each kind of the
proof's parts (the coefficient rounds, the position rounds, the values, the claims and `F`). So a
verifier that skips a check, or skips canonicity in one kind of part, accepts one of them. Lean's
emitter and `lane_fs_check.py` both check this. Rust writes `vectors/ivc/` after
`lane_ivc::verify_lane_ivc` gives each case its reason, and `vectors/ivc_check.py`, a second IVC verifier
in Python, checks them (DR-018, Phase 7c; DR-030, unit H6d). Lean emits `F'`'s package and its
golden base step's assignment (`vectors/lane_package/`), and Rust reproduces the assignment word
for word. Rust reproduces the 65 boundary digests of DR-038's counter run that Lean emits
(`vectors/joint_memory.json`, `vectors/joint_committed.json`), and `vectors/joint_memory_check.py`
recomputes them. Lean proves, at v1, what Rust's assembler must compute. For every
block of cells that meets `StepBuilder`'s invariants and fits, the assembly on cells of `F'` alone
is the CCS of the IVC with that block (`V1LaneAssembly`, from `v1_laneAssembleCells`), whose
validity is the block's cells holding (`Block.valid_ofCells`), and `ccs.bin` holds `F'` alone
(`xc_alone_v1`). These v1 targets hold at `2^19`, v1's one size, on v1's layout, each column its
own ring element. Nothing proves that Rust's assembler computes it. It is tested against Lean's
golden assembly at `2^19` on the interface, the layout, the word count, the used rows and
columns, the block's cells and `pp` (`crates/protogalattice/src/tests/lane_ivc.rs`), against the
R1CS packages' interface and `pp` at `2^20` to `2^23` once, before DR-019 (DR-018, Phase 9e), by
a rejection test for each invariant, and by the `assembly` fuzz target (`fuzz/README.md`).
`LaneAssembly::new` attaches an application on DR-033's span layout, one span an own column, 41
lanes a field value and one a bit, the lanes in column order 64 to an element, and Lean proves that
layout at every `ℓz` with its words in `pgl/pp` (`crates/DESIGN-HISTORY.md`, DR-030's unit H7b2, DR-033's
item 4). Lean emits `F'` at `ℓz = 17`, and at the wider `ℓz` Rust's
assembly picks `F'` alone is that package widened, with the same rows, cells and terms
(`v1LaneAlone_eq_padCols`). Constant-time behaviour rests on code review, manual inspection of release assembly, ARM's data-independent timing (DIT) enabled by `lane::prove_lane` and `lane::decide_lane` where supported, the CPU backend's blinded commitment, and the dudect test in `crates/protogalattice/src/tests/ct_timing.rs`.
It does not cover compression, which copies the witnesses into plain buffers for Akita's commitment and opening. Those are not constant time, and the buffers are not wiped.
Field conditional selections rely on `core::hint::select_unpredictable`, which Rust provides as a best-effort hint rather than a constant-time guarantee; compiler or build-profile changes can reintroduce data-dependent branches.
Release assembly inspection is manual and not enforced in CI, and the `ct-timing` job runs only nightly on a shared runner.
Full dudect runs have not been verified on a quiet machine, and `Secret::<Scaled>::add` shows an intermittent timing difference on aarch64 (`crates/DESIGN.md`, open question 8).
On Apple Silicon, compression with `Engine::Auto`, the default, or `Engine::Metal` assumes a
trusted local Metal device and driver. Both masked operands and their masks reside on that device.
`Engine::Cpu` keeps them on the CPU. GPU timings and the Akita
prover's digit-dependent range histograms fall outside the CPU timing checks above.

`.github/workflows/rust.yml` runs the Rust tests, the IVC's tests at v1's `2^19` in release (the
ignored tests that `--lib ivc_ -- --ignored` selects, such as
`tests::lane_ivc::ivc_lane_three_steps_at_v1` and `tests::lane_ivc::ivc_lane_cap_at_v1`), the IVC
vectors' regeneration with `vectors/ivc_check.py`, `vectors/compressed_check.py` on the committed
compressed vectors, strict clippy, the two wasm builds and the minimum Rust version.

### Compressed final proof lifecycle and profile gates

[`CompressedLifecycleProfileGates`](formal/tests/Exec/ExecCompressedLifecycleGate.lean) proves the front-door lifecycle admission and refusal gates for compressed final proofs in Lean (`defaultV1_refuses_key28`, `optInKey28_only_recursive_key28`, `retired_kind16_always_rejected`, `gate_decision_iff`, and `gate_admits_registered`), reusing `WireEnvelope.lean` framing, `CompressionKey.checkKappa`, and `Key28File.Key.record`.
Gate admission is necessary, not sufficient: body decoding, empty-run refusal, run-count mismatch, 64-run capping, parameter-digest binding through state hashing and transcript absorption, and the argument/opening verifier execute downstream outside this gate model.
[vectors/compressed_lifecycle_gate/gates.json](vectors/compressed_lifecycle_gate/gates.json) pins 133 envelope-dispatch, profile-gate matrix (including same-block wrong-rank cases isolating rank checks from block-count checks), and statement-gate cases, checked independently by [vectors/compressed_lifecycle_gate_check.py](vectors/compressed_lifecycle_gate_check.py) and replayed against production Rust `protogalattice::verify_lane_ivc_compressed` and `protogalattice::verify_lane_ivc_compressed_key28` in [crates/protogalattice/src/tests/compressed_lifecycle_gate_vectors.rs](crates/protogalattice/src/tests/compressed_lifecycle_gate_vectors.rs) (showing full end-to-end acceptance on the committed kind-15 v1 and key28 proofs, and synthetic kind-17 admission followed by downstream zero-body verifier refusal; real kind-17 v1 acceptance is checked separately in `vectors/starstream/create.bin`).

### One-slot lane IVC lifecycle boundaries

[`LaneIvcLifecycleBoundary`](formal/tests/Exec/ExecLaneIvcLifecycle.lean) proves zero-step acceptance and rejection rules (`n = 0` accepts iff proof is absent and `z0 = zn`), unconditional step-cap rejection past `L = 64` folds, and equivalence between `LaneIVC.stateHashOfDigest` and `LaneIVC.stateHash` at both v1 and key28 in Lean.
Because the deployed key28 verifier is nonce-aware, the step-cap proof targets v1; key28 coverage is limited to state-hash parity and `L = 64`.
[vectors/lane_ivc_lifecycle/lifecycle.json](vectors/lane_ivc_lifecycle/lifecycle.json) pins state-hash cases across `n ∈ {0, 1, 2, 63, 64, 65}` (including single-input sensitivity and cross-check against `vectors/ivc/ivc_v1.json`'s 64-step chain and `n = 65` `more_steps_rehashed` fallback when `final_v1.bin` is absent), plus boundary accept/reject cases at `n ∈ {0, 1, 64, 65}`, checked independently by [vectors/lane_ivc_lifecycle_check.py](vectors/lane_ivc_lifecycle_check.py) and replayed against Rust's `lifecycle` verifier (using a small `κ = 2` counter circuit for the live boundary runs and v1/key28 profiles for state hashes) in [crates/protogalattice/src/tests/lane_ivc_lifecycle_vectors.rs](crates/protogalattice/src/tests/lane_ivc_lifecycle_vectors.rs).

### General IVC compiler and circuit-encoding compatibility

[`CompilerCompatibilityBridge`](formal/tests/Exec/ExecCompiler.lean) connects canonical straight-line source decoding (`Program.readSource`), lane-block compilation, compiled CCS satisfaction (`satC_compile_iff`), left-inverse CCS word readback (`decodeCCS_ccsWords`, where `decodeCCS` discards the first three header words whereas Rust `Ccs::from_bytes` validates them), `CellBlock.WellFormed`, and `v1_laneAssembleCells` in Lean.
Rust has no straight-line source-program compiler; [crates/protogalattice/src/tests/ivc_compiler_vectors.rs](crates/protogalattice/src/tests/ivc_compiler_vectors.rs) injects Lean's compiled cells via the `#[cfg(test)]` hook `StepCircuit::with_matrices` to check parity of `Ccs::unpadded`, `Ccs::words`, `Ccs::from_bytes`, row evaluation, and `LaneAssembly::new` placement at a small 8192×128 lane cube (fixed offsets `4, 26, 1, 41`, exercising generic `assembleCells` rather than noncomputable `v1LaneAlone`).
In [vectors/ivc_compiler/compiler.json](vectors/ivc_compiler/compiler.json), the six malformed source-word cases are checked by Lean and [vectors/ivc_compiler_check.py](vectors/ivc_compiler_check.py) only, the five malformed CCS encodings are also checked in Rust via `Ccs::from_bytes`, and the assembly cell-rule/span/width rejections are Rust-side checks without Lean-emitted negative verdicts.

### Built-in reference applications

[`BlockCCS`](formal/tests/Exec/ExecReferenceApps.lean) and [`ReferenceAppsTransition`](formal/tests/Exec/ExecReferenceApps.lean) prove exact transition soundness and completeness for `counterBlock`, `inverseBlock`, and `chainApp` in Lean (`counterApp_holds_iff`, `inverseApp_holds_iff`, `inverseApp_transition`) and tie block row satisfaction directly to compiled CCS satisfaction (`Block.satC_compileCells_iff`).
For `chainApp`, the emitter computes witness columns via unproved `fillArr` glue and then checks each resulting assignment against the proved CCS and transition function.
[vectors/reference_apps/apps.json](vectors/reference_apps/apps.json) pins CCS setup words, three chained steps, column rejections for all three applications, and private-input rejections for `inverse`, checked independently by [vectors/reference_apps_check.py](vectors/reference_apps_check.py) and replayed against Rust's shipped circuits in [crates/protogalattice/src/tests/reference_apps_vectors.rs](crates/protogalattice/src/tests/reference_apps_vectors.rs).

### Process-boundary wire envelope framing

[`WireEnvelopeCanonical`](formal/tests/Exec/ExecWireEnvelope.lean) proves canonical `PGL || kind || version || body` envelope framing, cross-kind disjointness across all active kinds (3, 11–15, 17), rejection of retired kinds (1, 2, 4–10, 16), and exact canonical round-trip and rejection (`Option`-based) for commitment (kind 3) and lane-bundle (kind 13) bodies in Lean.
Kind-11 header alignment with the lane-key codec (`laneKey_header`) and field-level error classification (`readCanonical_eq_error_iff`) are proved separately in `WireEnvelope.lean`, while end-to-end `FormatError` variant parity rests on finite differential evidence rather than a universal Lean error-classification theorem.
Body codecs for kinds 12, 14, 15, and 17, Rust `usize` overflow checks, and `FormatError::Invalid` remain outside this module.
[vectors/wire_envelope/envelopes.json](vectors/wire_envelope/envelopes.json) exercises four commitments, two bundles, and 40 negative cases, replayed independently by [vectors/wire_envelope_check.py](vectors/wire_envelope_check.py) and against Rust `Commitment::from_bytes` and `LaneBundle::from_bytes` in [crates/protogalattice/src/tests/wire_envelope_vectors.rs](crates/protogalattice/src/tests/wire_envelope_vectors.rs).

### SHAKE128 and SHAKE256 sponge

[`ShakeXofLengthAndPrefix`](formal/tests/Exec/ExecHash.lean) proves output length and prefix consistency for `shake128` and `shake256` from the general sponge lemmas `Keccak.length_shake` and `Keccak.take_shake`.
No Lean theorem relates `keccakF` to FIPS 202 or to RustCrypto's Keccak-f[1600] permutation; that link rests on the 112 Lean-emitted cases in [vectors/shake/shake.json](vectors/shake/shake.json), replayed independently against Python `hashlib` by [vectors/shake_check.py](vectors/shake_check.py) and against 1-, 2-, and 8-way Rust batches by [crates/pgl-hash/tests/shake.rs](crates/pgl-hash/tests/shake.rs).

### LogUp lookup codes and batched table inverses

[`LogUpBatchInverses`](formal/tests/Exec/ExecLogUpLookup.lean) proves lookup code round-tripping, Montgomery batch inversion over `Base` (backed by the generic `batchInverse_eq`), four-copy table inversion, linear combination, and lookup-tail evaluation equivalence in Lean for bounds satisfying `2 * bound < q`.
Lean's `lookupCode` uses natural numbers and `Option`, matching Rust's `u16` sentinel representation only when `2 * bound < 65535`.
[vectors/logup_lookup/lookup.json](vectors/logup_lookup/lookup.json) pins 40 code mappings, three multi-copy tables, and 36 singular-challenge refusals, checked independently by [vectors/logup_lookup_check.py](vectors/logup_lookup_check.py) and replayed against Rust in [crates/protogalattice/src/tests/compress_argument/lookup_vectors.rs](crates/protogalattice/src/tests/compress_argument/lookup_vectors.rs).

### Application CCS and step shape

[The CCS tests](crates/protogalattice/src/tests/ccs_vectors.rs) compare four Lean applications with Rust, including every single-column increment, public evaluations, private cells, reference digits and setup words.
The independent [Python checker](vectors/ccs_check.py) recomputes the results and checks the manifest pin.
These cases test row satisfaction only at the supplied assignments. They give no proof of Rust equivalence or general correctness of application lowering by `StepBuilder`.
The shape tests compare the twelve parameter words at v1 and key28 and exercise individual field limits.
Raw shape validation also accepts combinations outside the profile registry. It provides no security guarantee for those combinations.

### Compression claims and weights

[`CompressionNamedChecks`](formal/tests/Exec/ExecV2Key28Checks.lean) relates the two executable Lean checks to their predicates given matching commitment, point and named lanes for four matrices and 64 lanes.
[The vectors](vectors/compress_claims/claims.json) give finite differential evidence for Rust on synthetic keys, fixed challenges, and a 256-row shared circuit.
The emitter embeds base words with zero imaginary part, caches each matrix form at its claim point, and builds script-local batch relation/parameter glue rather than calling the unit-width base relation from `Compress.lean`; runtime weight-table equality checks replace formal `WellFormed`/`Shaped` proofs on the batch fixture.
The Rust test uses a seeded setup to construct the runs, calls `cfg(test)` wrappers (`weights::table`, `weights::key_part`, `claim::claims`) driving `prepare` and `assemble` with empty fresh caches and no live tails, and computes commitments and folded rows separately from the explicit four-block key in the fixture.
[The Python checker](vectors/compress_claims_check.py) independently reconstructs the inputs, decisions and every weight from the circuit.
These cases leave transcript binding, key registration and opening verification to separate checks.

### Compression sum-check provers

[The registered substitutions](formal/tests/Exec/ExecSumcheckRefinement.lean) establish per-round agreement and file equality within Lean.
On honest, regular kind-15 inputs, `SeparableKeyProductRefinement` covers the lane-first key product, `StructuredTrackerRefinement` covers the non-deferred structured main prover, and `StructuredDeferredRefinement` covers the deferred zero-chunk structured main prover (`ScaledTracker.deferred_chunks` with runtime `dictLen ≤ 2048 ∧ 64 ≤ 2 ^ split` histogram-binned dispatch, zero-extended out-of-range codes, zero-masked local deferred weights, deferred per-block skipping, and join-round restoration via a callback satisfying the folded-weight contract `restore_eq`).
The registered deferred instantiation wires `LookupTail.Window.select` and `MainLane.codes` and instantiates the restoration callback with the mathematical folded weights `fold p (T 1)`; Lean does not model Rust’s key/equality tail-weight reconstruction routine (`weights::restore_tails` in `crates/protogalattice/src/compress/weights.rs`) or Rust’s rayon parallel reduction.
The key prover requires a true initial sum and invertible 2.
For lookup challenges outside the tables, `honest_sum` identifies the structured prover’s initial claim with its table sum.
The replacement uses the original main prover for other challenges, which `Regular.lookup` excludes on the registered transcript.
`MultiSliceMainSubstitution` is a Lean-side theorem about the contributions of disjoint lookup and fresh zero-tail windows.
For kind 17, `DirectFreshPhaseRefinement` assumes the packed witness dimension fits the field and the supplied base tables embed to the registered columns on each group’s Boolean cube.
`DirectBatch.columns` adds known terms and weighted sums over the extension field, so embedding W alone does not establish this equality.
The Lean DirectFresh model omits Rust’s `seventh_endpoint_samples(moments)` kernel, the range3 and range4 calls to `extend`, and the `ProveError::RoundSum` abort.

The [Lean emitter](formal/scripts/sumcheck_refinement_vectors.lean) compares executable provers with reference rounds on fixed challenges.
[Python](vectors/sumcheck_refinement_check.py) independently reconstructs every round and terminal evaluation in [vectors.json](vectors/sumcheck_refinement/vectors.json).
[The Rust replay](crates/protogalattice/src/tests/sumcheck_refinement_vectors.rs) checks non-deferred structured dispatch, replays Lean’s `structured_deferred` fixture through fallback, compares Rust’s production 65,536-cell (`block_vars = 16`) deferred fast path against independent generic `prove` across `dict_len ∈ {7, 2048, 2049}`, exact-zero deferred constant, an all-deferred slice, and zero remaining joined rounds, and rejects an altered direct-fresh assignment with `ProveError::RoundSum`.
The comparisons with larger Rust runs use generic dense rounds as a common reference.

* `structured_main` spans two 512-cell blocks in the first lookup slice. Round zero has eight local pair bits. `structured_tiles` uses 1,024-cell blocks to exercise the two-level tile with 256 low and two high weights.
* `structured_deferred` exercises `deferredMainRefinement` at `block_vars = 7` (`n = 13`) across binned (`split = 6 = block_vars - 1`), direct (`split = 5`), all-deferred, and outside deferred chunks; because Rust’s deferred fast path requires `block_vars = 16`, Rust replays `structured_deferred` through fallback and checks the `block_vars = 16` deferred fast path and production `weights::restore_tails` against independent generic `prove` in [sumcheck_refinement_vectors.rs](crates/protogalattice/src/tests/sumcheck_refinement_vectors.rs), [structured.rs](crates/protogalattice/src/compress/sumcheck/structured.rs), and [weights.rs](crates/protogalattice/src/tests/compress_argument/weights.rs).
* `multi_slice_deferred` compares Lean’s `MainRounds.onlineAll` on 16-cell windows with dense Rust rounds.

The emitter supplies test inputs and serializes results outside the proofs.
The fixed challenges leave transcript generation and memory layout outside these comparisons.

## 7. Adapted code

Lean code adapted from SuperNeo, ironwood-formal-verification, CompPoly and Plonky3 is rebuilt
and kernel-checked like any other Lean code in this project, so it adds no trust, only attribution.
Adapted Rust, Python and shell code, from SuperNeo, Plonky3 and Plonky3-lean, is tested like this
project's own: by the vectors, the Poseidon2 known-answer vectors and CI. Nothing proves it. `NOTICE`
lists each adapted file with its source and that source's license.

## Not trusted

- The theorems: the kernel checks them.
- The test vectors relative to Lean: Lean emits them, and Python and Rust re-derive them.
- `formal/.lake/`: build output.

## Compact lane binding

Compact v2 authenticates the running equation through c₀ as defined in DR-035. The caller selects the trusted protocol, circuit package and public parameters. A decoded proof provides none of that authority. The verifier reconstructs the compact digest and public state hash under the selected domains. Under the field and non-square hypotheses, `CompactLane.decide_lift_project` preserves the decider on the canonical lift for each witness and bound. The compressed-history result `CompactLane.Compression.knowledgeSound_real` assumes the compact folding scheme's Assumption 1, admissibility and closure, the instantiation's circuit and norm hypotheses, the compression premises and the Akita history bound. Its conclusion accounts for collisions and broken extractions. The shared application registration carries both its v1 fit witness and the compact fit check. For DR-037's six registered compact lanes, `CompactLane.Direct.registered_checkpoint_bound` assumes the stated compact circuit fit, row support, packing and arity conditions, batches of at most 32 draws, and the checkpoint coupling with its miss and collision bounds. `CompactLane.Direct.smallCreate_checkpoint_bound` fixes the batches and packing to Rust's layout of the Small create, which Lean checks.

## Joint application and memory steps (DR-038)

The caller fixes the program, key and memory geometry. Register the full padded
ROM from an authenticated source. Derive the circuit constants and their digest
from those same words. Rebuild the circuit keys if any word changes. Authenticate
the initial RAM and application state and check the claimed count and terminal state.
The application must constrain every computation rule and every active port.
A valid execution is relative to those constraints.

For the Lean compiler, `v1JointBlockRefines` uses bounded geometry and
`v1JointBlockRealizes` requires injective packing and a step whose initial
memory matches the registered ROM. For bounded geometry and injective packing,
`v1JointBlockSound` turns a valid witness run from the trusted opening into a
sequential execution or a joint digest collision at a boundary.
`Unified.RefinesStep` now requires `Unified.Covered`. In addition to local step
constraints, this requires unchanged ROM values and exact multiset inclusion of
consumed records and final RAM versions in the initial and produced records.
`Unified.covered_step_sound` uses packing that fits the field and a matching
initial image. It makes no claim about terminal ROM stamps. Routing uses no
random memory challenge. With fitting spans and layout,
`v1JointBlockComplete` constructs an accepted IVC proof for a sequential trace of
up to 64 steps from 32-bit memory matching the registered ROM. This completeness
claim concerns the IVC. For a registered batch, `Batch.project_rom` identifies
each decoded input ROM word with the corresponding initial word for any witness.

`v1JointMemoryDeterministic` fixes the initial machine and the ordered active
requests at each step of two sequential runs. This fixes every read and the
final machine. Equality of digests alone does not supply these hypotheses.

For a folded file, `v1JointRegistration` requires the geometry, packing,
span, lane and compression bounds in `Batch.Fits`. The registered statement
binds both openings and the count. `v1JointFileSteps` enforces 1 to 64 steps.
For a fixed fitting batch, `v1JointCompiledSound` bounds the chance that Lean's
kind-15 v1 verifier accepts bytes for which any lane lacks a sequential execution.
The bound adds the following terms.

- Once per file, the chance that the supplied tables disagree with the verified
  openings and the chance of bad replay draws on accepted submissions.
- For each lane of n steps, (n − 1) times its Assumption 1 loss plus the chance
  that its extractor produces evidence of a joint digest collision, an in-range
  IVC hash collision or a Module-SIS solution.

`v1JointPrefixBinding` compares two accepted kind-15 files for one registered
frame. Fix the lane's running instance, fresh commitment and input. Allow the
files, tables and extractor responses to differ. Given matching openings, good
replay draws and a certified replay for each file, the split pair, all reverse
responses and the terminal result agree or `firstDifference` supplies a
Module-SIS solution for the registered key. It returns an extractor's reported
break or subtracts the first differing pair of bounded openings. Separately,
`AdaptiveFoldGame.folded_binding` fixes the full fold statement and messages
absorbed before the final challenge. Distinct accepted folded witnesses then
give a Module-SIS solution by subtraction.

These comparisons require valid paths. They do not construct the extractor,
bound its failure probability or cover attempts with different commitments.
`v1JointFileKnowledge` needs folding Assumption 1, closure and admission at the
submitted split. Recovery uses matching openings, good replay draws and successful
reverse extraction. Instantiating the bound requires justifying the opening
tables, transcript model, hash binding and Module-SIS hardness. For proof-selected
statements, `v1JointSelectedSound` sums over a finite family and requires the
hypotheses for each restricted submission. This sum can be vacuous. These
theorems give no numerical security level for the deployed adapter.

When all registered counts are one, `v1JointDirectExecution` recovers the
one-step execution or explicit collision evidence under the layout, support,
packing and header conditions of the registered direct assignment.
`v1JointDirectFile` checks canonical framing at the automatic W22 profile and
replays the transcript given a terminal checker. The combined model checks the
input words against the registered headers, each fresh terminal equation and the
aggregate matrix evaluation. It delegates the Akita opening with the replayed
session, commitment, evaluation point, value and opening bytes.

`v1JointDirectCheckpoint` assumes a coupling between actual submissions and the
ideal opening game. Its bound adds the number of queries times the draw bound
divided by the extension field size, the checkpoint miss and break probabilities,
and the extracted hash collision probability. `v1JointLiveSound` adds that
bound to the folded bounds above. It requires the coupling to cover the exact
accepted direct registration. A one-step transaction requires kind 17. Any
longer lane requires kind 15. Rejection ends verification in either case.

The live verifier rebuilds the WASM images and entry states from the ledger.
The ledger must choose one schedule per transaction independently of the
proof. This includes every interleaving method, even internal calls or effects
absent from public outputs. The verifier compares the complete submitted table
to the registration before program or key setup and builds interleaving ROM
from the registered table. The create fixture derives this table from its
trusted contract and ABI. Other programs need their own trusted registration.
The adapter discloses final RAM and uses data-dependent access and routing.
Use only public traces and images. The counter fixture checks Rust witnesses
against Lean rows. Equivalence of the Rust compiler, Starstream templates and
ledger verifier to the Lean definitions remains unproved.

`CreateVerifier::verify_executions` takes the starts and step counts from its caller and
registers no schedule. The caller must authenticate every start. If the caller reads the
method dictionary or the step counts from the proof, only the bound for proof-selected
statements above applies. Starstream's joint and independent verifiers do this. They require
a strictly increasing dictionary, and Starstream's circuit rejects a lookup past its end.

## Independent Starstream runs (DR-040)

The verifier chooses the circuit and initial image. It reconstructs the
terminal boundary from the final application state and RAM commitment,
then checks that boundary against the compressed proof. Binding relies on
collision resistance of both hashes. The commitment permits offline
guesses. The proof omits the raw final RAM image but provides no
zero-knowledge guarantee. The joint block theorems above do not cover
this boundary encoding.

## Starstream change (DR-039)

The [three-spend fixture](paper/decisions/DR-039-starstream-change.md)
starts from a trusted unspent output. The ledger must authenticate that
output, prevent competing spends, check authorization and enforce its
asset rules. The example Coin models a balance. It has no owner signature.

The ledger fixture pins the issuance digest, checks each canonical CBOR
transaction and resolves its input by digest and index. It checks the Coin
storage against the globals and memory segments of the module snapshot,
including the final outputs. It hashes the supplied program and checks the
contract ID against the trusted issuance. Starstream statically instruments
the program and the three input images to derive the registered entry states
and initial RAM. These steps require no WASM execution or execution traces.

The [Rust verifier](crates/pgl-starstream/src/live/change.rs) accepts
untrusted terminal RAM and application states as public openings. It checks
the terminal conditions and transaction commitment and hashes both boundaries
into each lane history before verifying the joint proof. The lower-level API
requires independently authenticated lane templates, starts and transaction
statements. Do not let the prover choose them. The openings disclose all
terminal RAM, including unchanged cells.

The [Lean results](formal/tests/Exec/ExecChange.lean) start after decoding
and resolving outpoints. The public soundness theorem assumes extraction
of executions for accepted histories and treats static initialization and
public statement checks as parameters. It transfers those checks to the
recovered executions unless the compared histories or endpoints collide.
Public completeness assumes successful statement checks and a proof accepted
for the honest lane ends. The results leave the Starstream compiler, CBOR,
SHA-256, snapshot mapping and Rust circuit correspondence in the trusted
base. The v1 folding, compression and Akita assumptions still apply.

## Key28 balanced radix-7 profile, bounded-nonce sampling, and VK2 binding (DR-047, DR-048)

The v1 profile, its frozen comparator statements, and its committed vectors stay unchanged.
The `key28` balanced radix-7 profile (`Params.v2Key28`) adds a partial, conditional chain of evidence — leaving open the four registered propositions in `Claims/Security/Open/V2Key28.lean`, the fold/simulator hypotheses (`Assumption1`, `Closed`, stage admission, `AdmittedOpeningKnowledge`, and unbounded collision/broken-extraction terms) assumed by `v2Key28Lane_knowledgeSound_compressed`, a Fiat–Shamir security row, and concrete Akita `key28` opening verification — with the following trust boundaries:

- **Proved in Lean (standard axioms only: `propext`, `Classical.choice`, `Quot.sound`):**
  - 2D Toom-8 × Toom-4 word preparation and CRT dot-product recovery for `n ≤ toom8MaxProducts` under both `PreparedSchedule` hypotheses (`Toom8x4CrtDot`).
  - Odd balanced span layouts and the exact 23-digit base-7 width for `F_q` (`RadixSpanLayout`), whole-witness `L_2` LogUp and tree-extraction norm bounds (`WholeL2LogUpExtraction`), and the `F'` sampler interface (`FPrimeSamplerContractV1`).
  - `PGL-COMPRESS-VK2` round-trip, injectivity, disjointness from `VK1` (for fitting `u64` counts), fresh-only duplex state separation when `κ` or setup mode differs on equal commitment and setup-prefix payloads, per-run rank equality checking, and Lean-only fresh-only `compress/wire_kind` state separation between kinds 16 and 17 (`CompressionKeyV2Binding`, `CompressionKappaCheck`, `FreshOnlyWireKindSeparation`; Rust retired kind 16 in production and rejects it at every decoder).
  - `Key28PinnedMultiRunFileAcceptance` characterizes acceptance by `Key28File.verifyStockRegisteredBits` for the registered key and seed, including row selection, transcript replay, argument checks, the opening callback and the returned runs.
    `V2Key28PassingExec` proves that `Key28Checks.passingExec` agrees with `Key28File.Passing` for one two-step `chainApp` run on stock row `(26, 27)`.
    For a 471-byte commitment, `Key28File.checked` returns a file exactly when `Key28File.replayRead` returns it and both `passingExec` and the external `VerifyOpening` callback succeed.
    Successful `passingExec` with correct opened values and `Outside` implies `Clear`.
    Executable replay remains open for general multi-run files and for rows `(27, 28)` and `(28, 28)`.
    In CI, `pgl-kind15-key28-vector` replays `vectors/compression_v2_binding/kind15_key28_real.bin` and checks the fixture’s `pp` against the value at `$.golden.pp` in `vectors/lane_package_key28/fprime_key28.json`.
    No kernel-level lemma ties that JSON field to `v2Key28LaneIVC.ppElems` or proves that the fixture passes.
    `V2Key28BoundedNonceSearch` characterizes deterministic finite nonce search (`nonce_found_iff`, `nonce_minimal`, `nonce_eq_zero_of_not_found`) and proves the union-bound failure rate for valid runs of at most 64 steps given per-search uniform-deviation losses.
    `Key28File.read_gate` checks the VK2 record, per-run rank, kind and both commitment lengths.
    `Key28.Gate` compares the digest with the circuit's parameter digest and matches each decoded part and statement to the game run. `RunProof.Pre` checks its state hash.
    `V2Key28MultiRunLayout` supplies the binary-index layout at `b = 4` for batches satisfying both capacities in `Key28.StockFits`.
  - `LaneKeyWireCodec` proves canonical kind-11 decoding and protocol separation, with round-trip and injectivity for keys satisfying `LaneKey.Key.Valid`.
    The four digest words are serialized data. Callers must authenticate them against the registered package.
  - Q15 spectral table accuracy and soundness/completeness of the 864-row CCS gadget (`SpectralQ15GadgetSoundness`), and `F'` challenge-binding transitions for `v2SamplerT27B8` (`FPrimeBoundedNonceContract`).
  - `Params.v2Key28` parameter words, sizes, `L_2` extraction ceiling (`19,747,307,520 < 83,800,000,000`), per-query compression error `≤ 2^−120` under its explicit size antecedents (2 column variables, at most 24 witness variables per claim, lookup bounds at most 24,576, at most 128 claims, and at most 31 span variables), concrete `key28` `F'` soundness/encoding connected to `v2Key28FsVerify`, and acceptance of valid runs of up to 64 folds with step-dependent bound `384 · n` under `V2Key28LaneFits`, `Block.FitsSpans`, and `Key28.NoncesFound` for the base and each fold of that run (`V2Key28ParamsAndAdps16Gate`, `V2Key28CompressError`, `V2Key28LaneFPrime`, `V2Key28StepReplay`, `V2Key28LaneComplete`).
- **Named hypotheses in Lean:**
  - `V2Key28TreeExtraction` gives whole-witness extraction for valid strategies on accepted degree-seven trees, with `AllZero` for fresh trees.
  - `V2Key28LaneBindKnowledge` proves the binding-route step extractor at `b = 4` (radix 7) and specializes it to `boxQ15ChallengeSet 27` (`#Ch.C ≥ 0.35 · 5^64`) using the coarse `L_∞` operator bound `T = 128` (coefficient `L_∞` bound `18,874,368`, corresponding coarse whole-witness `L_2` bound `77,309,411,328 < 83,800,000,000`, pinned at 129.32 bits ADPS16 quantum in `paper/checks/v2_security.py`, distinct from the 151.31-bit chain bound), with cap `3 · 2^120 + 1` and threshold `< 2^−120` (`V2Key28LaneBindNonVacuous` gives an honest degree-seven witness with acceptance one).
  - `V2Key28LaneKnowledgeSound` proves reverse extraction for a fitting circuit under `Assumption1`, closure, initial-stage admission and an adversary step bound.
  - `V2Key28LaneCompressedKnowledgeSound` bounds false histories for a selected run of a shared circuit in a batch of 1–64 runs.
    `Key28Transfer` assumes `ReadyLayout`, `Assumption1`, closure and a simulator per real strategy satisfying both the opening probability bound and stage admission.
    The public claim also requires `V2Key28LaneFits`.
    The probability bound retains collision and broken-extraction terms.
    Applying it to the event that any run fails requires separate probability accounting.
    The caller supplies the trusted circuit and statements. The verifier selects the first fitting row and fixes the commitment length at 471 bytes.
    `Key28File.verifyStockRegisteredBits_witnesses` derives `Clear` from acceptance, sound openings and `Key28File.Outside`.
    The joint opening check against the actual commitments remains external.
    Stock Akita rows have at most 28 witness variables. Larger logical layouts require a matching setup.
- **Random-oracle and uniform-draw assumptions:**
  - `BoundedNonceQ15Completeness` (`uniform_t27_nonce8_honest_failure_lt`, `uniform_t26_nonce11_honest_failure_lt`) assumes uniform independent five-word draws. The failure-rate bound for the deterministic Poseidon2 permutation remains open. When all `2^b` candidates fail Q15, Lean's `IVC.Key28.nonce` returns `0` (`nonce_eq_zero_of_not_found`, failing `Circuit.Key28.pass`), whereas Rust's `bounded_nonce::search` returns empty and the lane prover aborts with `ProveError::NonceSearch`.
  - `BoundedNonceGrindingBound` (`bounded_nonce_grinding_adaptive_le`) and the swap-probability clause of `FreshOnlyWireKindSeparation` hold in the random-oracle model.
- **Open Key28 obligations** ([Lean statements](formal/ProtogaLattice/Claims/Security/Open/V2Key28.lean))
  - `OpenSecurity.bounded_nonce_poseidon2_completeness` and `OpenSecurity.bounded_nonce_poseidon2_grinding` retain explicit losses for the concrete sampler.
  - `OpenSecurity.key28_compressed_opening_transfer` requires admitted simulation for the submitted bytes. `OpenSecurity.key28_history_recovery` requires a budgeted extractor returning the selected run’s witnesses.
    Both use the stock verifier. Recovery uses one extractor per attacker across the statement batches and proof bits in its canonically encoded submissions.
- **Estimated outside Lean:**
  - `paper/checks/v2_security.py` checks the externally derived 128-bit ADPS16 quantum `L_2` threshold (`83,800,000,000`: `beta_bkz = 484` / 128.26 bits at `83.8e9` vs `beta_bkz = 483` / 127.995 bits at `83.9e9`) and translates the Lean-proved `L_2` extraction norms into regression-pinned lattice-attack bit estimates via `paper/checks/msis_cost.py` (`sis_l2`, calibrated against `paper/checks/msis_estimates.json` for v1/SuperNeo/Table 5; `key28` itself has not yet been run in Sage's `msis_estimates.json`): 151.31 bits ADPS16 quantum / 166.73 classical / 192.15 MATZOV for `Params.v2Key28`, 172.25 / 189.80 / 214.24 bits for `Params.v2Key28Ternary`. These figures price the extracted Module-SIS lattice problem only; because key28's reverse tree extractor has size `2^37 · 3 · 9^24 ≈ 2^114.7` leaves, the formal reductions establish no concrete end-to-end knowledge-soundness bit level. While `V2Key28LaneBindKnowledge` provides the interactive binding-route step bound under Module-SIS alone at `T = 128` (129.32 bits ADPS16 quantum / 142.50 classical / 168.97 MATZOV, pinned in `paper/checks/v2_security.py`, analogous to v1's `V1LaneBindKnowledge`), key28 currently has no Fiat–Shamir security row.
  - `paper/checks/akita_msis.py --proto-v2` checks the six stock unpatched `LayerZero-Labs/akita@d50f700` `key28` and `key19` schedules against the pinned snapshot `paper/checks/akita_msis_v2_estimates.json` and per-family regression floors using the `L_∞`-native SIS estimator documented in `paper/decisions/DR-049-linf-sis-estimator.md` (`paper/checks/msis_cost.py`, asserted gating floors `L2 q ≥ 173.0` and `Linf β_bkz ≥ 639`; measured minima `L2 q = 173.57` across all six schedules and `Linf β_bkz = 647` on `key28` recursive). Note that the `L_∞` estimator in `paper/checks/msis_cost.py` has not yet been cross-checked against `malb/lattice-estimator` (`norm=oo`) in Sage (see `DR-049`). As on v1's direct-fresh schedules (106.27 / 142.81), the looser full-width `L_2` lower bound on `key28` reads 106.00–106.27 ADPS16 quantum and 142.53–142.81 MATZOV (pinned at per-family diagnostic floors `≥ 106.0 / ≥ 142.5`) and is not used as the `--proto-v2` gate (while v1's `key30` snapshot retains all four original regression floors). Default production `compress::verify` / `verify_lane_ivc_compressed` remains v1-only and refuses `key28`; callers that explicitly opt into compressed `key28` must use `compress::verify_key28` / `protogalattice::verify_lane_ivc_compressed_key28` (admitting only the recursive `key28` profile matching Lean's pinned `crates/protogalattice/artifacts/key28.vk`, while direct mode and test-sized keys are refused; uncompressed `verify_lane_ivc` needs no opt-in). Raw `StepShape::new` and `LaneKey::from_bytes` accept generic/test hybrid parameter combinations (`κ ∈ 1..=17`, `b ∈ {1, 2, 4}`, `op_bound ∈ {27, 128}`) that have no IVC or compression security theorem; production gates (`Package::from_bytes_with_profile`, `compress::verify`, `compress::verify_key28`) restrict to the registered profiles. Akita's `key28` schedules are estimated numerically and not formally proved in Lean, and end-to-end `key28` compressed security remains open across the four propositions in `Claims/Security/Open/V2Key28.lean`, the hypotheses assumed by `v2Key28Lane_knowledgeSound_compressed` (`Assumption1`, `Closed`, `AdmittedOpeningKnowledge`, and residual collision/broken-extraction terms), the Fiat–Shamir step, and concrete Akita opening verification.
- **Rust differential conformance and comparator scope:**
  - The key28 comparator (`formal/comparator/comparator_v2key28.json`) checks three statements with nanoda and Lean's default kernel.
    `FrozenV2Key28.PinnedStepAcceptance` specifies step verification and `FrozenV2Key28.SeededWitnessAgreement` specifies the seeded whole-witness predicate.
    `FrozenV2Key28.PinnedMultiRunFileAcceptance` pins the kind-15 verifier through the call to `Key28File.VerifyOpening`. The callback's implementation and history recovery remain outside this comparison.
  - Lean checks that the VK2 record encodes the pinned literal `Key28Transcript.key28Bytes` (whose byte equality with `crates/protogalattice/artifacts/key28.vk` is checked by `formal/scripts/key28_bytes.py --check`) and computes the parameter digest from the circuit. If an unsound `verifyOpening` callback is supplied, an accepted file implies nothing about history.
    Lean checks commitment lengths. Rust also parses Akita commitments.
    `Key28.registeredLayout` uses `Key28Schedule.histogramSlice` for each running claim. Agreement with Rust's offsets remains outside the Lean proof.
    The kind-11 codec follows Rust's field order and validation rules. The Lean proofs cover the Lean implementation.
  - Rust remains outside the Lean proofs. The Python checkers independently replay the causal nonce transcript, step tags, both prover folds and all 16 rounds, 31 `encodeLaneCBase` edge cases, 4×210 `preparePieces` words, kind-11 lane-key v1–v4 decode/round-trip and 12 rejected keys (`LaneKeyWireCodec`), the `[1, 2]`-step kind-15 file decode and 5 rejected mutations, and the full-size `key28` `F'` package and golden base assignment in `vectors/lane_fs_key28/`, `vectors/lane_package_key28/`, `vectors/compression_v2_binding/`, and `vectors/rq/toom8x4.json`. For the real 116,532-byte 2-step Rust `key28` kind-15 proof (`vectors/compression_v2_binding/kind15_key28_real.bin` + `.json`), `vectors/compression_v2_binding_check.py` checks schema, SHA-256 hashes, `key28.vk` header, syntactic kind-15 framing, commitment lengths, round counts, opening point lengths, and parity between `Key28Schedule.registeredRows` and the committed `crates/protogalattice/artifacts/key28_v27.aks` / `crates/protogalattice/artifacts/key28_v28.aks` rows; Lean's `pgl-kind15-key28-vector` replays the proof through pinned `key28.vk`, `chainF`, canonical decode/re-encode, full Poseidon2 `Key28File.replayRead`, `sessionBytes`, all 24+26+24 sum-check rounds, `ClaimCheck` (U_2), `FreshCheck` (u_2), `claimedSum`, `rowScale`, `key_weight`, `closed_part`, recomputed `matrix_part` over the assembled key28 `F'` + `chainApp` rows, both terminal equalities using 100% Lean-recomputed values, all three opening requests, and 11 isolated rejections (the Akita opening proof remains verified by Rust, and `Key28File.verifyStockRegisteredBits` itself remains noncomputable in Lean). The Rust tests in `crates/protogalattice/src/tests/key28_vectors.rs`, `crates/protogalattice/src/tests/compress_argument/binding_vectors.rs`, and `crates/pgl-arith/tests/rq_vectors.rs` verify those same suites byte-for-byte, including two-fold prover byte-parity on 1 and 3 threads, 9-point round-0 polynomial recovery, kind-14 `verify_lane_ivc` on `key28`, default `verify_lane_ivc_compressed` refusal of `key28`, opt-in `protogalattice::verify_lane_ivc_compressed_key28` acceptance and mutation rejection (including altered public `state_hash` and adaptive recomputed-transcript forgeries hitting `FreshCheck` and `ClaimCheck` with exact reasons) on `kind15_key28_real.bin`.
