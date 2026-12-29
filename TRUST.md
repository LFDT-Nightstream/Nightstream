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
`vectors/ivc/` and `vectors/compressed/` come from Rust (DR-018, Phase 7c; DR-028, unit C8), and
`vectors/poseidon2/v1.json` from `paper/checks/poseidon2_params.py`. Every vector file but
`params/v1.json`, `ivc/ivc_v1.json`, `compressed/compressed_v1.json` and `poseidon2/v1.json` names
the theorems behind it, and `formal/scripts/doc_names.py` checks that they exist. DR-027's unit F4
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
  For the separate kind-16 direct-fresh key30 schedules, widths 26 and 27 give 106.27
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
Lean's executable code check every family, v1's `rq/`, `lane_fs/`, `lane_run/`, `golden/`,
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
for word. Rust checks Lean's 65 committed counter boundaries and four ordered
histories (`vectors/joint_committed.json` and `vectors/joint_ordered.json`).
`vectors/joint_memory_check.py` independently recomputes both. Lean proves, at v1, what Rust's assembler must compute. For every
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
Compression uses the CPU by default. Enabling the `metal` feature on Apple Silicon
assumes a trusted local GPU and driver. Both masked operands and their masks reside
on that device when Metal is active. GPU timings and the Akita
prover's digit-dependent range histograms fall outside the CPU timing checks above.

`.github/workflows/rust.yml` runs the Rust tests, the IVC's tests at v1's `2^19` in release (the
ignored tests that `--lib ivc_ -- --ignored` selects, such as
`tests::lane_ivc::ivc_lane_three_steps_at_v1` and `tests::lane_ivc::ivc_lane_cap_at_v1`), the IVC
vectors' regeneration with `vectors/ivc_check.py`, `vectors/compressed_check.py` on the committed
compressed vectors, strict clippy, the two wasm builds and the minimum Rust version.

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

The [committed memory block](formal/ProtogaLattice/Implementation/Nebula/Circuit/JointCommitted.lean)
checks the incoming and outgoing openings. `Committed.block_sound` requires
bounded geometry. `Committed.block_complete` also requires packing that
fits the field and a step satisfying `Unified.Holds` with the registered ROM.
`Unified.RefinesStep` requires `Unified.Covered`. In addition to local step
constraints, this requires unchanged ROM values and exact multiset inclusion of
consumed records and final RAM versions in the initial and produced records.
`Unified.covered_step_sound` uses packing that fits the field and a matching
initial image. It makes no claim about terminal ROM stamps. Routing uses no
random memory challenge. `Batch.project_rom` identifies every decoded input
ROM word with the corresponding registered word for any ordered witness.

`v1JointMemoryDeterministic` fixes the initial machine and the ordered active
requests at each step of two sequential runs. This fixes every read and the
final machine. Equality of digests alone does not supply these hypotheses.

For a folded file, `v1JointRegistration` requires the geometry, packing,
span, lane and compression bounds in `Batch.Fits`. The registered statement
binds zero, the total step count and the final history. Each
[instance](formal/ProtogaLattice/Proofs/Compression/History/Joint.lean)
supplies the fixed ROM and ordered list of trusted starts, step counts,
terminal states and RAM commitments. Each start must be bounded and
match that ROM. Each count must be in 1 through 64.
`Instance.sound` applies `Ordered.sound` to the actual extracted witnesses
under the geometry and packing bounds. Recovered traces have the claimed
lengths and order. Collision evidence identifies either two distinct link
messages or a committed boundary in the corresponding part of that same run.
`v1JointFileSteps` enforces 1 to 64 steps per lane.
For a fixed fitting batch, `v1JointCompiledSound` bounds the chance that Lean's
kind-15 v1 verifier accepts bytes for which a lane lacks its ordered executions.
The bound adds the following terms.

- Once per file, the chance that the supplied tables disagree with the verified
  openings and the chance of bad replay draws on accepted submissions.
- For each lane of n steps, (n − 1) times its Assumption 1 loss plus the chance
  that its extractor produces evidence of a link or committed boundary collision, an in-range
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
one-step execution or explicit collision evidence from cleared rows under the layout, support,
packing and header conditions of the registered direct assignment.
`v1JointDirectFile` checks canonical framing at the native Small W23 profile and
replays the transcript given a terminal checker. The combined model checks the
input words against the registered headers, each fresh terminal equation and the
aggregate matrix evaluation. The direct reader supplies the replayed session,
commitment, evaluation point, value and opening bytes to the W23 verifier below.

`v1JointDirectCheckpoint` assumes a coupling between actual submissions and the
ideal opening game. Its bound adds the number of queries times the draw bound
divided by the extension field size, the checkpoint miss and break probabilities,
and the extracted hash collision probability. `v1JointLiveSound` adds that
bound to the folded bounds above. It requires the coupling to cover the exact
accepted direct registration. A one-step transaction requires kind 17. Any
longer lane requires kind 15. Rejection ends verification in either case.

[v1LiveRegistration and v1LiveMethodROM](formal/tests/Exec/ExecJointLive.lean)
assume an independently registered set of profiles, counts and method hashes.
They relate equality of these decoded fields to the file prefix and method ROM
words. The Starstream ledger must authenticate any fields it treats as fixed.
See [submitted proofs](#submitted-proofs) for proof-selected statements.

The [local checks](tools/joint/README.md) compare ordered registrations on
the three captured lanes and test translated counter witnesses.

[specialize_eq](formal/scripts/Create/JointTemplate.lean#L99) identifies the
prepared image after ROM substitution with the concrete image for every
layout and ROM of the declared length. In
[JointSlotProof](formal/scripts/Create/JointSlotProof.lean), [rows_iff](formal/scripts/Create/JointSlotProof.lean#L60) relates
the bit and operation rows to `ValidSlot` when the prior form evaluates to the
clock. [honest_assignment](formal/scripts/Create/JointSlotProof.lean#L104) requires bounded geometry, a fitting legal operation,
an admissible stamp and clock, and a disjoint prior. [switch_iff](formal/scripts/Create/JointSlotProof.lean#L13) checks one
routing switch over the v1 field. In
[JointEndpointProof](formal/scripts/Create/JointEndpointProof.lean),
[boundary_rows_iff](formal/scripts/Create/JointEndpointProof.lean#L88)
requires a matching ROM, correctly evaluated inputs, four digest outputs
and the RAM and boundary hash equations.

For any linear form and environment with column zero equal to one,
[appendCells_correct](formal/scripts/Create/JointSparseProof.lean#L14)
proves that coalescing terms and pruning zeros preserves evaluation. The
appended cells have strictly increasing columns and nonzero canonical values.

### What the local Lean verifiers establish

[Lowering.register_iff](formal/scripts/Create/JointOrderedBridge.lean#L181) proves that
after successful registration, for **every** assignment with column zero equal to
one, the sparse equations hold exactly when all gates emitted during construction
hold. The builder records the gates in an erased list. This includes the auxiliary
columns used by the hashes, clock and routing switches.
[Routing.covers](formal/scripts/Create/JointRoutingProof.lean) requires the checked
wire indices, single use of each retained wire, and the per-switch permutations.
It gives multiset inclusion after the final ROM wires are omitted.

[Lowering.register_refines](formal/scripts/Create/JointAssignment.lean#L29)
requires successful ordered registration, [checked routing](formal/scripts/Create/JointNative.lean#L41)
and [Implements](formal/scripts/Create/JointRefinement.lean#L347). The last premise
requires matching state and input widths and a proof that the callback gates
imply the program step. Every satisfying assignment with column zero equal
to one then gives an ordered block witness and an execution with the same
links and ports. [ordered_admits_iff_executes](formal/scripts/Create/JointOrderedSeed.lean#L30)
relates those conclusions in both directions under geometry and field bounds.

#### Constructing physical assignments

[ordered_iff_admits](formal/scripts/Create/JointOrderedEquivalence.lean#L35)
also requires the registered ROM, checked layout and
[CompleteApp](formal/scripts/Create/JointSeed.lean#L162). For each program step
the callback must supply auxiliary values satisfying its assertions and
producing the specified output for every checked encoding of the same input
state and ports. A callback that always rejects would satisfy the one-way
correctness condition vacuously.

The layout checks bound the wires, compare switch inputs and retained
outputs with the Waksman construction, and check auxiliary definitions.
[routable_of_checkTopology](formal/scripts/Create/JointRoutable.lean)
extends the target records to a permutation by filling omitted ROM positions.
[ordered_seed_exists](formal/scripts/Create/JointOrderedSeed.lean#L104) fills
the input columns, including switches, roots and index bits.
[solve_aux_from](formal/scripts/Create/JointSolve.lean#L82) extends those
values in column order. [ordered_bridge](formal/scripts/Create/JointOrderedBridge.lean#L194)
connects the resulting assignment to the sparse equations. The caller
remains responsible for witness encoding and the bit spans.

#### Generated Rust and native registrations

[parse_source](formal/scripts/Create/JointRustSyntax.lean#L484) checks the
full [generated source](crates/protogalattice/src/circuit/memory/joint/generated.rs)
against a restricted grammar.
[ordered_callback_eq](formal/scripts/Create/JointRust.lean#L248) equates the
parsed program with the reference for the same modeled callback, routing
plan and image when the ROM sizes agree. This includes state, input
variables, port fields and builder effects.
[ordered_circuit_eq](formal/scripts/Create/JointRust.lean#L255) specializes
this to assertion rows and affine outputs with the registered output width.
Given successful ordered registration and checked routing,
[generated_ordered](formal/scripts/Create/JointRust.lean#L277) yields
the same matrices, column definitions, input count and spans.
The [ordered equivalence theorem](#ordered-executions-dr-041) states
the additional hypotheses for logical admission.

The source proof uses the UTF-8 import and the handwritten meaning of the
accepted Rust constructs. Applying it to a native run requires an accepted
shape, the same Waksman traversal and liveness flags, and matching field,
builder, digest and callback operations. The adapter supplies the bit spans.
A successful Lean registration alone does not imply that the Rust constructor
accepts the shape or that a public callback can emit those rows. Rust compilation,
external method implementations and the selection and export of the application
template remain trusted.

[Starstream.compiled_iff](formal/scripts/Create/StarstreamSource.lean)
discharges the application hypotheses for a successfully translated R1CS
template. It checks placement of every referenced column and coverage of both
sets of equations. The [two directions](formal/scripts/Create/Starstream.lean)
project and restore private witnesses, including the omitted power intermediates.
Given successful registration, layout and [physical cell checks](formal/scripts/Create/JointCells.lean),
the theorem derives the ROM and relates the generated Rust denotation and
[finite block witnesses](formal/scripts/Create/JointFinite.lean) to the same
execution. The application relation evaluates the original products on the
named state, private and shared port words. The ordered links and decoded ports agree.
WebAssembly instruction semantics and the host ABI remain outside this correspondence.

The [registration check](formal/scripts/joint_registration.lean)
uses [Native.certify_iff](formal/scripts/Create/JointAssignment.lean#L148)
to check routing, decode the native registration and assignment, compare
them with the ordered registration and its execution, and check column
zero and all sparse equations. Given successful certification and
[Implements](formal/scripts/Create/JointRefinement.lean#L347),
[certified_execution](formal/scripts/Create/JointAssignment.lean#L167)
gives an ordered execution for that assignment.

[Starstream.certified_iff](formal/scripts/Create/StarstreamSource.lean)
specializes the correspondence to successful native certification, checked
translation, layout and physical cells. The test exporter and comparison of
the definition and assignment trace are trusted.

For the [pinned Starstream Small create](tools/starstream-bridge/README.md#memory-event-binding),
[bound_of_satisfaction](tools/starstream-bridge/RegisteredBinding.lean) applies
to every satisfying assignment of a successful ordered registration with
checked routing, physical column zero equal to one and a successful static
template check. The check covers the application rows, the endpoint and
port maps and the slot plan. The row indices are untrusted.
[The binding proof](tools/starstream-bridge/Binding.lean) derives slot order,
padding, address ranges and event agreement with the decoded physical accesses.
It requires no assumption that the planner inferred sound activation exclusions.

[exportedCompression](tools/starstream-bridge/Compression.lean) derives all
three width-12 [Poseidon2 event compressions](tools/starstream-bridge/EventCompression.lean)
from satisfaction of the pinned single-step circuit. [Batch.sat](tools/starstream-bridge/Batch.lean)
restores the omitted range checks and supplies those equations for each step.
[createCommitment](tools/starstream-bridge/Commitment.lean) proves that
Starstream’s transaction fold with that compression gives the captured digest
for the pinned statement and roots.

[traceOfAuthenticatedAssignment](tools/starstream-bridge/CertifiedTrace.lean)
applies to every satisfying assignment under the same registration, routing,
column zero and template checks as [bound_of_satisfaction](tools/starstream-bridge/RegisteredBinding.lean).
It also requires [checkBoundary](tools/starstream-bridge/Boundaries.lean) on the
assignment's eight public link words. This checks the registered Small ROM
against the pinned method dictionary, fixes the prior link to zero and
recomputes the one-batch link. The initial opening uses zero RAM and
Starstream's initial carried state. The terminal opening binds the submitted
RAM commitment and all 37 carried words. The check enforces the transaction
end conditions and the four I/O words for the pinned statement and roots.

[authenticatedBoundaries](tools/starstream-bridge/Boundaries.lean) derives
the initial RAM, carried input and terminal opening, or gives a collision
between the compared ordered link messages, initial or terminal opening
messages, or initial RAM messages. On the matching branch,
[ExecutedRam](tools/starstream-bridge/CertifiedTrace.lean) shows that executing
the decoded accesses from the initial machine produces a final RAM image
with the submitted commitment. No separate final RAM image is required.

With matching boundaries, [createTraceAccepted](tools/starstream-bridge/Bridge.lean)
gives an accepted trace with matching per-coroutine events and
[RootsMatch](https://github.com/LFDT-Nightstream/Starstream/blob/fc127d2c86c5d8f4ce7b08ccae083254a4d2e8a3/starstream-interleaving-prover/refinement/TraceRefinement/Bridge/TraceCommitments.lean#L41-L51),
or an I/O hash break. That break can be a compression collision or a zero-IV
preimage among the evaluated calls. Each supplied root now agrees with the
corresponding interleaving event fold on the success branch.

[certifiedCreateTrace](tools/starstream-bridge/CertifiedTrace.lean) specializes
this result to a successful native certificate.

#### Coordinator and UTXO executions

[certifiedCreateWithWasm](tools/starstream-bridge/WasmAgreement.lean)
takes independent native certificates for `Coord(1)` and `Utxo(0)` alongside
the interleaving certificate. Each guest needs the checked source mapping,
boot image, static host equations, state pins and a public opening for its
first ordered history link. Guest replay is a conclusion.

[execution](tools/starstream-bridge/WasmExecution.lean) recovers the source
products, named application step, memory run and link on the certified
assignment. Given those source products and the two static checks,
[replayRows](tools/starstream-bridge/WasmReplay.lean) proves all 512 host
transitions and their continuity, including the shared compression inputs
and outputs and the saved outer chain. This part needs no hash assumption.

[fixedEnds](tools/starstream-bridge/WasmAgreement.lean) checks the pinned
start, terminal conditions and coroutine root in the kernel.
[authenticatedEnds](tools/starstream-bridge/WasmEndpoints.lean) binds the
actual guest output to those checks or exhibits a collision between the
compared ordered link messages or terminal openings.
[rawFold](tools/starstream-bridge/WasmEvents.lean) gives the fold of the
outer blocks before decoding.

On the successful interleaving branch,
[agreement](tools/starstream-bridge/WasmAgreement.lean) compares each raw
stream with the canonical blocks from the same restored trace. Either a
compared pair gives a compression collision or zero-IV preimage, or Lean
derives canonical framing, the full guest replay check and equality with
the corresponding events. The accepted trace has those exact owned events.
The original interleaving boundary and I/O alternatives still apply.

The [live check](tools/starstream-bridge/README.md#which-wasm-events-belong-to-the-trace)
compares all lanes with the saved create. The approved templates, WASM
column meanings, initial images, roles and association of the public links
with the verified statement remain trusted. The theorem projects the
assignment directly. The example also trusts local file transfer between
the two Lean projects. The compiler, WebAssembly instruction semantics
and host ABI remain outside the proof. Proof replay does not extract
assignments.

#### Submitted proofs

[DirectCheck.direct_iff](formal/scripts/Create/DirectProof.lean#L816)
equates the executable checker with [registered verification](formal/scripts/Create/DirectProof.lean#L700)
for every byte string at the native Small profile. The [lane frame](formal/scripts/Create/DirectProof.lean#L650)
builds each circuit with `Joint.Ordered.block` and binds one step from zero
to its registered history. The two WASM lanes share a 22-round batch.
Interleaving takes 21 rounds and the packed witness uses 23 variables.
The theorem requires a fitting one-step batch, valid packing and support,
and [Linked](formal/scripts/Create/DirectProof.lean#L708) agreement on the
seed, key, statements, parameter words, geometry, matrix entries, lane
selectors and column offsets.

[DirectCheck.submitted](formal/scripts/Create/DirectProof.lean#L824)
recovers the pinned key, canonical encoding, one-step counts and replay
from a successful check. It gives a W23 response with no unread bytes for
the replayed session, commitment, point, value and opening. These conclusions
only require checker success. For each linked registration it also establishes
acceptance and row binding. The caller must supply the registration and
justify the correspondence between its logical and physical matrices.
[W23.verify_iff and W23.verified](formal/scripts/Create/W23.lean)
relate successful replay to the terminal equations, norm bound and exact
end of input. The first two levels use the W23 geometry. Levels three
through seven reuse the corresponding stages of row `(26,27)`.
Lean uses the fixed setup seed and descriptor digests for the W23 row of
[key30_fresh.aks](crates/protogalattice/artifacts/key30_fresh.aks).
The constants and agreement with upstream Akita remain conformance
assumptions. [DirectCheck.ordered_iff](formal/scripts/Create/DirectProof.lean) builds
the direct registration for a fitting three-lane batch with one step
per lane and the linked W23 profile. It equates checker acceptance with
`Base.accepts` for that registration and a draw bound of 32.
The ideal opening-game coupling above is still required.

[Folded.verify_iff](formal/scripts/Create/FoldedProof.lean#L582) relates the folded
reader to `AkitaRegisteredJoin.verifyRegisteredBits` on every byte string.
It assumes `4 + 4 < 2^e`, a [`CompressSetup` for the runs built with the pinned seed](formal/scripts/Create/FoldedProof.lean#L314),
a key whose bytes equal `key30Bytes`, and
[Registered](formal/scripts/Create/FoldedProof.lean#L525) agreement on parameter
words, row bounds, factored private matrices and public row coefficients.
The [standard setup](formal/scripts/Create/FoldedProof.lean#L319) fixes the
layout internally.
[verify_runs_iff](formal/scripts/Create/FoldedProof.lean#L612) identifies
the returned public runs with those decoded from the same file.
[Folded.ordered_iff](formal/scripts/Create/FoldedProof.lean) specializes
this result to the ordered blocks. When the reader's statements agree with
the computed histories and counts, its acceptance is exactly the check used
by `v1JointCompiledSound`. Applying that bound still requires `Batch.Fits`
and the folding hypotheses above.

The [local reconstruction](formal/scripts/Create/RegisteredReplay.lean)
builds physical registrations from the three supplied create templates.
For this path the file results below derive the verifier inputs from those
registrations for every submitted byte string.

* [PhysicalRegistration.verify_registered_iff](formal/scripts/Create/DirectRegistration.lean)
  checks the three-lane W23 profile with one ordered step per lane. The lane digests,
  selectors, packing, matrix support and header wiring follow from construction
  and checked dimensions. Acceptance is equivalent to those checks and direct
  file verification with the physical algebra and W23 opening predicate.
  The [link](formal/scripts/Create/DirectRegistration.lean#L410) uses blocks
  built from physical cells. The equivalence above relates their executions to
  the logical ordered blocks. It does not identify the two matrix layouts.
* [Folded.verify_registered_runs_iff](formal/scripts/Create/FoldedRegistration.lean)
  checks the physical cells, computes the shared exponent from the widest
  lane and derives the registered folded verifier and exact returned runs.
  [verify_history_runs_iff](formal/scripts/Create/FoldedRegistration.lean)
  derives exponent 22 for the stated column counts. Each of the three
  executions advances the ordered link with its initial and terminal roots
  and a step count of one.
* [direct_applications and history_applications](formal/scripts/Create/RegisteredReplay.lean)
  combine successful reconstruction and acceptance to establish application
  correspondence for each of the same physical blocks. This identifies the
  relation checked by the verifier. Witness extraction still requires the
  security assumptions above.

The caller must independently authenticate templates, ROMs, lane roles and
statements. The file theorems do not authenticate an external registration
directory or establish the ledger's choice of statement.

The caller of [`TransactionVerifier::verify`](crates/pgl-starstream/src/live/verify.rs)
must authenticate the starts and their order. The verifier checks each
claim's step count against its registration and sums the counts for each
lane. Transaction identity and authorization remain ledger obligations.

If the proof selects the method dictionary or step counts, only the bound for
proof-selected statements above applies. Starstream requires a strictly
increasing dictionary, and its circuit rejects a lookup past the end.

## Committed memory in ordered lanes

For each execution the verifier reconstructs the initial boundary from
trusted inputs and the terminal boundary from the claimed final state and
RAM commitment. Both enter the ordered history. The deterministic digest
permits offline guesses. [Committed.sound](formal/ProtogaLattice/Proofs/Nebula/Circuit/JointCommittedLane.lean)
requires bounded geometry, injective packing, a trusted bounded starting
machine matching the ROM, a valid run of committed steps and the claimed
final opening. It yields sequential execution with that commitment or an
inner or outer digest collision. `Ordered.sound` uses this result for each
recovered part.

For native executions, Starstream must also check that the authenticated
programs, method and token bindings, terminal words and transaction
commitment agree with the ledger. The joint proof alone does not check
those ledger rules. For [successive spends](crates/pgl-starstream/live/README.md#prove-three-spends-of-change),
the ledger authenticates the spent output, checks authorization and asset
conservation and prevents competing spends. The archived DR-039 Coin model
does not establish these properties for the native ledger.

## Ordered executions (DR-041)

**Use only public execution traces, application inputs and memory images.**
The [ordered prover](crates/protogalattice/src/joint/prove.rs) calls
[the Rust witness builder](crates/protogalattice/src/circuit/memory/joint/public_trace.rs)
for every step, including native Starstream executions. Memory access and
sorting depend on the values. The terminal RAM commitment reduces the data
sent to the verifier. It provides no confidentiality guarantee.

The [link theorem](formal/ProtogaLattice/Proofs/Nebula/Circuit/JointOrderedHistory.lean)
`Ordered.decompose` assumes a valid path of linked steps, agreement with
the final history, a positive count at most 64 per frame and a matching
total. It yields one path per frame in order or a collision between
distinct link messages from the witnesses or the claimed history.
[The lane theorem](formal/tests/Exec/ExecJointEndpoints.lean)
`v1OrderedSound` also assumes bounded geometry, injective packing, a
valid witness run from zero and trusted bounded starts matching the ROM.
Each recovered execution reaches the claimed state and RAM commitment
or exhibits an inner or outer committed boundary collision.
`v1OrderedComplete` constructs accepted lane proofs for such executions
with fitting layouts and spans and at most 64 steps in total.
The caller still authenticates starts and checks
application requirements. External events with identical public inputs and
outputs have no separate identities in this statement.

[generated_ordered_iff_admits](formal/scripts/Create/JointOrderedEquivalence.lean#L56)
fixes both public roots and the ordered list of memory ports for one step.
A field assignment with column zero equal to one satisfies the sparse
equations of the interpreted generated Rust with those roots and ports
if and only if the [logical ordered block](formal/ProtogaLattice/Implementation/Nebula/Circuit/JointOrderedLink.lean#L294)
has a valid witness with the same roots and ports.

This requires successful [registerOrdered](formal/scripts/Create/JointOrdered.lean#L63),
matching ROM words, [Implements](formal/scripts/Create/JointRefinement.lean#L347)
and [CompleteApp](formal/scripts/Create/JointSeed.lean#L162) for the callback.
[checkOrderedLayout](formal/scripts/Create/JointOrderedEquivalence.lean#L21)
checks routing, topology and the order of auxiliary definitions.
The [solver](formal/scripts/Create/JointSolve.lean) preserves the input
columns, including two four-word roots and all six index bits.

The [source interpretation](formal/scripts/Create/JointRust.lean#L277)
still assumes the host primitives described above. Field assignment
existence leaves witness encoding, span bounds and extraction from
a submitted proof as separate obligations. Each application must
establish its callback hypotheses.

The [DR-041 proof vectors](vectors/README.md#dr-041-ordered-create-proofs)
compare complete Lean and Rust proofs on the native Starstream create
circuits. They use two Small WASM lanes and one interleaving lane. One
create uses the W23 direct schedule. Three creates use two folds per lane.
The [W23 emitter](formal/scripts/Create/W23Prove.lean) uses the schedule
parameters and descriptor digests from the pinned Akita catalog. Rust
verifies both compressed proofs. The [submitted-file checks](#submitted-proofs)
use the same native circuits. Agreement on these inputs
does not establish a general theorem about Rust or authenticate the
application rows, witnesses and starting images supplied to Lean.

The [generic verifier](crates/protogalattice/src/joint.rs) checks the
execution count and reconstructs per-lane histories from the expected
circuit indices, trusted starts and ordered claims. The
[Starstream adapter](crates/pgl-starstream/src/live/verify.rs) maps
programs and coroutine roles to those positions. The caller authenticates
the statements and must account for any proof-selected parameters. In
particular the Starstream runtime uses the submitted method dictionary
to construct the interleaving program. The fixed-dictionary assumption
above requires a separate check against a trusted registration. A shared wire
encoding does not make proofs interchangeable. The frontend has no persistent
ordered checkpoint or batch submission format.

## Prover checkpoints

The [ordered checkpoint](crates/protogalattice/src/joint/prove/checkpoint.rs)
holds private state in memory. Resume requires matching registrations.
The caller must retain the same capture across segments and track its
position independently. Starts and lengths do not uniquely identify a capture.

A [lane checkpoint](crates/protogalattice/src/lifecycle/run/checkpoint.rs) contains private
witness data. Only resume bytes from confidential, authenticated storage.
The checksum detects accidental corruption. Anyone who can replace a
checkpoint can also replace its checksum. Resume restores local progress
and confers no verification result. Verify the compressed proof against
independently authenticated statements as usual.
