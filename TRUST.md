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
an array, which no theorem equates to the prover's fill (DR-018, Phases 3e-iii and 6b). The checks'
columns of `vectors/memory_run/` come from the same glue, and its step words are the proven honest
witness's, read through arrays that Lean proves equal to it (`vectors/README.md`). Lean checks every
row on these assignments before it writes.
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
| Module-SIS is hard at v1's instance `(κ, m, N, q, β) = (17, 2^19, 64, q, 16777216)` | The alternative output of every extraction: `V1LaneBindKnowledge`, `V1LaneStepTreeSS`, and the chain of `V1LaneFoldChain` and `V1LaneKnowledge`, where a deepest nonzero collision satisfies the bound 12484608 within `chainMSIS` = 16777216 (`LaneChain.CollOK`, under the run hypotheses below), on the circuit's key of `2^19` ring elements, which `V1MSIS` pins (DR-027, "Dropping the refresh"; DR-030, section 4; DR-033, item 5). Without the refresh it is v1's largest bound. `V1LaneBindKnowledge` covers keys up to this width, `2^19`, and a solution on a narrower key pads to one on a key of this width that begins with it (`MSISPadWidth`) | Estimated (section 5): by `msis_cost.py`, which CI runs and which agrees to 0.005 bit in each cost model with the lattice estimator's run at v1's rank, bounds and key of `2^19` ring elements, the chain's bound 16777216 included. At κ = 17 that bound gives 177.40 bits in the estimator's default model and 137.27 in ADPS16 quantum core-SVP on v1's key (computed, DR-033). κ = 16 would give 126.14 there, and at least 120 on every bound (computed); v1 keeps κ = 17. `Params.MSISHardFor` names the owner's verdict; for a verdict antitone in the bound, hardness at the chain's instance gives it (`V1MSIS`) |
| AFK22's Theorems 1 and 3 (Attema, Fehr and Klooß, J. Cryptology 36(4), 2023): special soundness on trees gives knowledge soundness with error `Er(k; N)`, by an extractor of `K = ∏_i k_i` expected prover calls, and `(Q + 1) Er` after Fiat–Shamir against `Q`-query provers | DR-012's 120-bit count: one step's `Er` lies between `235/2^128` and `237/2^128`, below `2^−120` (`V1LaneKnowledgeErrors`) | Cited, not stated. Lean proves the premise, the whole step on the lane cube special sound on trees at the arities counted (`V1LaneStepTreeSS`). The extractor needs `2^38 · 3 · 9^25` expected prover calls, between `2^118` and `2^119` (`V1LaneKnowledgeErrors`), about `2^118.83` (computed). Module-SIS gives 137.27 bits in ADPS16 quantum core-SVP at the chain's bound on v1's key (the row above), so a reduction through this extractor keeps about 18.4 of them (computed), far below the target, and this route gives no concrete knowledge bound at 120 bits. Only the binding route does, with no assumption beyond MSIS: threshold below `3/2^121`, about `2^−119.49` at v1's CCS (computed), and fewer than 365 expected prover calls for any shape within the 255-unit budget, 346.09 at v1's (`V1LaneBindKnowledge`, `V1LaneBindArithmetic`; `step_security.py`, computed) |
| Challenges uniform in `E` and `C` (DR-027, The review, risk 2) | Every knowledge error and the binding route's threshold, so the step's margin: at `2^19` it spends 236 of the 255 units that keep a sum below `2^−120` at `\|E\| = q²` (`V1LaneBindShapes`) | Assumed with the next two rows. Lean states every error for uniform challenges: `V1LaneKnowledgeErrors` counts each challenge's bad values out of `\|E\| = q²` or `\|C\| = 5^64`. The transcript draws an element of `E` as two field elements of the sponge, which is uniform on `E` when they are (inferred), and a challenge of `C` within `2^−173` of the uniform law from uniform elements (`V1DrawLaw`). DR-027's stacked step rested on the same assumption (DR-027, The review) |
| Fiat–Shamir for the non-interactive step that Rust runs | The deployed verifier | Not proved. Lean proves what the verifier accepts (`LaneFSVerifyAccepts`: DR-027's stacked front end on the lane cube at the challenges the transcript gives, then the fold's output at degree 1), why it rejects (`laneFsCheck_eq_error_iff`, `LaneFSRejectsLength`) and completeness (`LaneFSHonest`). For the AFK22 route, `(Q + 1) Er < (Q + 1)/2^120` for Q queries is arithmetic on the cited theorem, and Lean proves it at v1's step, whose `Er` is below `237/2^128` (`V1FiatShamirErrors`, `V1LaneKnowledgeErrors`). It gives no concrete level, since that theorem's extractor makes about `2^118.83` prover calls, which leave about 18.4 of the 137.27 bits that Module-SIS gives in ADPS16 quantum core-SVP at the chain's bound on v1's key of `2^19` ring elements (computed). For the binding route no published theorem gives Fiat–Shamir (DR-002). DR-013 (accepted) names the assumption, as SuperNeo does, against the actual verifier and the binding route's success event, and starts a proof. Lean proves the random oracle's escape bound (`OracleEscapeBound`, adapted from Ironwood), a uniform permutation's escape bound (`PermEscapeBound`), the capacity collisions (`CapCollisionBound`, specialized to v1 by `V1CapCollision`), that the sponge's calls are queries to the permutation's oracle (`SpongeOnPerm`), and that a step makes at most 177 of them at state width 0 (`V1LaneSpongeCalls`). Lean also proves the sponge's trace in DR-008's adding mode (`DuplexTrace`), that Chiesa and Orrù's BackTrack and LookAhead never err on a trace of a permutation with no capacity collision and that BackTrack keeps what it finds (`BackTrackUnique`), that after any adversary BackTrack at the sponge's own calls returns its root and blocks (`BackTrackHonest`), and that for Q ≤ q¹², BackTrack is stable outside a set of permutations whose share is bounded by the v1 collision term (`V1BackTrack`). The simulator of their proof (their sections 5.4 and 5.5), Lemma 5.1's bound, the experiment against the actual verifier, the challenges' bad sets and the forking step are not yet stated. Until they are, no number covers the non-interactive step (DR-013, decision 3 and Next) |
| DR-018's Assumption 1 (A1), that v1's non-interactive fold verifier is knowledge sound, with one error `ε` for every admitted adversary, even against a prover whose circuit computes Poseidon2 and the commitment. Since DR-027 that verifier is the stacked light fold below the cap, on the lane cube since DR-030, and v1 has no refresh | IVC knowledge soundness (`V1LaneKnowledge`, and with compressed final proofs `LaneFinalKnowledge` and `V1LaneFinalKnowledge`, through `IVCLemma17`) | A named hypothesis, `Assumption1`, taken with Lemma 17's composition premise `Closed`. The [v1 computational claims](formal/ProtogaLattice/Claims/Security/Open/Security.lean) instantiate admission and efficiency with finite machine control, a bounded random tape and an expected transition bound on each encoded input. Table-free polynomial recursive updates and bounded child-tape composition are proved in `RecursiveUpdate.closure`, `RecursiveUpdate.adaptive_runtime`, and `RecursiveUpdate.adaptive_child_bounded`. Constructing a compact fold extractor and proving end-to-end (A1) soundness for the deployed verifier remain open under DR-018's (A4). (A1) extends DR-013's assumption, and Lean states neither DR-013's transfer nor a derivation of (A1) from it (DR-013, Status). No number bounds `ε`, and Lemma 17's rewinding gives no concrete level at 64 steps, so the claim there rests on (A1) as a heuristic (DR-018, item 5) |
| Akita's knowledge soundness with the error `εAkita` (DR-028, section 7) | The compressed final verifier with Akita's openings (`LaneFinalRealSound`) and the IVC's knowledge with compressed final proofs and Akita's openings (`LaneFinalRealKnowledge`, `V1LaneFinalKnowledge`) | A named hypothesis, `AkitaKnowledge`, in the shape of SuperNeo's `FinalVerifier.AkitaKnowledge`, which its `FinalVerifier.real_soundness` takes as a hypothesis and its `FinalHistory.real_soundness` takes for one prover (SuperNeo's Lean at `b4e170d`). It says that for every prover with Akita's openings there is a prover of the game with ideal openings and the same `Q` queries whose probability of the target's event is at most `εAkita` lower. The event is an accepted run that the verifier in the clear rejects with every witness of its `U_n` and its last fresh instance, or a false history of a run. With ideal openings Lean proves the rest. The verifier's bound is `Q · error` (`LaneFinalSound`), with `error` at most `2^−120` at v1 for up to 64 runs, 128 claims (`CompressLaneError`), and each run's knowledge error is `(L − 1) ε + Q · error` (`LaneFinalKnowledge`), since the compressed final proof has no last fold (DR-033, item 6). No number bounds `εAkita`. One premise of Akita's extractor, that challenge differences are units, is proved (`AkitaRingUnits`). Akita's Fiat-Shamir proof is in the classical random-oracle model only, and Akita is unaudited (DR-028, Open). For SuperNeo's parallel Lean formalization of Akita's key30 schedule, fold, and extraction, see SuperNeo PR #296 (`5fd5f2ae`); `formal/tests/Meta/PremiseAudit.lean` adopts its fail-closed premise audit (credited in `NOTICE`) |
| Runs of at most 64 steps | The IVC's run | For an accepted tree of `L` folds at depth `d` with `d + L ≤ 64`, a valid strategy and the field and grid hypotheses of `V1LaneFoldChain`, extraction is deterministic. At a node with `j` folds below it, `LaneChain.CollOK` bounds each nonzero collision by `6T(8192 + 128 j) ≤ 12484608 < 16777216` if every child subtree satisfies `AllZero`. This always holds at a deepest node with a nonzero collision. If every collision vanishes, the witness has bound `8192 + (64 − d) · 128` and every fresh opening is valid. For the IVC, `V1LaneKnowledge` proves knowledge soundness in Lemma 17's shape at v1 from (A1) and `Closed`, for every application block that fits, at the one size Lean emits, `2^19` (DR-030, DR-033). For every admitted adversary whose claims take at most `n` steps, `n` stages of efficient extractors leave at most an `n ε` share of its tapes and coins with an accepted claim and no valid extraction. A valid extraction is the application's witnesses of the run, a collision of the state hash or a Module-SIS solution at 16777216. Without (A1) nothing probabilistic covers a run, since nesting one step's binding-route extractor in the next multiplies the cost at every step (inferred, DR-002). The IVC verifier is proved to accept exactly what HyperNova's Construction 2 accepts over v1's step (`V1LaneVerifyAccepts`, in `LaneIVCTargets`), and at v1 every honest run of at most 64 steps (`V1LaneComplete`). It rejects a longer run (`SPEC.md`, Algorithm 5) |
| Memory checking for exported whole-run fixtures (DR-037, with DR-033's three copies over `F`): the run's three challenges uniform after its records | Memory checking on the IVC (`V1LaneRunMemory`, `V1LaneRunMemoryBlock`, `V1LaneRunMemoryJoined`) | Lean proves the whole-run check's deterministic soundness and completeness (`WholeRunMemorySound`, `WholeRunMemoryComplete`), the fingerprint of a tuple's word `v + 2^32 · t + 2^(32 + W_ts) · g`, at most `m` bad challenges a copy and an `(m / q)^3` share over three independent copies of `F` (`MemoryFingerprint`), the whole-run challenge game, where the records come after the run's one challenge and a retry that names other records exhibits a Poseidon2 transcript collision (`WholeRunMemoryGame`, `V1WholeRunMemoryGame`), and the memory round under state restoration, where the prover names the run's records and then draws its challenge: at most `Q (m_run / q)^3`, and on Small's geometry at most `2^−142` a query (`WholeRunMemoryRound`, `V1WholeRunMemoryRound`). On v1's IVC a bad challenge is an explicit alternative of the extraction, beside collisions of the state digest, the claim digest, the record chains and either lane's state hash, and Module-SIS solutions (`V1LaneRunMemory`). Not proved: that the deployed challenges, which the circuit derives from the chain roots by the Poseidon2 transcript, behave as the game's uniform draws. SuperNeo leaves the same step open. The memory check is two blocks of v1's rows, a step block of `n` Nebula steps and a close block, with the state digests and the record chains on DR-008's Poseidon2. They refine the whole-run step and close (`RunBlockRefines`, `CloseBlockRefines`). Rust attaches the step block as the cells `step_ccs.bin` holds, alone or, in DR-030's unit H7b2, joined to an application's cells that read its view (`RunBlock.joinCells`, with a cross-check in `vectors/memory_run/joined_pad.json`), and the close block as the cells `close_ccs.bin` holds. The blocks those cells define have the blocks' valid witnesses and next state (`RunBlock.memoryCells_block`, `RunBlock.joinCells_joined`). `V1LaneRunMemoryBlock` and `V1LaneRunMemoryJoined` prove, for every valid plan whose blocks fit the step, that the assembly on cells of `F'` alone and those cells is the CCS of v1's IVC with the block they define, and `V1LaneRunMemory` for the two lanes. The first test plan's step block fits from `2^17` columns (`RunFirstPlan`). On Starstream's Small geometry with 47 state words, the step block of one step takes 144,464 of v1's `2^19` ring elements with `F'`'s and the close block 229,660 (`RunBlockSmallFits`, `CloseBlockSmallFits`). Rust reads `z_{i+1}` of each block from four forms that Lean proves give it (`RunBlockNext`) |
| DR-008 models the Poseidon2 permutation as ideal, and DR-011 models SHAKE128 as a random oracle. For the IVC, the state hash is collision resistant, DR-018's (A2) | The transcript, the key and the IVC's state hash | For a public v1 gamma address, comparing one oracle reply to the locally computed duplex value succeeds with probability one on deployment and exactly 1/q² for an independent uniform entry (`HistoryExtraction.gamma_public_comparison`). The ideal gamma retry bound therefore needs a transfer specific to protocol success. Lean's Fiat–Shamir theorems hold for every hash (`LaneHash`). A collision of the state hash is an output of `V1LaneKnowledge`'s extraction, and `V1LaneStateHashBinds` (in `LaneIVCTargets`) makes it a collision of DR-008's sponge on two different inputs or of the accumulator digest on two different accumulators. On the framed A2 wire, one collision evidence string exists for every seed, with both counters and hash-key fields zero (`PrimitiveSecurity.state_hash_profile_limit`). Because `laneAccDigest` is unkeyed across seeds, a non-uniform affine-time TM2 wins even the keyed structured state-hash game with probability one across all 256-bit seeds without a per-seed lookup table (`PrimitiveSecurity.keyed_structured_polytime_limit`, `PrimitiveSecurity.keyed_hash_polytime_limit`, `PrimitiveSecurity.keyed_structured_branch_split`). For the checked kind-14 reporter’s canonical collision encoding, 1,554,732 control units and a time allowance of `n + 2` suffice for success one in the primitive game (`ClearFile.accumulator_report_limit`). These counting proofs neither compute colliding inputs nor show they arise in an accepted history. `PrimitiveSecurity.keyed_break_zero_on_state_branch` proves that this bypass has probability zero on the seed-keyed state branch, and `PrimitiveSecurity.compact_split_keyed_history` assumes a budgeted keyed-state bound. For each admitted attacker, a single admitted extractor must bound its probability of missing a report and its probability of returning a valid, reached accumulator collision from that attacker’s accepted statement. For the checked kind-14 extractor, `ClearFile.seeded_reached_accumulator` charges only reached collisions at iteration two or later, and `ClearFile.reached_accumulator_fold` recovers its checked fold openings. `ClearFile.seeded_prefix_descent` follows each accepted shorter file and charges the frequency at which a reached collision emits a rejected child. Quantitative bounds on that rejection frequency, replay loss and the deployed primitive advantages remain open. [A2 resource limit](formal/ProtogaLattice/Claims/Security/Primitives.lean) |
| The statement digest `pgl/pp` binds the key and the CCS | Strong Fiat–Shamir (DR-007 item 1): the challenges depend on the relation through `pp` | Proved up to a collision of DR-008's sponge, for setups of any shapes whose CCS words lie below `q`: the CCS's encoding is injective and begins with its shape, so two seeded setups with the same digest are the same seed, `κ`, `m`, shape and CCS, or the sponge collides (`PPBindsSetup`). For the golden circuit the word bound is a compiled `#guard`, not a theorem: the kernel does not reduce the circuit's generator (`decide +kernel` gets stuck after 154 s, measured 2026-10-25). The IVC's verifier derives `pp` itself from `F'`'s decider key (`LaneIVC.pp`; DR-011, accepted), as Rust's seeded setup does (`LaneSetup::new`). The `lane_fs/` vectors and the `lane_run/` runs use explicit keys and carry fixed bytes for `pp`. The golden run of `lane_golden/` derives its key and `pp` from a seed, as `F'`'s package does. Since DR-014 the CCS's words end with its state width, so `pp` binds the public columns too |

The six-lane whole-run Small fixture uses the single-group W24 Akita opening. The six-lane compression bound assumes that the opening binds the same witness table before the fresh challenges and preserves the query budget. Applying it to the pinned Rust verifier requires establishing that assumption for this row. [Compression bound and hypotheses](paper/decisions/DR-034-direct-fresh-compression.md#security)

### Joint terminal recovery

[DR-043](paper/decisions/DR-043-joint-terminal-recovery.md) gives a
conditional theorem for **one registered three-lane create**. For any
folded schedule, start with
[`joint_ledger_fold_reduction` and `joint_ledger_fold_ten`](formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean).
The former keeps the primitive advantages and local error symbolic.
The latter bounds acceptance together with failed recovery of the
original packet by **2⁻³² + 890/2²⁰ < 2⁻¹⁰** under the assumptions below.
False acceptance implies this event.
The probability includes rejected trials in the denominator. The ten bits
describe a probability threshold. Computational security remains open.

**Register before sampling.** [Automatic.Registry](formal/akita296/W22Dispatch.lean)
fixes the transaction, programs and trusted starts for the coordinator,
UTXO and interleaving lanes. It requires a matching W22 layout at every
seed. The folded mode uses the same three programs. Registration covers
the joint circuit and layout constraints, the initial memory and ROM.
For a generic typed deployment the caller supplies that registration, a
reader, the message width and public retry padding. It must authenticate
the ledger policy and relate the submitted bytes to the typed proof.

**Serialized one-step create.** Use
[`authorized_bytes_ten`](formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
for the fixed authorized-amount transaction. Lean supplies the
[reader](formal/akita296/W22Body.lean), [padding](formal/akita296/W22BytePadding.lean)
and [transfer from the byte verifier](formal/akita296/W22ByteAcceptance.lean).
[The two public checks](formal/akita296/W22AuthorizedSetup.lean)
derive the schedule, layout and native-to-logical row implication.
The ledger must authenticate the [matrix inputs](crates/pgl-starstream/live/rows.json),
the registered program and the chosen initial states. An arbitrary checked pair
of matrices can describe a different application. The security claim concerns
execution of those registered rows. It assumes the compiler implements the
intended WASM and interleaving semantics.

The byte producer sees the sampled public seed and setup. Each run can
make up to 2²⁰ challenge requests and 2²⁰ digest requests. The verifier
adds at most 507 and two respectively. For this producer's compiled
reductions, assume the **sum** of [Akita matrix advantages](formal/akita296/W22SelectedMSIS.lean)
is at most 2⁻¹² and the [direct collision report](formal/akita296/W22LedgerDirect.lean)
has probability at most 2⁻¹³. These are probability assumptions at the
[extractor's resources](formal/akita296/W22LedgerCost.lean).

The [joint failure bound](formal/akita296/W22ByteJoint.lean) is
**2⁻²⁰⁰ + 2⁻³⁵ + 2⁻¹² + 2⁻¹³ < 2⁻¹⁰**. It counts accepted runs with a
digest collision or guess and clean accepted simulations missing a
receipt. The [exact split](formal/akita296/W22SubmittedSubprobability.lean)
holds for every filter on the seed, setup and observed result. Each
[receipt](formal/akita296/W22ByteReceipt.lean) preserves the producer's
transaction bytes and supplies one execution for each of the three lanes.
Both WASM roles share a program. Registration fixes their separate entry
points and initial states before sampling.

The [two modes](formal/akita296/W22ByteModes.lean) use the same registered
session, prefix equations, statement shape and opening checks. The ROM
uses ideal prefix draws, setup coefficients, opening challenges and
terminal digests. The measured create uses a fixed setup and concrete
hashes. Its replay checks interoperability. Applying the bound to those
fixed choices requires an additional instantiation argument.

**Typed experiment.** Sample a public 32-byte fold seed, a shared array of 2²⁴
independent uniform base-field elements for Akita, a finite prover tape
and independent ideal Akita tables with extractor coins. The prover sees
the seed and setup. It can query across all 64³ count triples, with at
most 2²¹ queries along every path, then submit one tagged terminal packet.
The [selected experiment](formal/akita296/W22Selection.lean) preserves that
packet. Only Akita uses a classical random oracle. The challenge inside
F′ is the deterministic Poseidon2 computation.

**Fixed ledger.** The [registration check](formal/akita296/W22Ledger.lean) ties the allowed
count triple to complete batches, checks the entire supplied schedule and
five-byte header, and compares the sorted method dictionary with the
interleaving ROM. The trusted profiles and program image must still
correspond to the intended application. [Ledger.Realizes](formal/akita296/W22LedgerExecution.lean)
states execution directly in terms of these programs and ledger counts.
An accepted submission selects a unique tag. [Ledger.miss_at](formal/akita296/W22LedgerCost.lean)
then charges at most 2⁻³² for missed answers, even if the prover also
queried other tags.

**Recursive knowledge assumption.** Let N be the total number of
predecessors in the three lanes. For each lane and position, fix the
extractors already chosen for larger indices. Roll the original experiment
forward, extract the Akita openings and walk backward until the requested
position. If the walk stops earlier, that trial contributes no loss at
this position. [Fold.Knowledge](formal/akita296/W22FoldKnowledge.lean)
requires a single program chosen before sampling that fails on an accepted
fold with joint probability at most 2⁻¹⁹. This applies to every such choice
of programs at larger indices. The [game equivalence](formal/akita296/W22FoldGame.lean)
counts failures over the same sampled tapes, including all rejections in
the denominator. It gives no pointwise guarantee for an individual claim.

Each program in the [supplied family](formal/akita296/W22FoldSampler.lean)
receives a seed, setup, original prover tape, observed query log, one fresh
private draw and the reached fold claim with its output witness. It must
produce openings of both inputs or a valid short kernel. The caller must
justify the efficiency of this family and of the supplied prover, reader,
padding and registration. Lean proves the finite probability calculation
and call bounds. It does not certify the runtime of arbitrary Lean functions.

| Term for a registered folded ledger | Required bound |
|---|---:|
| [Missed Akita answers](formal/akita296/W22LedgerCost.lean) under the 2²¹ query cap | 2⁻³², proved |
| [Selected folded Akita MSIS advantage](formal/akita296/W22SelectedMSIS.lean), summed over matrix indices | 2⁻¹², assumed |
| [Reported folding MSIS solution](formal/akita296/K30Primitive.lean) for the derived rank-17 key with norm at most 2²⁴ | 2⁻¹³, assumed |
| [Reported hash collision](formal/akita296/W22FoldEvidence.lean) at the fold domain width or between distinct bounded joint state and memory openings | 2⁻¹³, assumed |
| [Failed single-fold extractions](formal/akita296/W22FoldKnowledge.lean) | N × 2⁻¹⁹, from the knowledge premise |

The folding MSIS and hash bounds each cover the first valid report
across the three lanes for every plan from the supplied family, averaged
over the full experiment. These events are counted even when the ledger
would reject. No independence between reports is assumed. The fixed
Poseidon2 fold needs independent knowledge-soundness justification.
Binding alone and the outer Akita random oracle do not supply it.

The [resulting bound](formal/akita296/W22FoldBound.lean) is
**2⁻³² + (512 + 2N)/2²⁰**. N is at most 189. The numbers are an explicit
allocation of error, with no hardness estimate inferred from a lattice
estimator. For the sample lengths (3, 1, 1) the bound is
**2⁻³² + 516/2²⁰** if that registration is available. The
[work proof](formal/akita296/W22FoldWork.lean) gives exactly n − 1
predecessor calls for successful delivery of an n-step lane.

For a ledger with three single steps, [`joint_ledger_direct_ten`](formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
requires just the direct Akita MSIS and direct collision bounds in addition
to registration, the oracle model and the query limit. The
[direct loss](formal/akita296/W22LedgerDirect.lean) is at most
**2⁻³⁵ + 2⁻¹² + 2⁻¹³**, even with queries to other length triples.

**Separate raw-response reduction.** The earlier
[`joint_ledger_ten`](formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean) gives 830/2²⁰
for a fixed ledger under raw projection and fixed-target assumptions.
[`joint_automatic_ten`](formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
allows selection across length triples after seeing the oracle and
gives 893/2²⁰. These estimates use the following separate budget for
unrestricted length selection.

| Term in the joint bound | Required justification | Units of 2⁻²⁰ |
|---|---|---:|
| [Missed Akita answers](formal/akita296/W22SelectedMiss.lean) | Proved from the query cap and the registered schedules, including adaptive selection. | 64 |
| [Akita MSIS](formal/akita296/W22SelectedMSIS.lean) | Assume the **sum** of selected direct and folded matrix-solver advantages is at most 2⁻¹². Repeated matrix occurrences are charged separately. | 256 |
| [Fold MSIS](formal/akita296/K30Primitive.lean) | Assume the probability of reporting a nonzero kernel vector of norm at most 2²⁴ for the sampled rank-17 key is at most 2⁻¹³. | 128 |
| [State and memory binding](formal/akita296/W22SelectedReceipt.lean) | Assume the selected report of a valid bounded state or memory collision succeeds with probability at most 2⁻¹³. | 128 |
| [Fixed-challenge target](formal/akita296/K30JointCut.lean) | **Unvalidated.** Assume probability at most 2⁻¹³ for the selected fold to report a good pair whose interpolated openings hit the algebraic bad set under the actual challenge. | 128 |
| [Raw Ajtai projection](formal/akita296/W22SelectedProjection.lean) | **Unvalidated.** For every suffix schedule and position there must be one allowed program with joint residual gap probability at most 2⁻²⁰. Lean sums over 3 × 63 positions. | 189 |

The fold MSIS, collision and target bounds must hold for **every** schedule
in the supplied program class. One schedule is chosen before the random
trial. The [program interface](formal/akita296/W22SelectedTools.lean)
exposes the original observed queries and replies, seed, selected counts,
setup, tape and reached raw input. It supplies no previous witness or
private retry transcript. [Raw.Good](formal/akita296/K30Raw.lean)
requires two distinct short responses to the same pair of commitments.
Lean derives the predecessor check, the MSIS alternative and the algebraic
target from these responses. Ordinary binding gives no second response.
An interactive bad-set count gives no probability bound for Poseidon2 on
adaptively selected inputs. These two extra hypotheses require independent
analysis before attributing the recursive result to standard primitives.

The [direct-only theorem](formal/akita296/W22EndToEnd.lean) needs neither
inner-fold hypothesis. The [fixed-seed reduction](formal/akita296/K30JointResults.lean)
retains the actual report probabilities. The sampled-seed corollary gives
no bound for an arbitrary pinned seed. The [resource statement](formal/akita296/W22SelectedResources.lean)
counts retries, expected prover executions, local requests, original
queries and fold visits. It requires efficient implementations of the
supplied algorithms for a computational interpretation. See the
[efficiency argument](paper/decisions/DR-043-joint-terminal-recovery.md#basic-efficiency)
for its limits.

### Recursive Nightstream

The following registration uses the earlier 42-word carry. The joint memory
circuit in [DR-038](paper/decisions/DR-038-incremental-memory.md) has different
public inputs and a separate security argument.

[DR-040](paper/decisions/DR-040-terminal-recursive-recovery.md) uses a
typed terminal proof and a classical random oracle for Akita. F′ still
evaluates the fixed Poseidon2 fold transcript. Two additional assumptions
about this internal fold need independent cryptographic justification.
Neither follows here from Module-SIS or collision resistance.

**Registration.** Fix the trusted transaction, starts, compiled programs,
segment geometry, lengths, message width and deterministic readers. Each
run has between one and 64 steps. Bind the selected registration and
oracle domains to the verifier. [Public.verify](formal/akita296/K30Public.lean)
takes exactly one terminal packet per run. Its finite layout and
[address separation](formal/akita296/K30Presentation.lean) are statements
about typed messages. A deployment must justify the correspondence to
its byte parser, transcript and setup. An efficient reader must support
honest messages. A reader that rejects every proof would yield a vacuous
soundness guarantee.

**Experiment.** A joint adaptive classical prover sees the setup. It
may make at most 2²¹ prefix queries on every path across all three runs.
The public Akita setup is a shared uniform supply. The experiment samples
the prover tape, public oracle and private replay coins. The
[fixed-seed theorems](formal/ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
fix the separate fold seed. [seeded_ivc_ten](formal/ProtogaLattice/Claims/Compression/Nightstream/SeededCreate.lean)
instead samples that seed uniformly from 32 bytes and rebuilds the
registration. The latter averages the bounds below over that seed.
The prover sees the seed in either experiment.

**Numerical hypotheses.** The joint failure event is acceptance with
unsuccessful recovery of the original registered execution. The
[general reduction](formal/akita296/K30Recursive.lean) charges six
events in addition to the proved Akita error of 3/2²⁰.

| Hypothesis | Required upper bound |
| --- | ---: |
| Sum of the [Akita MSIS advantages](formal/akita296/K30TerminalGame.lean) over the 324 matrix positions in the shared setup | 2⁻¹² |
| A [collision report](formal/akita296/K30IVCReports.lean) for authenticated state or memory data | 2⁻¹³ |
| A [memory closing target](formal/akita296/W24MemoryTarget.lean) at the actual challenge | 2⁻¹³ |
| A [short nonzero fold kernel](formal/akita296/K30Primitive.lean) for the shared seed-derived key at radius 2²⁴ | 2⁻¹³ |
| A [fold prefix and two short responses](formal/akita296/K30Raw.lean) that hit a local algebraic target on the Poseidon2 path | 2⁻¹³ |
| A [residual projection miss](formal/akita296/K30Cut.lean) at any one specified predecessor position | 2⁻²⁰ |

The four joint report bounds apply to every admitted extraction plan.
For the last row, each choice of later tools and each position must
admit a tool meeting that position's bound. The tool gets the raw
input, public setup, tape and observed query log. It must produce two
short responses to distinct challenges on the same commitment line.
[Raw.direct_gap_iff](formal/akita296/K30RawDirect.lean) removes the two
cases that the extractor can answer directly. The actual target bound
and this remaining knowledge requirement are the two new assumptions.
The [interactive density](formal/akita296/K30Sparse.lean) only covers an
opening pair fixed before uniform interactive challenges.

**Scope of the claim.** Under these premises the joint probability is
at most 960/2²⁰ < 2⁻¹⁰. For Small, no predecessor positions exist and
the first three hypotheses suffice for 515/2²⁰. Medium needs the
remaining hypotheses and gives 773/2²⁰. Lean counts
[oracle requests and prover executions](formal/akita296/K30TerminalBounds.lean)
and [private solver calls](formal/akita296/K30RecursiveWork.lean).
The caller must choose efficient readers, a restartable prover and an
efficient program class. An unrestricted Lean function may encode a
lookup table or use classical choice. A solver specialized to a fixed
matrix may already contain a short kernel vector. The fixed-seed result
requires bounds on the stated reporters. The sampled result uses one
[program schedule](formal/akita296/K30SeededProgram.lean) across seeds.
It gives no hardness guarantee for a particular deployed seed.

### Registered Nightstream histories

[DR-044](paper/decisions/DR-044-registered-history.md) specifies a
separate batch verifier. It requires additional ordered Akita openings for
the prior assignments. Earlier sections on A1 and assumed Akita opening
knowledge describe other verification routes. The
[registered_reduction](formal/ProtogaLattice/Claims/Compression/Nightstream.lean)
derives its loss with neither premise. Select the registration and verifier
before drawing the setup and oracle. An implementation accepting the union
of formats would need to account for all of them.

**Trusted inputs.** [Deployment](formal/akita296/K30Deployment.lean) takes
the ledger transaction, initial states, seed and the three compiled runs.
Their application interface must faithfully model the intended program.
It contains the local step soundness and completeness proofs, geometry and
field constraints, cell reads, layout fit, the segment counts and the
positive number of application steps per slot. The
[exact premise list](formal/artifacts/claims-premises.tsv) includes
`Claims.Nightstream.registered_ten`. The [Small and Medium constructors](formal/akita296/K30Profiles.lean)
use the checked compiler packages, including the registered root and key
equalities. Registration must authenticate these inputs and match the
intended ledger. The prover supplies the final claims. A fallback claim
serves only to type the program. [Deployment.no_default](formal/akita296/K30Deployment.lean)
rejects missing claims.

**Idealization.** [Typed.readers](formal/akita296/K30Typed.lean) fixes
the finite body format and projections for inner messages and nonces.
The registered word fields determine the claims, headers, commitments and
tower data. The verifier consumes typed full-prefix oracle replies. Use
efficient fixed readers and a replayable classical prover with at most
2²¹ oracle queries on every tape and setup, including private replays.
The query bound applies to one joint adaptive prover. The setup in
`registered_ten` is a single uniform field vector shared across all rows.
The theorem makes no assertion that a fixed SHAKE stream is uniform,
that a deployed duplex realizes these replies, or that Rust parses the
typed protocol. Challenge independence leaves the following two
Poseidon2 assumptions in force.

**Primitive budgets.** [The three games](formal/akita296/K30Ten.lean)
measure the success of the indicated reductions, with all setup, replay
and producer randomness. Each row below is a hypothesis for
`registered_ten`. The first row is a sum across the whole family.

| Bound | What the reduction must produce |
|---|---|
| Σᵢ AdvMSISᵢ ≤ 2⁻¹² | [Uniform.solver](formal/akita296/K30Uniform.lean) supplies a nonzero kernel with the specified norm for one ordinary uniform matrix. Its shape, norm rule and bound come from the [registered view](formal/akita296/K30Report.lean). |
| Pr[collision] ≤ 2⁻¹² | [Mixed.pair](formal/akita296/K30MixedBound.lean) returns distinct inputs with the same Poseidon2 output from the recursive lane or the Nebula state or memory chain. |
| Pr[target] ≤ 2⁻¹² | [Mixed.targets](formal/akita296/K30MixedBound.lean) returns at most 68 records. At least one satisfies the bad-round relation at its actual Poseidon2-derived memory challenges. |

[Uniform.shared_eq](formal/akita296/K30Uniform.lean) embeds a challenge
matrix in the common coefficient stream and supplies independent remaining
coordinates. Selection of a single report gives the sum over 6 × 54
occurrences. The 324 views may overlap. A sufficient individual assumption
is 1/(324 · 2¹²) per solver. Estimator outputs by themselves imply none of
these advantage bounds. [Round.Target.densityAt](formal/akita296/W24MemoryTarget.lean)
bounds the density for an independent uniform draw by 2⁻¹⁴⁵ at the checked
geometry. The adversary can influence the record used as input to the
fixed hash. The third assumption charges exactly that event.

**Fixed setup.** For a specified supply and a randomized producer,
[registered_pinned_ten](formal/ProtogaLattice/Claims/Compression/Nightstream.lean)
charges the probability of a successful joint kernel report at that
supply directly, again at most 2⁻¹², along with both Poseidon2 bounds.
[Registry.reduction_at](formal/akita296/K30Fixed.lean) averages each
event over the same independent uniform private tape and oracle
experiment. Individual tapes may have higher success. The query cap
and resource bounds still apply on every tape. The one-element tape
recovers the deterministic case by `Registry.unit`.
Applying it to a concrete key requires authenticating the full coefficient
stream. [Expansion.matrices](formal/akita296/K30Pages.lean) checks all
prefixes given a successful full page derivation. No average-case to
fixed-key transfer is assumed in the proof.

Both numerical results give joint probability at most 777/2²⁰ for
acceptance without recovery of the original registered execution. That
includes false acceptance. This is a conditional experiment bound. It
does not imply a computational work factor. Each primitive budget
concerns the reduction for the producer under analysis. A query cap
alone puts no limit on local computation and cannot justify these
budgets for all producers. See the
[efficiency argument](paper/decisions/DR-044-registered-history.md#basic-efficiency)
for the expected calls, retries, requests and the implementation boundary.

### W24 direct-assignment compression

The 512-row Small proof joins one coordinator run, one UTXO run and one
interleaving run under DR-034. [The original checkpoint bound](paper/decisions/DR-034-direct-fresh-compression.md#security)
takes an application coupling as a premise. [AkitaSmall.factored_ten](formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean)
instead constructs the extractor for a decoded kind-17 application with
typed clear opening messages. It uses [Akita Theorem 10.45](https://eprint.iacr.asia/2026/1983.pdf#page=100).
Its conclusions apply to the original commitment and the statement selected
by the first page.

The experiment fixes the registry and the prover before drawing a uniform
flat setup, an independent prover tape and an ideal challenge table. The
prover can inspect the setup, query adaptively and choose any registered
statement. For [the compact application](formal/akita296/W24CompactSecurity.lean),
the registry supplies three well-formed claims, the application relations,
public inputs, valid memory plans and the Small layout. Lean derives the
compact profile from their dimensions and the presence of uncovered lanes.
[The fixture](formal/akita296/W24ProfileFixture.lean) checks the measured
dimensions and where the first uncovered lanes occur. Matching individual
matrix entries, the public parameters and the intended application remains
a registration obligation.

The following bounds concern the concrete reductions of that prover.

| Premise | Required bound |
|---|---|
| [W24 MSIS](formal/akita296/W24Budget.lean) | Each of the 39 stopped solvers succeeds with probability at most 2⁻¹⁸ on its uniform matrix at its own cost limit. |
| [W24 application games](formal/akita296/W24CompactExecution.lean) | Each of three reported preimage collisions (lane, state and chain) and the closing inconsistent Nebula round has probability at most 2⁻¹³ for the stopped reporter. |

The matrix bounds total 39/2¹⁸. The four games cost at most 128/2¹⁸.
Checkpoint extraction costs at most 2⁻¹⁷, the request limit 2⁻¹⁴ and finite
sampling 2⁻¹⁶. The sum is 189/2¹⁸. This bounds **joint** acceptance
and failed recovery, hence also acceptance of a false claim. It does not
bound failure conditioned on acceptance.

The query theorem permits at most 2²¹ challenge queries and uses a retry
limit of 2⁴⁷. [The work corollary](formal/akita296/W24Work.lean) uses a
worst-case ledger below 2¹⁰, hence at most 1,023 queries. Its sampler caps
raw requests at 1,561,321,841,059,734,218,604,544. The ledger enforces query
charges. Preparation, retained input, advice, local work and the cost per
sampler or solver action are supplied prices. A physical work claim needs
bounds for those entries, including the cost of generating advice. No
universal hardness claim for arbitrary programs with those prices follows.

[Successful bounded setup expansion](formal/akita296/W24SetupLaw.lean)
has exactly the flat distribution under independent uniform page words.
This says nothing about the distribution of one fixed SHAKE256 output.

[AkitaSmall.sealed_ten](formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean)
fixes one setup throughout the experiment. It assumes the same numerical
limits for the 39 solvers and four packet games **on this setup**. Each
solver sees its actual [matrix view](formal/akita296/W24FixedSolver.lean)
with all other coordinates drawn from the same fixed vector. Averaging
these games gives the uniform games. The converse inference for an
individual seed requires independent evidence. A previously computed
kernel encoded in the program is a reason to account for preparation
and advice.

[The sealed check](formal/akita296/W24SealedSubmission.lean) reads the
kind-17 application and calls the Lean Akita verifier on its attached
opening. It requires the original pages to carry the replayed commitments,
rows, responses and challenges. From those field correspondences Lean
derives the root statement, all six fold checks, the 493 work checks,
the terminal norm check and the link to the original application.
[Missed recovery](formal/akita296/W24SealedRecovery.lean) means acceptance
without extracting an opening of the submitted commitment that satisfies
the compact rows and all three execution relations.

[AkitaSmall.ideal_ten](formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean)
uses a single adaptive prover for the Small proof bytes and the public pages.
Its challenge address contains every page up through the current request.
The first 75 replies are field inputs. For the remaining 493 replies Lean
[places the bytes](formal/akita296/W24TimelineSponge.lean) at 987 squeeze
positions and [checks the submitted fields](formal/akita296/W24OracleVerifier.lean)
against the successful execution of the Lean verifier. The proof couples
the independent uniform replies to the ideal Akita extractor, preserving
the original queries, including repeats. The attacker's output may depend
on all its answers. The registry fixes a schedule and a session function
for each statement before the run.

[AkitaSmall.short_ten](formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean)
takes just a registered entry and the original Small kind-17 proof.
[The verifier](formal/akita296/W24ShortVerifier.lean) reconstructs the
pages in order. It uses 568 challenge calls and two terminal digest calls
on a parsed packet. The prover can interleave both types of query within
a combined limit of 65,535. The registry, schedule and session function
are fixed in advance. The challenge oracle and the 256-bit terminal
digest oracle are independent.

Following [Akita Lemma 10.47](https://eprint.iacr.asia/2026/1983.pdf#page=103),
[the reduction](formal/akita296/W24ShortReads.lean) recovers the hidden
terminal inputs from earlier digest queries. It charges [collisions and
guesses](formal/akita296/W24RecordedLaw.lean) at most 2⁻²⁰⁰, including
the verifier's queries. The [original attack](formal/akita296/W24ShortMarginal.lean)
has exactly the same false-acceptance probability in the simulation.
Under the 39 matrix and four application bounds for these reductions,
the joint probability of acceptance and missed recovery is at most
2⁻²⁰⁰ + 189/2¹⁸, below 2⁻¹⁰. The reductions use the same stopped sampler
cap as the disclosed-input experiment below. [The SHA3-256
equivalence](formal/akita296/W24ShortDigestSHA.lean) checks verifier
behavior given the corresponding digest replies. It gives no security
bound for replacing the random table by SHA3-256.

[AkitaSmall.envelope_ten](formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean)
removes the supplied pages in the [DR-041 experiment](paper/decisions/DR-041-w24-terminal-inputs.md).
The Small prover supplies a registered entry, the kind-17 body and 4,672
bytes containing the two terminal hash inputs. The verifier checks both
inputs against the final replay. Lean proves that it can construct each
challenge address before it reads the answer. The reductions in the
fixed-setup assumptions include the verifier. This disclosed-input prover
has at most 1,023 queries. The common [stopped sampler](formal/akita296/W24OracleExtension.lean)
allows 66,103 queries after compilation and caps requests at
4,219,544,172,187,962,375,958,298,624. The bound counts the
sampler's requests at declared prices. It gives no measured running time.
The Rust kind-17 decoder continues to expect the original proof alone.

[The setup certificate](formal/akita296/certificate/outer/PinnedW24.lean)
instantiates the setup and its registered payload. The probability theorem
uses independent random tables. A physical cost bound must include the
cost of simulating these tables, including the auxiliary tape used in
[the coupling](formal/akita296/W24OracleProgram.lean) and the concrete replay
used to build the challenge addresses. A transfer of the probability bound
to the deployed hash functions remains open.

For a byte submission the [challenge key](formal/akita296/W24OpeningJob.lean)
includes the page prefix. Each of its 493 Akita stages binds the work
nonce and carries up to three [inputs to the native duplex](formal/akita296/W24DuplexRequests.lean).
An auxiliary replay with SHA3-256 and the concrete sponge computes these
inputs from the proof and public data before the ideal query. Each input
records the 25 Keccak lanes and the cursor before a squeeze. The
[timeline](formal/akita296/W24TimelineRecording.lean) assigns the work
squeeze and one or two draws to that stage. No extra bytes cross the wire.

[AddressBinding.encode_eq_iff](formal/akita296/W24AddressBinding.lean)
characterizes equality by stage, the pages after masking the two terminal
inputs, and the digest tags that are live by that stage. Equal keys bind
all earlier keys. The 568 challenge keys and both digest calls are distinct
in each accepted verifier trace. The query-list proof allows a permutation.

The numerical theorem samples independent values at distinct keys **including
these inputs**. Removing them or using only a finite sponge state can identify
keys that this model separates. The fixed verifier instead computes its
replies deterministically. Its [agreement proof](formal/akita296/W24DuplexJob.lean)
covers shared queries across all submissions under one registration. It
gives no randomness or indistinguishability guarantee.

[AkitaSmall.linked_packet_ten](formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean)
extends the two-oracle argument to the [five-piece kind-17 verifier](formal/akita296/W24LinkedVerifier.lean).
It uses one commitment and one Akita proof. The [recovered
witnesses](formal/akita296/W24LinkedRecovery.lean) must give the registered
coordinator and UTXO midpoints and verify both linked executions and
interleaving. Each of the 39 fixed-setup solvers and four application
games must satisfy the same bounds for the five-piece reductions. This
gives the same joint error bound of 2⁻²⁰⁰ + 189/2¹⁸. The [query
trace](formal/akita296/W24LinkedCalls.lean) includes all prover calls
and both verifier passes. [Positive support](formal/akita296/W24LinkedSupport.lean)
means that any accepted reading can occur in the ideal experiment.
It requires a reading that already passes the equations.

[AkitaSmall.linked_ten](formal/ProtogaLattice/Claims/Compression/AkitaSmall.lean)
uses a typed W24 opening and the fixed-setup bounds for the corresponding
five-piece reductions. The first batch draws γ and β together, with no
intervening message. Its error accounts for the bad β set for each γ.
The [recovered history](formal/akita296/W24PieceHistory.lean) links each
WASM pair at the midpoint and checks the carries. The [Medium registration](formal/akita296/W24PieceProfileFixture.lean)
requires matching circuits and inputs. This claim covers five fresh pieces
in a single proof. The general kind-15 history protocol remains open.

### Arbitrary digest inputs

[AkitaBytes](formal/ProtogaLattice/Claims/Compression/AkitaBytes.lean)
lets the prover query **any byte string** on the same ideal digest oracle
used by the verifier. It samples one 256-bit reply on first use and reuses
it for repeats. This oracle is independent of the full-prefix challenge
table. The prover can choose a packet or bundle after seeing its answers.

[The encoding proof](formal/akita296/W24ByteEncoding.lean) identifies the
terminal inputs by their lengths, 544 and 4,128 bytes, and checks that
decoding and re-encoding reproduce the entire input. Malformed inputs
remain legal oracle queries. [The simulation](formal/akita296/W24ByteLaw.lean)
answers all other inputs by their complete byte strings. The reply stays
fixed across private replays even when the order of distinct queries changes. The original ledger pays for all calls, even
repeated or malformed ones. The [expectation equality](formal/akita296/W24ByteProducer.lean)
holds for any score on the verifier output. This change adds no error.

| Claim | Charged prover work plus verifier calls | Bound on accepting a false claim |
|---|---:|---|
| [Small](formal/akita296/W24ByteShort.lean) | ≤ 66,105 | 2⁻²⁰⁰ + 189/2¹⁸ |
| [Linked](formal/akita296/W24ByteLinked.lean) | ≤ 66,105 | 2⁻²⁰⁰ + 189/2¹⁸ |
| [Measured Small history](formal/akita296/W24ByteHistorySmall.lean) | ≤ 5,583 | 2⁻²⁰⁰ + 465/2²⁰ |

Each row requires the corresponding fixed-setup kernel and application
bounds for the **compiled** prover. [W24Certificate.uniqueSetup](formal/akita296/certificate/outer/PinnedW24.lean)
establishes that exactly one setup satisfies the pin. A successful parse
adds 570 calls per packet. The table includes the prover ledger and all verifier calls.
The pricing model still needs costs for processing input bytes, running
the cache and computing verifier equations. The simulation does not
establish that SHA3-256 behaves as a random oracle or that the deployed
sponge realizes the full-prefix challenge table.

### Starstream create

[AkitaCreate.create_small_ten, create_linked_ten and create_history_ten](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
apply the respective byte experiments above to a create with no inputs,
one output at UTXO 0 and one coordinator at Coord(1). Each theorem requires
the pinned setup and the same MSIS, lane, state, chain and closing-round
bounds as the underlying proof or history. The order of quantifiers matters.
The ledger fixes a [create statement](formal/akita296/W24CreateTypes.lean)
and the registered program, starting state and public claims for every
entry. The prover may select the entry adaptively.

The [failure event](formal/akita296/W24CreateEvents.lean) requires the
original proof bytes to pass replay and the [transaction check](formal/akita296/W24CreateVerifier.lean)
to pass for that entry. Both WASM runs must finish. The interleaving must
start in the prescribed state and finish with the coordinator in control.
The check reads the four-word communication roots from the two WASM final
states and [recomputes the width-12 Poseidon2 commitment](formal/akita296/W24CreateCommitment.lean)
to the entry call, output, methods and roots. It compares that value with
the final interleaving IO. The prover supplies no separate root or expected
digest for this comparison.

[OpenedCreate](formal/akita296/W24CreateOpening.lean) requires the very
tables returned by Akita recovery to supply the three runs. The endpoints,
timestamps and memory roots belong to [those executions](formal/akita296/W24CreateEndpoints.lean).
[The reduction](formal/akita296/W24CreateRecovery.lean) bounds false
acceptance by acceptance with missed create recovery, then by the original
opening failure. There is no extra probability term and no assumption of
an Akita extractor. The bounds are joint probabilities over the ideal
experiment. They do not describe the conditional probability of failure
given an accepted proof.

The [column checks and tx0 regression](formal/scripts/W24_PROFILE.md)
test the pinned layouts and commitment. The ledger still has to identify
the intended program, load the right circuits and authenticate its inputs.
This result covers the registered application relations. It does not prove
the WASM compiler correct, establish equivalence of all native parses or
justify replacing the ideal oracles by the deployed hashes. The work
bound counts verifier queries. It excludes local transaction hashing and
other verifier arithmetic.

### Submitted Small create

[AkitaCreate.submitted_ten](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
starts with one ledger and an adaptive prover returning a single byte
string. It covers a pinned subset of Starstream’s submitted proof format for a
Small `create`. [The decoder](formal/akita296/W24CreateEnvelope.lean)
checks the contract, literal call name, field arguments, output methods,
two ordered program headers, method registry and three run claims. It
requires the five-field joint format, no standalone proofs and no
trailing bytes. [The run checks](formal/akita296/W24CreateClaims.lean)
bind the starts, lengths, carries, final states and their digests.

[Registration](formal/akita296/W24CreateRegistry.lean) fixes the circuits,
Small dimensions, CompactV2 keys, seed, schedule and session function.
The ledger supplies authenticated initial states, program identities and
the create statement. It must resolve each header to the intended program
and each statement to the intended contract. The prover may choose every
final state and the four input words per run after its queries. The other
four public words per run bind the key and both digests. The finite
[entry type](formal/akita296/W24CreateEntry.lean) covers all checked claims
of the required widths. Its fallback can only be used with the empty
proof, which [the verifier rejects](formal/akita296/W24CreateRoute.lean).

[Wire.event_iff and Wire.queries](formal/akita296/W24CreateExperiment.lean)
identify the original submission and preserve every prover query and
charge. The verifier makes 570 calls exactly when the envelope, run,
joint decoding and transaction checks pass. The same pinned setup,
independent ideal tables and 39 MSIS and four application bounds as
`create_small_ten` give the joint failure bound 2⁻²⁰⁰ + 189/2¹⁸.

[The native session](formal/akita296/W24CreateSession.lean) derives
the public words and Poseidon2 transcript from the ledger, checked
entry and compact argument. `transcript_eq` proves that the opening
suffix cannot affect the draws or session. For a registration using
`bindSession`, [`openingVerdict_iff`](formal/akita296/W24CreateReplay.lean)
identifies the ledger checks, original compact proof and Akita verifier
at those draws with the concrete Keccak duplex and SHA3-256. The
[live regression](formal/scripts/W24_PROFILE.md#submitted-small-create)
checks this replay, including a second submission with rebound roots.

[The complete Small verifier](formal/akita296/W24CreateMatrixRows.lean)
adds both Fresh terminal equations and the scalar equation to this
opening replay. For every registration and submission,
`Native.verify_matrices_iff` proves that the check with the registration’s
actual sparse cells agrees with `Native.Accepts`. The [public terms](formal/akita296/W24CreatePublicValue.lean)
use the eight state words and the constant column. [Private cells](formal/akita296/W24CreatePrivateCells.lean)
use the direct packed locations. Repeated entries add. Lean
[proves the known lane contribution is zero](formal/akita296/W24CreateLaneZero.lean).

The regression uses [evaluations reconstructed from exported matrices](formal/scripts/W24_PROFILE.md#recompute-the-matrix-evaluations).
Those data and the optimized evaluator are external checks. They do
not establish that the deployed circuit generator always implements
the registered Lean matrices. The numerical theorem uses independent
ideal tables. Its transfer to fixed hash functions and the physical
costs remain open.

### Standalone W24 opening

[AkitaCreate.standalone_ten and pinned_opening_ten](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
specialize [Akita Theorem 10.46](https://eprint.iacr.asia/2026/1983.pdf#page=102)
to one root commitment, one evaluation and unit weight. The public
[format](formal/akita296/W24OpeningEngine.lean) interprets a finite message
type. Its verifier checks the registered six tiers and terminal equations.
The 75 prior positions keep the same prefix indexing as the application.
The claim is fixed at the input to the first root fold, before its challenge.
[Failed](formal/akita296/W24OpeningWitness.lean) means that verification
accepted and the extractor failed to return a valid weak opening. The
certified decommitment must open that commitment and evaluate to the original
value at the original 24 coordinates. The standalone game assumes no
application soundness or witness.

For a finite, nonempty uniform seed type and an adaptive classical prover with
at most Q ≤ 2²¹ queries on every tape, [the reduction](formal/akita296/W24OpeningTheorem.lean)
uses the following hypotheses and bounds.

| Setup game | Premise on the stopped solvers | Joint acceptance and recovery failure |
|---|---|---|
| Independent uniform expansion pages | Each of 39 ordinary MSIS solver probabilities ≤ 2⁻¹⁸ | ≤ 61/2¹⁸ + 2⁻²⁹¹⁷ |
| One specified coefficient vector | Sum of the 39 solver probabilities on its views ≤ 39/2¹⁸ | ≤ 61/2¹⁸ |

[SetupCoverage](formal/akita296/W24SetupCoverage.lean) checks all 39
occurrences, representing 24 distinct parameter tuples and 23 shapes. The
matrices share prefixes of a 2²⁰-coefficient vector. Each view uses its own
specified kernel norm and bound. The [setup law](formal/akita296/W24SetupExpansion.lean)
counts even a single short page as setup failure. Conditioned on success,
the expansion is uniform. [ordinary_sum and fixed_sum](formal/akita296/W24OpeningReduction.lean)
identify the exact solver sums by the index of the reported kernel.
Averaging over successful expansions recovers the ordinary games. That
identity gives no individual bound for the registered expansion.

[The extractor](formal/akita296/W24OpeningProbability.lean) uses a 2⁴⁷ retry
limit. Its expected calls are at most K + (Q + 1)(K − 1) with K = 226,492,858,368.
The expected request bound R multiplies this by 129(Q + 568) + 2. The
[stopped solver](formal/akita296/W24OpeningLimit.lean) allows 2¹⁴R requests.
Its declared charge is `setup + 1 + cap × (request price + 1) + output + 1`.
[The MSIS solver](formal/akita296/W24ReportSolver.lean) adds the embedding
and reporting prices and two dispatch steps for its occurrence. At Q = 2²¹
the [sampler](formal/akita296/W24SamplerCost.lean) uses fewer than 2¹²¹ raw
bits, 2¹¹⁰ cached payload bits and 2²⁰² charged sampler operations.

### Registered W24 create

[AkitaCreate.registered_knowledge](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
and [W24Certificate.knowledge](formal/akita296/certificate/outer/PinnedW24.lean)
give **one unique setup** with [coverage, standalone knowledge and both
application reductions](formal/akita296/W24RegisteredKnowledge.lean).
[AkitaCreate.application_small_ten and application_medium_ten](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
specialize [Akita Theorem 10.45](https://eprint.iacr.asia/2026/1983.pdf#page=100)
to one adaptive producer choosing the entire CBOR submission for the pinned
`authorized_amount.create()` transaction. Each profile is a separate game.
One proof covers the coordinator, UTXO and interleaving together.

The [ledger constants](formal/akita296/W24CreateLedgers.lean) fix the transaction,
contract, program headers, methods, keys and starts. [The schedule](formal/akita296/W24RegisteredSchedule.lean)
fixes the descriptor, root group and plan. Each application theorem takes
two [checked compiler packages](formal/akita296/W24CircuitEvidenceRegistration.lean),
one WASM template reused for both runs and one interleaving template.
The inputs are the initial memory images, sparse application cells and setup
seed. The registration checks constrain cell access, the uncovered lane,
the initial memory root and the assembled public key. Lean proves the
[memory sizes](formal/akita296/W24CircuitEvidenceSizing.lean), derives the
[42 carry words](formal/akita296/W24DeployedStart.lean), checks the three
starts and installs the native session. Authentication of the compiler
outputs and their correspondence to the intended WASM programs remain
ledger obligations. The [external regeneration](formal/scripts/W24_PROFILE.md#capture-the-original-static-circuits)
checks actual files. Lean quantifies over packages satisfying those checks
on cells, lanes, roots and keys.

The [Small](formal/akita296/W24OriginalSmall.lean) and
[Medium](formal/akita296/W24OriginalMedium.lean) failure events refer to the
original prover submission. Successful extraction uses **one weak opening**
for both the [submitted 24-coordinate evaluation](formal/akita296/W24OpeningPacket.lean)
and the authenticated execution witnesses. Medium also requires common
midpoints for both WASM pairs. No second extraction is charged.

For the independent challenge and terminal digest tables described above,
the probability of accepting a false create is at most the probability of
acceptance with missed recovery. Lean bounds the latter by

`2⁻²⁰⁰ + 22/2¹⁸ + MSIS family success + collision success + segment success`.

The three stopped primitive searches use the same setup, adapted producer
and prices as recovery. Bounds of **39/2¹⁸, 2⁻¹³ and 2⁻¹³**, respectively,
give **125/2¹⁸ + 2⁻²⁰⁰ < 2⁻¹⁰**. See the [joint family](#joint-msis-bound)
and [Medium](#linked-medium-create) sections for their exact events.
Attack estimates alone establish none of these three inequalities.

The [producer ledger](formal/akita296/W24OracleExtension.lean) permits
65,535 charges on every branch for a single submission. The registered
work-price sum is 6,856. [registeredQueryRoom](formal/tests/Compression/AkitaCreate.lean)
checks room for nine times that sum plus 75 application draws and two digest
queries. This is a budget check. It gives no upper bound on the random
number of trials until a work nonce passes. Verification adds 568 challenge
and two digest calls on the checked route, for at most 66,105 total charges.
The challenge-only reduction takes Q = 66,103.

[ReplayCost](formal/akita296/W24CreateReplayCost.lean) and the
[two resource theorems](formal/akita296/W24ApplicationResources.lean)
give the following bounds. The checkpoint, retry and cap losses are
included in 22/2¹⁸.

| Model quantity | Upper bound |
|---|---:|
| Expected prover executions | 29,944,620,804,767,176 |
| Expected challenge slot requests with repeats | 257,540,537,853,269,187,985,736 |
| Stopped challenge slot requests on every path | 4,219,544,172,187,962,375,958,298,624 |
| Probability of exceeding this cap | 2⁻¹⁴ |
| Expected fresh auxiliary draws in Small, counting the two values of a resolved slot separately | 3,958,918,427,356,658,804,608 |
| Expected fresh auxiliary draws in Medium | 1,979,489,158,299,134,169,480 |

[Sampling on first read](formal/akita296/W24AuxiliarySampling.lean) preserves
the joint law of the original transcript and extractor output. The
[finite challenge sampler](formal/akita296/W24SamplerCost.lean) uses fewer
than 2¹¹² raw bits, 2¹⁰¹ cached payload bits and 2¹⁸⁴ sampler units.
[The unit count](formal/akita296/W24SamplerCostLaw.lean) covers requests,
raw bits drawn, retained slot bits, key comparisons, limb tests and filter
tests. It prices one key comparison as one operation. Address construction,
key storage, auxiliary calls, prover continuations and verifier computations
need their own prices. [The declared fees](formal/akita296/W24ReportFinite.lean)
must cover this work for a physical interpretation. The ledger constrains
query counts and supplied charges. A fee alone cannot establish the
complexity of an arbitrary Lean function. [The implementation argument](formal/akita296/README.md#why-the-reduction-can-be-implemented-efficiently)
explains how to avoid enumerating tapes or tables. Concrete operation prices,
preprocessing, retained advice costs and work versus success are deferred
to Milestone 2.

Here **ten bits** means joint failure probability below 2⁻¹⁰ for the
specified bounded producer and primitive games. It gives no unconditional
work factor or guarantee conditional on a prover having succeeded.

[The fixed experiment](formal/akita296/W24NativeExperiment.lean) uses one
registration-wide challenge function and SHA3-256, even when the producer
chooses its submission after seeing replies. For every seed, `fixed_event`
relates the matrix verifier on that exact submission to the corresponding
game event. `fixed_queries` proves the extra query count, and
`fixedSuccess_eq` averages over the producer tape only. The ideal
probability bound above samples the oracle tables as well. Relating these
probabilities for deployed hash functions is an open obligation.

### Measured Small create

[AkitaCreate.measured_ten](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
uses the submitted proof and pins the session to the native transcript.
The two WASM runs must have the Small memory geometry. The third must
have the interleaving geometry. The ledger and circuit registration
obligations above still apply. The prover and verifier use independent
ideal challenge and terminal digest tables shared across calls.

The proof assumes a bound on each of the following stopped reductions
for the given prover, fixed setup and supplied prices.

| Output | Success condition | Bound |
|---|---|---|
| [One vector per MSIS game](formal/akita296/W24HistoryKernel.lean) | The vector is a nonzero short kernel for that registered matrix. | 2⁻¹⁸ for each of 39 games |
| [One Poseidon2 pair](formal/akita296/W24PoseidonPair.lean) | Distinct inputs agree under the same tagged compact hash or the same Nebula digest on padded chunks. | 2⁻¹³ jointly across lane, state and chain |
| [Up to three segment inputs](formal/akita296/W24CreateTargets.lean) | The challenge recomputed from at least one input hides an unbalanced memory multiset with valid rows and matching products. | 2⁻¹³ jointly across the three runs |

The last game outputs only geometry, opening timestamp and records.
[The target](formal/akita296/W24MemoryTarget.lean) recomputes the plan
digest, all three chains and the three Poseidon2 challenge words.
For **each fixed input**, `Round.Target.density` bounds the fraction
of uniform challenge triples satisfying this relation by 2⁻¹⁵⁰.
The fixed function and the ability to choose the input adaptively
require the separate bound above. Collision resistance alone does
not imply it.

[The stopped programs](formal/akita296/W24CreateCost.lean) include
recovery and output preparation. The [collision search](formal/akita296/W24PoseidonSearch.lean)
pays for each comparison it performs. The [ordered chain pair lists](formal/akita296/W24CreateChainCount.lean)
have at most 8² + 8² + 36² = 1,424 entries in total. The final search
inspects at most nine candidates. The segment program pays to copy
one optional input per lane and deliver the three outputs. The fees
must cover each indicated operation, including hashing and allocation.
They are parameters of the cost model. The proof gives no conversion
to CPU time.

[The loss calculation](formal/akita296/W24CreateLoss.lean) charges the
three collision sources once. In units of 2⁻¹⁸, the budget is 39 for
MSIS, 32 for collisions, 32 for memory, 2 for checkpoint extraction,
16 for the query cap and 4 for finite sampling. Including digest
collisions and guesses, the probability of acceptance with missed
recovery is at most **125/2¹⁸ + 2⁻²⁰⁰**, below 2⁻¹⁰. False acceptance
is a subset of this event. The guarantee is for one Small create under
the stated assumptions.

[The native acceptance relation](formal/akita296/W24CreateNativeChecks.lean)
includes the two Fresh terminal equations, weighted scalar equation
and concrete Akita opening. For every submission,
[`Native.falseCreate_iff`](formal/akita296/W24CreatePlayback.lean)
identifies this false-create event with the short verifier's event
under one fixed challenge function for the registration and SHA3-256.
[The header proof](formal/akita296/W24CreateHeaderNative.lean) uses classical
choice to extend consistent replies on reachable prefixes to a total
function. This proves existence. The executable checker runs the native
transcript directly. The numerical theorem still samples random tables.

### Joint MSIS bound

[AkitaCreate.family_ten](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
uses the same measured Small registration, without assigning an equal
probability budget to every matrix. [W24Certificate.measuredPin](formal/akita296/certificate/outer/PinnedW24.lean)
proves that exactly one setup passes the seed
and payload checks. On that setup the theorem applies to every registered
Small create and every eligible adaptive prover under the three bounds below.

The [experiment](formal/akita296/W24CreateRawExperiment.lean) draws the
prover tape, a full-prefix challenge table and independent 256-bit answers
for the digest inputs. For each fixed tape and challenge table, the
digest domain contains every byte string that any possible sequence
of replies could cause either party to query. Sampling that finite
table has the same effect as answering new inputs on demand. The
prover chooses the original CBOR submission. Success means that it
passes and no [registered execution of the create](formal/akita296/W24CreateRoute.lean)
exists for the submitted claims.

[The reduction](formal/akita296/W24CreateCertified.lean) bounds that
probability by acceptance with missed recovery. Before imposing any
primitive bounds, the latter is at most

> 2⁻²⁰⁰ + 22/2¹⁸ + Pr[MSIS] + Pr[collision] + Pr[segment target].

The [MSIS event](formal/akita296/W24CreateKernelFamily.lean) is a single
stopped extraction output giving a nonzero short kernel for any one of
the 39 views. Its probability equals the sum of the individual solver
probabilities because each returned break has a single index. The
assumption is **at most 39/2¹⁸ jointly**. The collision and segment
target assumptions each remain **at most 2⁻¹³**. The result is
125/2¹⁸ + 2⁻²⁰⁰, strictly below 2⁻¹⁰.

[Charging different prices](formal/akita296/W24CreatePrices.lean) changes
the work limits and leaves all three probabilities unchanged. The
sampler cap is 4,219,544,172,187,962,375,958,298,624 requests. Each request
costs one step plus its declared charge. Setup, delivery, embedding,
reporting and postprocessing have separate charges. The assumptions must
be justified at those costs. The prover ledger bounds queries and declared
work including preparation and retained advice. The theorem supplies no
physical cost for executing an arbitrary prover function.

### Linked Medium create

[AkitaCreate.medium_ten](formal/ProtogaLattice/Claims/Compression/AkitaCreate.lean)
bounds false acceptance of **one submitted create** with a single Akita
opening. The coordinator and UTXO each run two pieces. Interleaving runs
one. The prover can query both ideal tables adaptively before choosing
the entire CBOR submission, including the final claims and both midpoints.

The ledger must authenticate the transaction, program identities and
initial states and supply a [registration](formal/akita296/W24MediumRegistration.lean)
with the [measured geometry](formal/akita296/W24MediumTargets.lean).
This includes the circuit and port interpretation, seed, CompactV2 keys,
the schedule and the three initial carries. The setup certificate
[W24Certificate.mediumPin](formal/akita296/certificate/outer/PinnedW24.lean)
discharges the Akita setup pin. The live test checks an instance against
the native wire data. The theorem still requires the registration and
its connection to the intended programs.

The [selector](formal/akita296/W24MediumSelection.lean) checks a version 1
piecewise envelope, two ordered Medium headers, three run claims and the
create commitment. The five input vectors and the joint kind-17 proof
come from the submitted bytes. The [transcript](formal/akita296/W24MediumRunWords.lean)
uses the same midpoint as the end of one piece and the start of the next.
[Successful recovery](formal/akita296/W24CreateEndpoints.lean) requires
one table opening for all five witnesses. Consecutive WASM pieces must
agree on the full intermediate state and carry. All three executions
must reach the submitted endpoints.

The [ideal experiment](formal/akita296/W24MediumExperiment.lean) has the
same independent tables and prover budget as the Small experiment.
Preprocessing, retained input, advice, queries and other declared work
sum to less than 65,536. The verifier adds exactly 570 queries on the
checked route and zero after early rejection. The same stopped sampler
cap and solver prices apply. [Medium.sound](formal/akita296/W24MediumCertified.lean)
requires the following three bounds at the stated reduction costs.

| Search at the pinned setup | Required success bound |
|---|---|
| [One reported kernel](formal/akita296/W24CreateKernelFamily.lean) across 39 MSIS views | 39/2¹⁸ |
| [One tagged Poseidon2 collision](formal/akita296/W24MediumSearch.lean) across lane, state and chain inputs | 2⁻¹³ |
| [One successful set of segment targets](formal/akita296/W24MediumTargets.lean) from the recovered table | 2⁻¹³ |

For the lane search, the cleared rows bound the iteration counters
before the verifier compares their field encodings. The
[chain count](formal/akita296/W24MediumChains.lean) is at most
12² + 12² + 36². Adding five lane and eight state pairs gives at most
1,597 tests. The [stopped search](formal/akita296/W24MediumCost.lean)
charges for constructing the candidates, each test and output.
There are at most [three segment targets](formal/akita296/W24MediumSegments.lean).
At 20,864 tuples, the [single independent draw](formal/akita296/W24MemoryTarget.lean)
bound uses 148 bits. It gives no adaptive estimate for Poseidon2.
The third assumption is a separate bound on that adaptive search.

[The loss calculation](formal/akita296/W24MediumLoss.lean) adds 22/2¹⁸
and a terminal digest error of at most 2⁻²⁰⁰ to the three bounds.
The total is **125/2¹⁸ + 2⁻²⁰⁰ < 2⁻¹⁰**. [Repricing](formal/akita296/W24MediumPrices.lean)
preserves success when the cost limits change with the prices. The
theorem does not certify the physical cost represented by each price.

[The live test](formal/scripts/W24_PROFILE.md#linked-medium-create)
replays the native opening and [three matrix equations](formal/akita296/W24MediumMatrixRows.lean)
on the 82,942-byte submission. It rejects a change to either midpoint
even with the original joint proof intact. [Native.falseCreate_iff](formal/akita296/W24MediumRecord.lean)
reproduces the verification event under one fixed function of the query
and registration, with SHA3-256 for terminal digests. The
[Medium header proof](formal/akita296/W24MediumHeaderNative.lean)
establishes consistency across submissions and uses classical choice on
the reachable prefixes. This identity leaves the probability transfer to
the fixed primitives open.

### Registered W24 histories

[AkitaHistory.small_history_ten](formal/ProtogaLattice/Claims/Compression/AkitaHistory.lean)
covers [DR-042](paper/decisions/DR-042-w24-history.md) with one to eight
kind-17 packets. The measured Small layout uses 3,508,900 columns per WASM
lane and 1,716,566 for interleaving. [The segment checks](formal/akita296/W24HistoryLength.lean)
require n ≤ 8 for the registered block lengths and caps. A separate theorem,
`history_ten`, allows n up to 64 only when the caller supplies a valid
registration for that length. The measured layout excludes 64 packets.

One adaptive prover selects a single registry entry for all n packets. All
three runs must have aligned memory from beginning to end. The registry
supplies checked claims, the compact layout, inputs and boundary digests.
The [ledger](formal/akita296/W24QueryLedger.lean) permits at most 1,023
prover queries across the two ideal oracles on each branch. The attacker
may allocate calls adaptively. Preprocessing, retained input, advice and
other work use supplied charges. With eight packets the separate limits
including verification are 5,567 challenge queries and 1,039 digest queries.

The setup is fixed. The hypotheses are bounds on the stopped reductions of
this prover for these particular parameters. The [kernel game](formal/akita296/W24HistoryKernel.lean)
tests a nonzero vector in the kernel of the actual matrix view. It checks
the inventory bound on the squared Euclidean norm or the infinity norm,
as selected by that instance. Averaging this probability over setups gives
the uniform challenge experiment. A hardness estimate for a random matrix
alone gives no such bound at the pinned key.

| Required bound | Events charged |
|---|---|
| 2⁻²³ each | 39 MSIS solvers for each of n projected packets |
| 2⁻¹⁹ each | One [compact lane collision game](formal/akita296/W24HistoryRows.lean) per step across its three lanes |
| 2⁻¹³ each | Three [joint games](formal/akita296/W24HistoryGlobal.lean) for a state collision, a canonical chain collision or a bad closing Nebula round |

[The loss calculation](formal/akita296/W24HistoryLoss.lean) adds three
2⁻²⁰ terms per step for checkpoint extraction, timeout and finite sampling.
Including MSIS and lane games gives 79/2²³ per step. The joint reporter
adds two 2⁻²⁰ terms for timeout and finite sampling. Including all three
joint games and one recording loss gives a bound of
`2⁻²⁰⁰ + n × 79/2²³ + 2/2²⁰ + 3/2¹³`.

| Registration | Maximum packets | Bound at that length |
|---|---:|---|
| Measured Small | 8 | 2⁻²⁰⁰ + 465/2²⁰ < 2⁻¹⁰ |
| Generic, if registered | 64 | 2⁻²⁰⁰ + 8144/2²³ < 2⁻¹⁰ |

This bounds the joint probability of acceptance and missed recovery,
hence also false acceptance. [HistoryCost.index](formal/akita296/W24HistoryCost.lean)
selects the smallest index in the [sampler schedule](formal/akita296/W24ReportEvent.lean)
that covers 2²⁰ times the expected request bound at Q = 1,023 + 568n.
The index sets the stopping limit. Q remains the actual challenge query
bound. The joint reporter reserves n times the per-packet allowance.

| Packets | Per-packet raw requests | Joint raw requests |
|---:|---:|---:|
| 1 | 210,739,470,162,628,722,673,909,760 | 210,739,470,162,628,722,673,909,760 |
| 8 | 2,093,548,973,739,879,191,834,394,624 | 16,748,391,789,919,033,534,675,156,992 |
| 64, if registered | 86,898,311,549,580,633,045,350,023,168 | 5,561,491,939,173,160,514,902,401,482,752 |

For a cap F the reporter costs at most
`setup + 1 + (request + 1) × F + output + 1` in the supplied units.
A matrix solver adds `embed + 1 + report + 1` for its instance. These
are conservative reduction limits. The experiment supplies no measured
cost for the continuations or for auxiliary oracle simulation, and makes
no claim that a particular machine realizes the supplied prices.
The [setup certificate](formal/akita296/certificate/outer/PinnedW24.lean)
checks the pin. The computational bounds and the ideal-oracle model
remain assumptions for deployment.

### Affine batch assumption

[DR-036](paper/decisions/DR-036-affine-batch.md) uses a fresh **outer**
Ajtai key. The inner v1 key and fold verifier stay pinned.
[MatrixMSIS](formal/ProtogaLattice/Proofs/Compression/Batch/MatrixGame.lean)
is the sole hardness premise of the [affine security bounds](formal/ProtogaLattice/Claims/Compression/History/Affine.lean).
It concerns deterministic circuits fixed before a single random draw.
M is uniform over 17 by 2¹⁹ matrices over F_q[X]/(X⁶⁴ + 1),
with q = 2⁶⁴ − 59. For each such circuit of size at most 2¹¹⁶,
assume that the probability of outputting a nonzero kernel vector
of coefficient norm at most 2²⁴ is at most 2⁻¹². The solver receives only M. No lattice
estimate establishes this numerical advantage assumption.

The [solver](formal/ProtogaLattice/Proofs/Compression/Batch/Memory.lean)
has initially empty write-once memory. An access at a computed address
reads its contents or installs the gate's constant word on the first
read. An address has [width](formal/ProtogaLattice/Proofs/Compression/Batch/Words.lean)
at most 2⁵². A word holds nine indices in 0,…,127. An access costs 2⁵³.
[Local.solver_space](formal/ProtogaLattice/Proofs/Compression/Batch/Space.lean)
bounds the number of occupied cells by 2⁶³. This bounds the number of
stored words in the abstract memory, with no estimate of the physical
cost of indexing by such long addresses.

The proof experiment uses an independent ideal public function with
nine uniform indices per address. The verifier adds one to each index.
[Build.local_law](formal/ProtogaLattice/Proofs/Compression/Batch/Compile.lean)
simulates any charged oracle solver by a finite mixture of deterministic
circuits of the same size. Independent defaults supply first reads.
Repeated addresses return the stored word. The equality holds for each M
and every score of the output. [MatrixMSIS.simulated](formal/ProtogaLattice/Proofs/Compression/Batch/MatrixGame.lean)
averages the deterministic hardness bound over these circuits. This
removes the oracle from the lattice assumption. Replacing the ideal
function or fresh setup in the protocol still needs a separate argument.

[Meter](formal/ProtogaLattice/Proofs/Compression/Batch/Meter.lean) counts
local gate units and oracle calls separately. Constants fixed before
the fresh draws, including advice about the inner key, are free.
Preprocessing against M or O must fit in the circuit on each tape.
A field addition or multiplication costs one local unit, a matrix
product 2³⁹ and a norm test 2³⁰. A query costs one call. The producer
gets no advice from the caller selecting the public header and length.
Every file's [projected body](formal/ProtogaLattice/Proofs/Compression/Batch/Packet.lean)
must be computable within the stated limits. Verification, packing
bits into lists and the caller's choice are unpriced.

The [simulation](formal/ProtogaLattice/Proofs/Compression/Batch/Circuit.lean)
uses n = local units + 2⁵³ × calls. It pays for the original circuit
and at most 2n per private copy. Reading a copy's responses costs
at most another 2⁵³. There are 2⁴² copies for n ≤ 2⁷² and 2³⁸ for
2⁷² < n ≤ 2⁷⁶. The [file loss](formal/ProtogaLattice/Proofs/Compression/Batch/WholeFile.lean)
counts n > 2⁷⁶ as a failure. These prices have no calibration to CPU
time or a specific hash implementation.

The reduction also pays for [reading tags](formal/ProtogaLattice/Proofs/Compression/Batch/WordCost.lean),
scanning the tables, testing kernels, recovering mask openings and
projecting application witnesses. [reduction_bound](formal/ProtogaLattice/Proofs/Compression/Batch/Reduction.lean)
and [Profile.extract_cost](formal/ProtogaLattice/Proofs/Compression/Batch/Delivery.lean)
prove the 2¹¹⁶ limit for each private replay tape on both schedules.
The circuit emits arrays. Reconstructing running openings and placing
their cells in the [ideal registered tables](formal/ProtogaLattice/Proofs/Compression/Batch/LinkedTables.lean)
are mathematical consequences with no execution-cost claim. The
[claims guide](formal/ProtogaLattice/Claims/README.md#affine-batch-experiment)
gives the probability bound, tape averages and reference cases.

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
  75 distinct Module-SIS parameter tuples across the six registered key30 schedules and their 24
  Pareto-dominating instances, cross-checked against all four pinned schedule files by
  `formal/scripts/kind15_profiles.lean`. Using `msis_cost.py`'s 60-digit formulas, all five L2
  instances score at least 173.57 bits in ADPS16 quantum core-SVP (175.43 bits at Lean's proved
  terminal comparison radius `61,877,599,001,600`), and all 70 L_inf instances score at least
  177.55 bits under the active-sublattice l2 bound (at least 107.86 bits ADPS16 quantum and
  144.47 bits MATZOV under the looser full-width l2 relaxation).
  For the separate kind-16 direct-fresh key30 schedules, widths 26 and 27 give 106.27
  ADPS16 quantum bits and 142.81 MATZOV bits under the full-width relaxation. These are
  single-matrix estimates. The protocol security claim also depends on reduction losses.
  The [checkpoint check](paper/checks/akita_checkpoint.py) counts 168 labeled uses
  and 69 distinct triples of degree, rows and columns. Different bounds can share a matrix
  shape. Summing the rounded ADPS16 classical rates once per tuple gives 190.21 bits
  under the active-sublattice model and 118.25 under the full-width relaxation.
  Summing once per labeled use gives 187.44 and 117.87. These are sensitivity checks
  on the attack models. They establish neither hardness nor the applicable multiplicity.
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
  The [kind-14 replay reduction](formal/ProtogaLattice/Claims/History/Extraction/Kind14.lean)
  derives `OneStage` from [`ReplayStages`](formal/ProtogaLattice/Proofs/History/Checkpoint/Recovery/Stage.lean).
  At each reached prefix a machine within the stated budget must emit the canonical opening
  from predecessor replay on the deployed oracle. Its loss is bounded by the sum of two rates
  on the same tapes. One counts checked submissions with zero recovery credit. The other
  counts reported collisions in the running accumulator digest. Both are charged before
  adding the terminal losses. Instantiating that machine and bounding those rates remain open.
  δstate and δsis are primitive success bounds at the computed reporter budgets.
  δacc bounds a reached accumulator collision of the same selected chain.
  The physical reader pays for the initial finite lookup and the conversion of a joint expected
  running time into a bound for each input, which can introduce a factor of 2^(256 + a(256))
  in transitions. To assess the 100-bit target, compose the primitive advantage bounds at the derived
  reporter costs, then lower-bound the attacker work required for a stated forgery probability. [Public history reduction](formal/ProtogaLattice/Claims/History/Extraction.lean)
- **Clear-file work at a stated success probability.** The [kind-14 work claims](formal/ProtogaLattice/Claims/History/ClearFile/Work.lean)
  use a sampled 32-byte seed. The [price](formal/ProtogaLattice/Proofs/IVC/Verifier/ClearFile/Price.lean)
  sums the finite control budget (including instruction tables), random tape bits and expected
  transitions at 256 input bits. Preprocessing before setup is free except for advice retained in
  the machine. For false acceptance with probability at least one half,
  [`permutation_price_half`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationPrice.lean)
  raises the output lower bound from 128,110 to 221,911 units for total machines with tabulated
  control. The 8,205,993,688 bits include the machine encoding of the entire submission.
  The bound gives no estimate of the cost of finding a false file or the Rust proof size. The zero-step control in `accepted_machine`,
  `accepted_on_every_seed` and `accepted_false_rate` checks admission, acceptance and an actual
  history for every seed.
- **Conditional replay on submitted bytes.** `seeded_submission_bound` requires a producer
  that agrees with the machine on each seed and tape under the deployed permutation.
  `mean_query_cutoff` charges the probability of exceeding the query cap. With the
  [coverage hypotheses](formal/ProtogaLattice/Proofs/IVC/Verifier/ClearFile/ReplayWork.lean)
  and retry ceiling δ below one, `conditional_false_file` gives that cutoff loss plus
  (state collision + reached accumulator collision + seeded kernel success) / (1 − δ).
  Only a false submission that returns no report counts toward the retry term.
  `table_work_floor` requires coverage at each relevant lower price and a total below
  the target probability. The three primitive bounds must hold for the selected producer.
  Its agreement on the original permutation supplies no cost bound on other replies.
- **Seven attempts per stage.** Under `HalfAttempts` and a producer trace of at most Q calls,
  `seven_attempt_bound` gives twice the sum of the three primitive rates. This requires
  a single-attempt rejection rate at most one half at every reached pending stage on false
  submissions. With cutoff Q per attempt, `reporter_query_caps` and `seven_query_caps`
  give at most 450Q forward calls for the reached accumulator and 450Q + 330 for each
  other reporter. These are oracle calls. The physical cost, adaptive producer, primitive
  rates and 100-bit comparison remain open. `fixed_retry_obstruction` rules out a batch
  loss below one for a fixed accepted pending row with a nonzero fresh commitment.
- **One proposal per attempt.** [The site calculation](formal/ProtogaLattice/Proofs/History/Checkpoint/Replay/SingleProposal.lean)
  uses the actual selected address on the pinned permutation. With at least 128 padding bits
  and at most q⁵/2 earlier queries, `repeated_challenge_ceiling` bounds the probability of
  repeating the decoded challenge by 2⁻¹²⁷. `reached_site_bound` takes the [site hypotheses](formal/ProtogaLattice/Proofs/IVC/Verifier/ClearFile/Sites.lean)
  and an upper bound on producer queries. At every reached pending checkpoint of a false
  submission, the checked trace must fit q⁵/2 and rejection, invalid recovery, the repeat
  allowance and the probability of exceeding the cutoff must sum to at most one half.
  This proposal schedule is an analysis choice. The theorem does not show that an attacker
  admits a producer meeting those conditions.
- **Average replay loss.** [The sampling claims](formal/ProtogaLattice/Claims/History/ClearFile/Sampling.lean)
  keep the starting permutation fixed. At a fresh address with h < q⁵ prior queries,
  `replacement_preserves_prefix` keeps every earlier reply and the other coordinates
  of the selected block for each available replacement. For any score in [0,1],
  `uniform_word_transfer` compares the bit sampler to a uniform five-word draw with
  error at most 2⁻ˢ + h/q⁵ for s padding bits. The comparison includes draws that
  would overwrite an earlier reply. Their mass is charged in h/q⁵. With 128 padding
  bits and h ≤ 2¹⁰⁹, `sampling_allowance` bounds 448 times this error by 2⁻¹¹⁹.
  [The checked trace](formal/ProtogaLattice/Proofs/IVC/Verifier/ClearFile/Prefix.lean)
  has at most w + 7dw + 69,615 queries after d batches with producer and attempt
  caps w. For w ≤ 2¹⁰⁰ and d ≤ 64, `reached_sampling_error` applies the allowance
  to opening credit at an accepted pending fold on every replay tape.
  [The hit test](formal/ProtogaLattice/Proofs/History/Checkpoint/Replay/UniformCredit.lean)
  requires a distinct decoded challenge and a validated opening from the actual continuation.
  Its probability under uniform replacement words still depends on the producer.
  [The average bound](formal/ProtogaLattice/Proofs/IVC/Verifier/ClearFile/Average.lean)
  charges the amount by which the batch rejection upper bound exceeds 1/128. It
  counts only prefixes reached through successful batches on capped false submissions.
  With seven attempts at each of 64 stages, `average_replay_bound` gives producer
  overflow plus 5/3 times the sum of average excess and the three reporter rates.
  `average_replay_work` requires a producer and priced reporters for every admitted
  machine priced at most w. The allowance for overflow plus 5/3 times average excess,
  together with 5/3 times the three hardness bounds, must fall strictly below the
  target probability. These assumptions remain open. The fixed permutation comparison
  supplies no random-oracle or adaptive extraction guarantee.
- **Replay cutoff.** [The growth proof](formal/ProtogaLattice/Proofs/History/Checkpoint/Replay/Growth.lean)
  counts forward permutation queries in the current search. Each pending batch runs
  the previous stage and starts another copy inside its first probe. The copy spends
  at least the smaller of the stage cost and the attempt cap. Let t be the original
  producer's pinned query count capped at w. After d consecutive pending batches,
  `pending_replay_cutoff` gives rejection probability one for the next seven attempts
  if 2ᵈt > w and the next pending row has a nonzero fresh commitment. For example,
  at w = 2¹⁰⁰ and d = 63 this happens when t > 2³⁷. This limits the modeled replay
  procedure. It establishes no lower bound on a different extractor or on proving.
- **Reusing physical replies.** [The cached batch](formal/ProtogaLattice/Proofs/History/Checkpoint/Replay/SharedProbe.lean)
  records the current stage's forward queries. It reuses an answer only from the
  same permutation run. For each starting permutation, `cached_batch` matches the
  checked transition on the same stage and tape with its logical cutoff raised by
  that stage's trace length. Each probe has at most L new queries. Repeated local
  computation and lookups still need a time and memory bound.
  [The cached history](formal/ProtogaLattice/Proofs/History/Checkpoint/Replay/CachedHistory.lean)
  starts with an accepted original and producer query bound S. On every tape of
  64 seven-attempt batches, `cached_history` preserves the original claim and uses
  at most S + 448L queries. If the run reaches a terminal result, that result is valid
  and reached for the original claim. It can still end with a pending fold.
  With one proposal per attempt, [`cached_history_loss`](formal/ProtogaLattice/Proofs/History/Checkpoint/Replay/CachedLoss.lean)
  bounds the probability of ending with a pending fold by 2/5 plus the weighted excess
  on the cached search's own prefixes. That excess still needs an estimate for the
  producer. `average_replay_work` applies to the uncached search.
- **Cached seeded reports.** [The seeded submission claims](formal/ProtogaLattice/Claims/History/ClearFile/Cached.lean)
  use one producer read per reporter. Assume `raw.QueryBound Q` across all replies
  and a cap of L new queries per attempt. Then `cached_program_calls` allows at most
  Q + 448L calls for the accumulator and kernel reporters and Q + 448L + 330 for the
  state reporter. Under the same producer bound, `cached_false_outcome` gives a pending
  fold or a winning report on the same tape for every false accepted file.
  The accumulator report carries the accepted bytes that started the replay.
  For any replay source matching the attacker on the deployed permutation,
  `cached_seeded_bound` charges producer overrun plus 5/3 times the sum of mean
  excess and the three report success rates. Mean excess averages over all seeds and
  tapes, counting zero outside capped false submissions. Report events can overlap.
  With an admitted implementation for each tape pair and enough budget B for an
  empty output, `cached_tape_cap` charges byte disagreement and the fraction of tape
  pairs priced above B. `cached_average_price` can replace that fraction by mean
  price divided by B + 1. Each price covers all seeds after both tapes are fixed.
  `cached_half_success_target` requires `Cached.Sources` through 2¹⁰⁰ − 1 and
  `Hard` for each test at its derived machine budget. If δ covers overrun plus
  5/3 times mean excess and T sums machine errors and hardness allowances, it
  requires 3δ + 5T < 3/2. The query counts alone supply none of these premises.
- **Reporter machines.** [The conditional work theorem](formal/ProtogaLattice/Proofs/IVC/Verifier/ClearFile/Machines.lean)
  fixes the attacker and replay tapes before averaging over seeds. For each fixed pair
  of tapes the reporter must compute its output for every seed within the quoted price.
  `reached_report` binds a reported accumulator collision to the original accepted header.
  The accumulator hardness premise tests a valid collision with an accepted header.
  `conditional_hundred_bit_floor` requires `SevenMachines` at 2¹⁰⁰ − 1 and three hardness
  bounds whose sum is below 1/4. Only under those hypotheses does the model give at least
  2¹⁰⁰ work at success probability 1/2. [Full-seed tables](formal/ProtogaLattice/Proofs/IVC/Verifier/ClearFile/TableLimit.lean)
  suffice to implement the reporters, but `lookup_hardness_limit` forces the kernel
  allowance at that price to be at least one. A useful proof needs cheaper machines.
- **The critical pair.** [The public-coin lane theorem](formal/ProtogaLattice/Claims/Security/Reductions/InteractiveFold.lean)
  `critical_pair_evidence` accepts any two distinct allowed final challenges with the
  same prefix and strategy, both passing the checks at a fold count below 64.
  It gives valid openings or a lower bound on the fraction of public paths exposing
  a short kernel vector. If the pair is invalid and acceptance reaches `v1BindThreshold 236`,
  `critical_pair_fallback` bounds the miss rate of the short-tape sampler by 2⁻¹²¹ + 2⁻¹²⁸.
  The public path experiment and its replay access are hypotheses. The arithmetic in
  `scaled_fold_threshold` supplies no Fiat–Shamir transfer.
- **One public-coin checkpoint.** [The checkpoint claims](formal/ProtogaLattice/Claims/Security/Reductions/FoldCheckpoint.lean)
  follow [Akita, Definition 10.16](https://eprint.iacr.asia/2026/1983.pdf#page=77).
  `checkpoint_from_transcripts` takes two checked transcripts with one seed, statement
  and prefix. The messages before the final opening must agree, the first path must
  belong to the public challenge space and the final challenges must be distinct
  members of the allowed set. It gives recovered predecessor evidence or a hit
  on a bad set for the interpolated candidate. `checkpoint_binding` compares two
  such certificates at the same seed and statement. Their strategies and prefixes
  may differ. Unequal candidates give a nonzero kernel within the chain norm limit.
  `checkpoint_witness` requires the candidate test and fewer than 64 prior folds.
  `checkpoint_failure` traces a failed test on an allowed path to one of the sets.
  The sizes in `checkpoint_field_sets`, `checkpoint_rounds` and `checkpoint_ring_sets`
  apply for any fixed candidate. Applying these as probabilities requires the
  corresponding conditional challenge laws. In particular, the hit alternative
  for a candidate chosen from the responses still requires an extraction argument.
  For uniform field and ring challenges, the proposed one-checkpoint schedule
  counts 236 field units and three ring units including binary extraction.
  `checkpoint_arithmetic` and `checkpoint_scale` evaluate the challenge-error term
  in [Theorem 10.17](https://eprint.iacr.asia/2026/1983.pdf#page=78). The probability
  of a bad auxiliary environment enters separately. Under the full checkpoint and
  conditional answer sampling hypotheses, the expected run allowance would be
  3Q + 7 for Q challenge queries. Lean checks this arithmetic. The finite-table
  experiment below has its own sampling procedure and costs. The seven-attempt search is a separate procedure.
- **Independent retries for one checkpoint.** [The finite retry experiment](formal/ProtogaLattice/Proofs/History/Checkpoint/Replay/CertificateRetry.lean)
  takes one deterministic draw function on a nonempty finite space. A draw returns
  a certificate for the same seed and statement or nothing. If the initial candidate
  fails, the search tries up to n fresh draws and stops at the first certificate.
  A different candidate supplies a kernel. With fewer than 64 prior folds,
  `checkpoint_retry_evidence` verifies any returned evidence. Over a uniform first
  draw and independent uniform retries, `checkpoint_retry_cost` gives at most one
  extra draw in expectation, counting zero when no retry starts.
  `checkpoint_retry_loss` bounds the joint probability of an initial certificate
  and no output by ε + 1/(n+1). It requires allowed paths and, for each fixed
  candidate, probability at most ε that a draw returns a certificate whose path
  hits that candidate's bad sets.
- **Ideal table for a fixed checkpoint.** [The finite-table claims](formal/ProtogaLattice/Claims/Security/Reductions/CheckpointTable.lean)
  use independent uniform words at finitely many addresses. Each word supplies
  uniform field vectors, a scalar and a ring challenge. Each address reconstructs
  its stage input from the other words. For a prover with at most Q queries and
  a verifier following the v1 schedule, `checkpoint_table_rate` bounds the
  fixed-candidate probability by (236 + 25Q)/q² + 2/5⁶⁴. Each certificate must
  record the required stage inputs and replies in that execution's query log.
  Repeated addresses count once. The prover may query them in any order.

  `checkpoint_table_extraction` starts from a source selecting a visited final
  address on success. Its transcript must pass the checks for the same fixed seed
  and statement on an allowed path. Two successes at the same address that differ
  only there must agree on the prefix and all messages before the opening. The
  verifier visits at most one final address. Under these hypotheses, the schedule
  and log conditions, and fresh independent tapes, the joint probability of
  selection and no evidence is at most

  (Q + 1)·(1/5⁶⁴ + 1/(m+1)) + (236 + 25Q)/q² + 2/5⁶⁴ + 1/(n+1).

  Each draw tries at most m replacements of the selected word. An invalid
  candidate triggers at most n new draws. `checkpoint_preserves` proves that a
  successful replacement keeps the selected address and every other reply while
  changing the decoded challenge. `checkpoint_table_evidence` verifies any returned
  predecessor openings or short kernel under the source conditions. With the
  same source, query and final-address bounds, `checkpoint_table_executions`
  charges at most 2(Q + 2) prover executions in expectation, including the original.
  This counts one execution per evaluation of the source. It omits the cost of
  evaluating that source and processing the transcripts.

- **Adaptive checkpoint selection.** [The adaptive claims](formal/ProtogaLattice/Claims/Security/Reductions/AdaptiveCheckpoint.lean)
  partition an independent finite table into disjoint rows of addresses. Each row
  identifies a predecessor statement at a fixed seed. The prover may query entries
  in any order. A successful verdict selects a row and a final address. The first
  search resamples the final address. The second can change the selected row's
  contents and holds every other row fixed. Each retry must select the original
  row to contribute a certificate.

  `adaptive_checkpoint_evidence` assumes checked transcripts on allowed paths
  and agreement on the prefix and messages before the opening for two successes
  that differ only at the selected final address. Returned evidence satisfies
  recovery for the statement identified by the original verdict. With at most Q
  prover queries, at most one verifier row and one final verifier address, and
  every success selecting a visited final address, `adaptive_checkpoint_executions`
  counts at most 3Q + 4 source evaluations on average, including the original run.

  `adaptive_checkpoint_loss` also requires the v1 verifier schedule and coverage
  of each selected transcript by its row's query log. With the two independent
  retry tapes, the joint probability of selection and no evidence is bounded by
  (236 + 25Q)/q² + 2/5⁶⁴ + (Q + 1)·(1/5⁶⁴ + 1/(m+1) + 1/(n+1)).
  If final addresses are reserved for extraction, `adaptive_checkpoint_separate`
  removes Q/5⁶⁴. By `adaptive_checkpoint_charge`, the resulting expression equals
  the earlier challenge charge plus (Q + 1)·(1/(m+1) + 1/(n+1)).
  `adaptive_checkpoint_scale` shows this bound exceeds one for Q = 8 and m = n = 7.
  For Q = 2¹⁰⁰ and m = n = 2¹²⁸ − 1 it lies between 2⁻²⁴ and 2⁻²³.

- **Ideal message verifier.** [The ideal checkpoint claims](formal/ProtogaLattice/Claims/Security/Reductions/IdealCheckpoint.lean)
  fix a seed and a family of predecessor statements. A prover decision tree queries
  pairs of statement indices and typed message prefixes, then proposes an index
  and a transcript. The final key contains every prover message through the fold
  polynomial. It excludes the opening. Earlier challenges are reconstructed from
  replies to earlier keys. The verifier derives the schedule, coverage and agreement
  required by the adaptive claims.

  For every reply function, `ideal_checkpoint_acceptance` identifies selection
  with the v1 public-coin checks on the reconstructed path. By
  `ideal_checkpoint_length` the verifier reads 33 keys. If recovery returns
  evidence, `ideal_checkpoint_original` gives acceptance and valid predecessor
  openings or a short nonzero kernel for the original statement.
  `ideal_checkpoint_support` proves that changing replies outside the finite
  set reachable by the tree and its verifier leaves the submission, acceptance
  and recovery result unchanged.

  For a finite index type, independent uniform words at each reachable address,
  independent retry tapes and at most Q prover queries, `ideal_checkpoint_loss`
  bounds joint acceptance and missing evidence by the separated expression above.
  `ideal_checkpoint_executions` bounds mean source evaluations by 3Q + 4.
  `ideal_checkpoint_queries` charges Q + 33 per evaluation for a mean allowance of
  (3Q + 4)(Q + 33). Computing the finite set and running the extractor have no
  physical cost bound here.

- **From a fold file to typed queries.** [The encoding claims](formal/ProtogaLattice/Claims/Security/Reductions/IdealEncoding.lean)
  fix the application and seed. For every decoded file, `ideal_encoding_proof`
  recovers the original proof from the interactive messages by retaining the
  eight transmitted coefficients per round and dropping the reconstructed linear
  term. The fold polynomial is zero by `ideal_encoding_zero`.
  `ideal_encoding_requests` gives the ordered transcript operations and byte
  counts of all 33 reads. `ideal_encoding_final` identifies the last address
  with the deployed checkpoint. If two files below 64 folds share that address,
  `ideal_encoding_shared` gives equal indices, fresh inputs and proofs. Either
  their running accumulators and typed final keys agree or the two different
  accumulators have the same digest.

  `ideal_encoding_path` recovers the deployed path. `ideal_encoding_programmed`
  also derives the path for any replacement byte oracle with the same digest
  function. `ideal_encoding_checked` sends an accepted fold claim to the
  public-coin checks. If a decision tree on the deployed answers submits that
  transcript at an index for its statement, `ideal_encoding_accepts` proves
  acceptance in the typed model.

  These equalities concern individual executions. The independent words and
  source evaluation bounds of the typed experiment apply only to its table.
- **One predecessor under a uniform permutation.** The
  [byte claims](formal/ProtogaLattice/Claims/Security/Reductions/ByteCheckpoint.lean)
  reconstruct the checked transcript from the submitted opening and the replies
  in that run. With a shared final checkpoint, equal earlier replies, distinct
  decoded final challenges and no running digest collision,
  `byte_checkpoint_endpoints` identifies both checked openings on the extracted
  line. The prover and verifier may use the same permutation.
  [`permutation_checkpoint_original`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationCheckpoint.lean)
  ties each output to the original verified submission for a fixed application
  and seed. The output can be valid running and fresh openings or evidence of
  a binding failure. Witness recovery still requires bounding the latter event.

  Assume the guarded mixed computation has bound N with N < q⁵. The original
  permutation is uniform and public through forward queries. The first replay
  uses m finite bit samples with the configured slack. If interpolation gives an
  invalid candidate, the outer search tries at most n fresh permutation and
  bit samples for the same statement.
  `permutation_checkpoint_stopped_loss` bounds joint acceptance and missing
  evidence by the first replay charge, the probability of a reached running
  digest collision and the mean allowance on invalid candidates. That allowance
  pays for timeout and an earlier challenge error for the candidate fixed before
  the fresh search. `permutation_checkpoint_identity` counts the reached pair
  program traces.

  [`permutation_read_fixed`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationFront.lean)
  bounds the earlier challenge error for every fixed statement and candidate.
  It counts the first visit to each selected input, even if the prover queried
  it before the verifier. It handles the first three challenges jointly and
  permits the last two folding challenges to share a permutation output.
  `permutation_read_loss` multiplies that allowance by the expected number
  of extra trials. `permutation_read_threshold` puts the allowance for one
  trial below 2⁻¹⁰⁰ exactly for N ≤ 1,137,438. N includes the guarded verifier
  and the direct and transcript calls of the prover.

  If any original execution accepts, `permutation_read_minimum` gives N ≥ 25
  from the sum-check queries alone. Then `permutation_read_seven` puts the
  first replay allowance at or above 25/8 for seven retries.
  `permutation_read_target` requires m + 1 > 25·2¹⁰⁰ for that allowance to
  fall below 2⁻¹⁰⁰. These are limits on the upper bound. Actual failure can be
  smaller.

  [`permutation_retry_loss`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationRetry.lean)
  gives a second first-replay estimate under the same hypotheses. Write
  d = 1 + 2⁻ˢ for s extra bits per draw and C = (N² + N)/(q⁴ − 1).
  The joint probability of acceptance and a missing pair is at most
  C + Nd/(m+1) + Nd²(1 + 2⁻¹⁷¹)q⁵/(5⁶⁴(q⁵ − N)). The first accepted
  replay ends the search even if its decoded challenge repeats.
  `permutation_retry_draws` bounds the mean number of replay draws by
  dN + mC, charging the full cutoff on traces that escape the capacity check.
  `permutation_retry_work` counts permutation calls across the reached pair
  programs. Neither bound gives a physical runtime or tape allocation.

  [`permutation_return_pool`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationReturn.lean)
  gives a different outer search. After a clean first pair, keep every
  answer preceding the first visit to the initial challenge input. A private
  trial draws a uniform permutation consistent with these answers and fresh
  retry bits. Stop at the first clean pair selecting that input and history.
  `permutation_return_original` ties each output to the original accepted
  statement. The output can be openings, a binding failure, or a digest
  collision whose first file has that statement.

  Under the same mixed query bound, `permutation_return_loss` adds n-trial
  timeout N/(n+1) and one prediction allowance to the first replay bound.
  `permutation_return_prediction` lets the prediction depend on the exposed
  input and history. Its allowance equals the earlier read bound less C,
  since the first replay already charged capacity escapes.
  `permutation_return_example` puts joint acceptance and missing evidence
  below 2⁻¹⁰⁰ for N = 2²⁰, m = n = 2¹⁴² and s = 16. The mean trace charge
  for the reached pair programs is below 2⁶² permutation calls.

  [`permutation_sampling_loss`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationSampling.lean)
  replaces the private completions with finite bit tapes under the same
  guarded mixed bound N < q⁵. Each fresh input gets k attempts to sample an
  unused block. A cache hit uses its saved reply. Exhausting the attempts
  counts as failure. With k = 4 and the example parameters above,
  `permutation_sampling_fee` bounds the additional loss by 2⁻¹⁵⁴ and
  `permutation_sampling_example` keeps the combined bound below 2⁻¹⁰⁰
  even after adding 2⁻¹⁰⁴. The original forward permutation remains uniform.

  [`permutation_work_mean`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationWork.lean)
  bounds four charges on that same experiment. Each reached pair pays a
  start charge. Every forward query counts, including cache hits and a
  query interrupted by packet exhaustion. A fresh private input with fuel
  costs one packet. Each inner probe costs one coin. At the example
  parameters, `permutation_work_example` bounds the means by 2²⁰ + 1
  starts, fewer than 2⁶² queries, fewer than 2⁴¹ probes and fewer than
  2⁷⁴ charged bits. The bit price counts 4,096 bits per private packet
  and 336 per inner coin. It excludes the original public permutation.

  `permutation_work_example_tail` counts an accepted execution as a
  failure if evidence is missing or the bit charge exceeds 2¹⁷⁸. The
  probability stays below 2⁻¹⁰⁰. This threshold comes from a mean bound.

  [`permutation_cache_recovery`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationCache.lean)
  indexes the saved prefix once by input and used output. Every private
  trial starts with those two trees. A cache unit counts one visited
  path level or one allocated node. Under the same guarded bound,
  `permutation_cache_example` gives a mean below 2⁷⁵ units. With the bit
  threshold raised to 2¹⁷⁹, the joint probability of acceptance with
  missing evidence, more than 2¹⁸⁰ cache units or too many charged bits
  stays below 2⁻¹⁰⁰. Both thresholds apply to one recovery.

  [`permutation_stream_law`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationStream.lean)
  uses one uniform tape for all retry coins and private packets, with the
  public forward permutation fixed. The source stops before a request
  that would exceed the remaining bits. For every tape, any evidence
  returned is for the original statement. With a uniform permutation and
  the example guarded budget, `permutation_stream_example` bounds joint
  acceptance and missing evidence, including exhaustion at 2¹⁷⁸ bits,
  by 2⁻¹⁰⁰. The limit covers randomness only. At a 2¹⁰⁰-bit cap,
  `permutation_stream_small_cap` places the mean-to-tail term alone
  above 2⁻²⁸. This lower bound on a proof term leaves actual failure
  at that cap undetermined.

  [`permutation_witness_seeded`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationWitness.lean)
  partitions acceptance into a valid pair of predecessor openings,
  missing evidence, a seeded Module-SIS solution and a collision with
  the original submitted running accumulator. The producer can choose
  the application from the uniform 32-byte setup seed and its private
  bits. The four terms share that choice, the original uniform forward
  permutation and the private replay experiment.

  `permutation_witness_guard` charges at most 69,615 additional calls
  for checking the row and its guard. `permutation_witness_fixed` assumes
  at least half acceptance and a producer bound of 978,961 calls for
  every seed and prover tape. This fits 2²⁰ total calls. At m = n = 2³²,
  s = 16, k = 4 and a 2⁸³-bit replay cap, the probability of two valid
  openings is at least 997/2000 − ε − δ. This requires a machine producing
  the framed key and report from the observed inputs, plus bounds
  ε and δ for the two output games at the respective composed machine
  profiles. The digest game requires the original left accumulator.
  An unrestricted unkeyed collision assumption would fail under DR-018.

  `permutation_witness_observed` bounds the machine input by 256 + b +
  cap + 2048J bits for b prover bits, cap replay bits and J forward
  queries. Machine costs average over the original trials, including
  trials with identical observations. The observer may use both tapes
  to choose its queries.

  [`permutation_observer_reconstruct`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationObserver.lean)
  fixes a forward observer for the guarded producer. Its log, the seed,
  the prover tape and the replay tape together determine the original
  row and delivered result. The finite simulation samples
  fresh answers from uniform bits and charges exhaustion as a loss.
  With the same producer bound, `permutation_observer_short` bounds
  ideal acceptance by the three finite probabilities of openings, a
  kernel and a digest collision, plus 3/2000. `permutation_observer_long`
  gives the same comparison with 2⁻¹⁰⁰ at m = n = 2¹⁴² and cap = 2¹⁷⁸.

  `permutation_observer_witness` gives the short lower bound on the
  finite experiment at half ideal acceptance. The supplied machine now
  receives only uniform bits. It must produce the same framed report
  within its control and mean step budgets. No log is supplied to it.
  The two hardness bounds must hold on these inputs at the derived
  reader costs. That machine, the hardness estimates, a reached 64-step
  history and transfer to fixed Poseidon2 remain open.

  **What must the extractor emit?** The framed report alone omits
  witnesses. [`reportOmitsPair`](formal/tests/Meta/CacheNonVacuity.lean)
  proves that a supplied pair and no evidence yield identical report bits
  for a fixed application and seed. The preceding probability statement
  counts simulated pairs even though the reporter need not return them.

  [`permutation_extractor_machine`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationExtractor.lean)
  strengthens the machine premise. On the same uniform input it must
  produce a frame containing the report and the canonical pair bits
  when the simulation returns a pair. Under the 978,961 producer bound and the two
  hardness bounds at the new reader costs, Lean constructs a machine
  projecting the witness bits. Its success is at least ideal acceptance
  minus the profile loss and both hardness bounds. The [game](formal/ProtogaLattice/Proofs/History/Checkpoint/Ideal/PairGame.lean)
  decodes those bits and checks both relations on the same simulated
  row. A missing simulated row loses. The premise still requires a
  costed joint machine.
  These internal frames have no effect on the deployed wire format.

  `permutation_observer_history_limit` gives a necessary condition for
  charging the same `returnBound` 64 times. At N < q⁵, a sum at most
  2⁻¹⁰⁰ requires N ≤ 17,772. `permutation_observer_guard_limit` shows
  that using N = S + 69,615 exceeds this allowance for every producer
  budget S in that range, regardless of retry counts. This limits the
  additive proof. It gives no lower bound on actual failure or work.
- **One batch of 64 indexed submissions.** Fix the application and seed.
  A producer with `MixedBound B 978961` can query a uniform forward
  permutation directly and through the duplex before returning 64
  optional rows. Projection i keeps a row only if its fold count equals i.
  Each projection runs the guarded verifier. On the same permutation and
  a shared uniform private bit tape, [`permutation_history_long`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationHistory.lean)
  bounds the probability that any accepted projection lacks matching
  replay evidence by 2⁻¹⁰⁰. Both retry limits are 2¹⁴², with sampling
  parameters 16 and 4 and a tape of 2¹⁸⁴ bits. The short profile uses
  2³² retries at both levels and 2⁸³ bits for a bound of 47/500.
  These are joint probabilities. Evidence includes a valid witness pair,
  a seeded Module-SIS solution or a digest collision at the accepted row.
  [`permutation_history_account`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationHistory.lean)
  charges the two report events separately when asking for every pair.
  The producer fixes all submissions before private replay. The next
  result covers a separate adaptive walk. Full batch acceptance,
  physical costs, hardness and fixed Poseidon2 remain open.
- **Adaptive kind-14 replay.** [`permutation_chain_failure`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationChain.lean)
  uses an oracle-dependent producer of the original kind-14 arguments.
  The 64 stages may depend on earlier private replays. Each uses a fresh
  uniform tape and the same forward permutation. The cached update
  charges at most L new calls. With mixed producer budget S and
  S + 63L ≤ 978,961, `permutation_chain_long` bounds the probability of
  missing full replay evidence at any accepted projected row by 2⁻¹⁰⁰
  under a uniform permutation. Both retry limits are 2¹⁴² with 2¹⁸⁴
  bits per index. The fixed kind-14 verifier may disagree with that
  oracle. [`permutation_chain_ideal`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationChain.lean)
  separately charges this event, query timeouts and successful reports
  when bounding joint acceptance and failure to recover a valid history
  for the submitted endpoints and length. At pinned Poseidon2 the
  verification disagreement disappears.
  `permutation_chain_transfer` assumes the pinned evidence loss exceeds
  the ideal one by at most δ. Pinned timeout and report rates remain
  separate obligations. L is at most 15,539. Neither the timeout rate
  nor a physical runtime follows from this mixed query ceiling.
- **Private completion of a kind-14 replay.** [The private extractor](formal/ProtogaLattice/Claims/Security/Reductions/PermutationPrivate.lean)
  keeps public queries to the original producer and one observation per index.
  After observing the row it samples compatible answers in private. This changes
  the extractor. The cached extractor's timeout obligation remains open.
  For fixed key and producer of weighted mixed cost at most 853654,
  `permutation_private_long` bounds the joint ideal probability of any checked
  row missing evidence by 2⁻¹⁰⁰. The event includes finite sampling failures.
  `permutation_private_ideal` also charges row disagreement and reports.
  `permutation_private_transfer` requires an explicit bound on the increase
  in that miss probability for the pinned permutation. A producer may submit
  precomputed accepted bytes with zero oracle calls. Neither the transfer nor
  the cost of such preprocessing follows from this query bound. Report
  probabilities, private runtime and setup security remain open.
- **Precomputed valid files.** [The constant submission counterexample](formal/ProtogaLattice/Claims/Security/Reductions/PermutationConstant.lean)
  rules out small uniform transfer loss for this private extractor. Its
  producer returns a valid one-step reference file without querying the
  public oracle. For every seed, start and replay profile, pinned failure
  and missing evidence each have probability one. The report rate is zero.
  For the long profile, the pinned miss rate exceeds the ideal rate by more
  than 1 − 2⁻¹⁰⁰. The honest witness exists. This example gives no forgery.
- **Transfer restricted to false files.** [The fixed-key equivalence](formal/ProtogaLattice/Claims/Security/Reductions/PermutationFalse.lean)
  applies when the producer class is limited only by mixed query count.
  Requiring a loss of at most 1 − 2⁻¹⁰⁰ on the joint event of false acceptance
  and missing evidence for all such producers would require perfect soundness
  for that key. Any false file could be hard-coded too. A computational
  reduction must account for the attacker's description, work and access to
  setup, including preprocessing. The seeded work-factor goal remains open.
- **Replay after the machine finishes.** [`permutation_seeded_gap`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationSeeded.lean)
  fixes a machine before a uniform 32-byte seed and independent tape. It can choose checked
  application arguments after seeing the seed. Replay takes the same decoded output in both
  worlds. The false-file check always uses the pinned verifier. With the long profile the
  increase from ideal to pinned joint false-file loss lies between (1 − 2⁻¹⁰⁰) times false
  acceptance and false acceptance itself. At any admitted price, assuming small transfer
  here would therefore assume almost the desired result. This experiment discards the
  machine's query history. A reduction that rewinds the producer must preserve those queries
  and charge for producing the original output and its alternatives.
- **Queries before submission.** [The adaptive machine](formal/ProtogaLattice/Claims/Security/Reductions/PermutationProducer.lean)
  uses the same tape on every rerun and sees only forward answers. Its price covers
  tabulated control, tape and machine steps, with one unit per query. Offline preparation,
  framing, replay scheduling and verifier work have no time charge here.
  [`permutation_responsive_loss`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationResponsive.lean)
  compares missed evidence under the pinned and uniform permutations for at most 853,654
  producer queries. Both terms select false files using the original pinned run.
  Changing an answer can change the projected submission or force rejection. This alone
  supplies neither a second acceptance nor an opening. A machine may ignore every answer.
  [`zeroQueryGap`](formal/tests/Meta/CacheNonVacuity.lean) shows the gap covers at least
  1 − 2⁻¹⁰⁰ of pinned false acceptance at zero queries.
  A general transfer bound would need to cover these machines too.
- **Hard deadline for the producer.** [`permutation_deadline_half`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationDeadline.lean)
  fixes one tape before the seed. At least half false acceptance at expected producer price w
  implies over one quarter false acceptance at a hard bill of at most 4w. This counts finite
  control, tape bits, restart widths, query slots and TM2 transitions. It omits physical I/O,
  oracle evaluation and extractor work. The stronger device hardness premise in
  `permutation_deadline_transfer` remains open.
- **Initial duplex challenges.** [`permutation_restoration_distance`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationRestoration.lean)
  fixes a clean accepted file and the history before its first challenge input. It measures
  that file on uniform permutation completions of the history. Conditioning those completions
  on acceptance would change the experiment. Under a fresh capacity profile,
  `permutation_restoration_gamma` keeps the earlier challenges and charges exactly q⁻² for
  excluding the original gamma. A different clean accepted return to the same input may
  still have probability zero. A digest collision remains an alternative to statement equality.
- **Returning to the same visit.** [`permutation_gamma_joint_miss`](formal/ProtogaLattice/Claims/Security/Reductions/PermutationGamma.lean)
  fixes the application, seed and producer before sampling a uniform permutation and an
  independent tape of n uniform extension-field elements. For a guarded run bounded by
  N queries with N < q⁵, original acceptance and failure to obtain a distinct gamma
  together have probability at most (N² + N)/(q⁴ − 1) + N(1/(n + 1) + 1/q² +
  (36 + 12N)/(q⁴ − 1)). The first clean return to the same input and prior log ends
  the search, even if gamma repeats. A successful return preserves alpha and beta.
  The statements agree or the two files expose a digest collision. The bound includes
  failures on stale capacity profiles. It gives no guarantee conditional on any one
  accepted file. The forward query bound excludes local computation, random-bit sampling
  and extraction of witnesses from later rounds. The permutation is ideal throughout.
- **Two final forks.** [The capped report](formal/ProtogaLattice/Claims/Security/Reductions/PermutationForks.lean)
  uses a single independent bit tape for both ring replays. Each fork needs two accepted
  responses at distinct final ring challenges. A report certifies openings for the
  original statement, a lattice collision or a digest collision. For a fixed producer
  with guarded bound N < q⁵ in the uniform permutation experiment,
  `permutation_forks_capped_loss` bounds acceptance together with no report by
  `cappedLoss + residualMass`. The residual counts matching invalid labels that the
  predictor missed at the first visit. It remains unbounded beyond the trivial probability
  bound. The query limit counts forward permutation calls only.
  The [honest one-step file](formal/ProtogaLattice/Proofs/History/Checkpoint/Ideal/LocalReference.lean)
  passes the fixed verifier in every world (`example_accept`). Its projected checkpoint
  row passes at the deployed permutation and with probability below 2⁻¹⁰⁰ under a
  uniform permutation (`permutation_forks_reference`). This extractor never reports
  on that row (`permutation_forks_reference_empty`). The file proves a true statement,
  so the example gives no lower bound on false acceptance.
- **Resampling after the first visit.** [PermutationRows](formal/ProtogaLattice/Claims/Security/Reductions/PermutationRows.lean)
  fixes the producer, application and seed before sampling a uniform forward permutation
  and independent ring replay bits. Each private retry draws a new uniform completion
  of the original pre-visit log and fresh replay bits. It stops on the first clean
  accepted row selecting the original input and log, before testing either ring replay.
  The producer stays fixed. Unlogged permutation answers can change, including answers
  outside the verifier's transcript. For a guarded mixed bound N < q⁵,
  `permutation_rows_miss` charges two replay losses, N/(n + 1) and one prediction fee.
  This law accounts for matching invalid labels. The preceding gamma-only law still
  keeps alpha and beta and can reuse replay bits.
  `permutation_rows_witnesses` deducts timeout and both collision probabilities on
  the same experiment. The allowance counts forward calls including calls on private
  permutations. The implementation below accounts for finite private draws and a
  shared query limit. Physical runtime and fixed-permutation transfer remain open.
- **Finite private draws.** [PermutationRowSampler](formal/ProtogaLattice/Claims/Security/Reductions/PermutationRowSampler.lean)
  keeps the original permutation uniform. The public scan and replay spend their
  share of L first. Each private attempt starts from the pre-visit log with independent
  bits. Its scan and conditional final replay share one cache. Each
  fresh input gets up to d proposals of 1,024 bits. Packet failure aborts the search.
  Under the same guarded bound N < q⁵, `permutation_sampler_success` subtracts the
  ideal row charge and a sampling fee from original acceptance. At the example
  parameters, three proposals keep their sum below 2⁻¹⁰⁰. Recovering both
  witnesses further subtracts the two checked collision probabilities
  (`permutation_sampler_witnesses`). `permutation_sampler_limit` counts public
  and simulated forward queries against the same L, including failed requests and
  cache hits. This leaves the time to manage the cache, evaluate the producer and
  generate randomness unpriced. The fixed encoding reserves more than 2³¹⁶ bits
  at the example parameters. The following construction reduces that reserve.
- **On-demand randomness.** [PermutationRowBits](formal/ProtogaLattice/Claims/Security/Reductions/PermutationRowBits.lean)
  draws one packet for a fresh private input when query and packet capacity remain.
  Each reached ring retry draws one coin.
  For every fixed permutation, `permutation_bits_law` preserves the report distribution
  using one independent uniform word of (320 + slack) × 2m + 1024d × L bits. With
  fewer bits, `permutation_bits_cutoff` accounts for exhaustion separately.
  Under the same guarded bound N < q⁵, `permutation_bits_witnesses` retains the
  previous charge and both collision terms. The example reserve still exceeds
  2¹⁵⁸ bits. The timed implementation, recursive composition and transfer to
  deployed Poseidon2 remain open.
- **Honest reference control.** [PermutationHonest](formal/ProtogaLattice/Claims/Security/Reductions/PermutationHonest.lean)
  fixes the first reference state from the salt and input. The producer computes
  each new proof with the current oracle. `permutation_honest_first` gives
  acceptance for every permutation. At the example limits above, with a uniform
  permutation and independent uniform word, `permutation_honest_exact` recovers
  both original witnesses with probability above 1 − 2⁻¹⁰⁰. A separate restoration
  program changes gamma on success. The two procedures share the original
  permutation and use independent tapes (`permutation_honest_joint`). This L3
  control leaves both collision terms in place for arbitrary producers. It
  supplies no timed, recursive or fixed-permutation guarantee. The initial running
  witness is zero. `permutation_honest_depth` also covers a single selected fold
  after up to 63 fixed prior folds. Only the selected step transcript uses the
  sampled permutation. The accumulator digest stays fixed and the separate gamma
  experiment has its own query budget.
- **Bit exhaustion.** [PermutationBitTail](formal/ProtogaLattice/Claims/Security/Reductions/PermutationBitTail.lean)
  uses a uniform permutation and an independent B-bit word. With the same
  guarded N < q⁵, `permutation_tail_exhaustion` bounds the probability of
  requesting more bits than available by `bitMean` divided by B + 1.
  `permutation_tail_witnesses` measures the probabilities of a checked
  Module-SIS solution and a digest collision at the original running
  accumulator at this same bit limit.
  For one fixed reference fold, `permutation_tail_selected_short` reduces
  the sampler tape to 2¹⁴⁸ bits with N = 135,252. The independent gamma tape
  and its query budget are separate. These are ideal-model resource bounds.
  Generating randomness, cache operations and machine time remain unpriced.
- **Private cache reuse.** [PermutationFresh](formal/ProtogaLattice/Claims/Security/Reductions/PermutationFresh.lean)
  charges distinct new inputs per private attempt in `permutation_fresh_mean`.
  Each attempt starts from the selected history. Hits still count toward
  the query cutoff. The simpler `permutation_fresh_success` bound needs a
  uniform limit on how many visits in one run can be selected across all
  completions, along with the guarded query bound N < q⁵. For the fixed
  honest producer this count is at most one (`permutation_fresh_unique`).
  The 2¹⁴⁷-bit control `permutation_fresh_selected_short` covers a single
  chosen reference fold and retains the independent gamma experiment.
  The generic mean covers adaptive queries. A tighter visit count for
  arbitrary adaptive producers and a timed implementation remain open.
- **Final retries.** [PermutationSites](formal/ProtogaLattice/Claims/Security/Reductions/PermutationSites.lean)
  proves `permutation_sites_final` for the fixed honest state under
  the guarded bound N < q⁵. The expected ideal final retry charge is at
  most one over all original permutations. A single run can cost more.
  The generic `permutation_sites_success` requires a separate bound
  on that mean and on the number of selectable initial visits.
  For one reference fold `permutation_sites_single` allows a 2 GiB
  sampler word and 2²⁶ queries with joint success above 90%. The
  separate gamma restoration, setup and machine costs remain outside
  these sampler limits. The controls use an ideal permutation.
- **Sampler clock.** [PermutationClock](formal/ProtogaLattice/Claims/Security/Reductions/PermutationClock.lean)
  proves `permutation_clock_cutoff` under the guarded mixed query bound
  N for each fixed original permutation and finite sampler word. The
  clock charges bit consumption, original oracle calls, attempts and
  atomic cache operations. At 172,537,774,416 ticks the 2 GiB control
  `permutation_clock_single` retains joint success above 90% for one
  fixed reference fold i < 64 in the ideal model. Independent gamma
  restoration, producer work, encoding, logs, report construction and
  machine costs still need separate bounds.
- **Deterministic gamma replay.** [PermutationShift](formal/ProtogaLattice/Claims/Security/Reductions/PermutationShift.lean)
  uses a single gamma increment with no independent gamma draws.
  `permutation_shift_success` assumes a fixed honest state accepted
  under every permutation and a guarded mixed bound N < q⁵.
  `permutation_shift_single` recovers the exact pair and a distinct
  gamma with probability above 91.5% for one chosen reference fold
  at 172,538,044,926 abstract ticks. The replay pays one tick per
  forward call. Relabeling and other machine costs remain unpriced.
  The shift is an extractor control in the ideal model. It gives no
  general replay guarantee for selective producers.
- **Randomized gamma clock.** [PermutationRandom](formal/ProtogaLattice/Claims/Security/Reductions/PermutationRandom.lean)
  reserves disjoint gamma and sampler bits on a single uniform word.
  For a fixed producer with guarded mixed bound 2²⁰,
  `permutation_random_guarded` gives joint gamma and report probability
  at least original acceptance minus 2⁻¹⁰⁰ under a uniform ideal
  permutation at 2¹⁶¹ ticks and fewer than 2¹⁵⁹ bits. A report may
  expose a collision. This bound does not imply witness-only recovery.
  For one chosen honest reference fold, `permutation_random_small`
  gives joint gamma and exact pair probability above 91% at 2 GiB of
  total random bits. Decoding, relabeling and machine costs remain
  outside the clock. No fixed-permutation transfer follows.
- **Confirmed gamma replay.** [PermutationConfirm](formal/ProtogaLattice/Claims/Security/Reductions/PermutationConfirm.lean)
  repeats verification under the original ideal permutation and its
  deterministic edit. Both executions use the fixed v1 accumulator
  digest as shown by [`digest_deployed`](formal/ProtogaLattice/Proofs/History/Checkpoint/Physical/Report.lean).
  Under the guarded mixed bound, `permutation_confirm_opening`
  ties a returned pair to both accepted submissions and proves equal
  statements. `permutation_confirm_guarded` fixes the application,
  seed and producer with bound 2²⁰. It deducts 2⁻¹⁰⁰ and the actual
  probabilities of reported short kernels and digest collisions from
  original acceptance. The digest event includes any edited statement
  disagreement on a joint hit. The checker reserves at most 2N + 6
  further calls and charges comparison and output bits. Bounding
  collision probabilities, pricing machine work and transferring to
  the fixed permutation remain open.
- **Seeded confirmed reports.** [PermutationConfirmSeed](formal/ProtogaLattice/Claims/Security/Reductions/PermutationConfirmSeed.lean)
  fixes the family before sampling the seed and producer tape.
  `permutation_seeded_confirm_scores` binds both bit games to the
  same original trial under the guarded query bound. The short and
  long reductions assume an observed machine for the packed output
  and separate bounds for each reporter at the composed budgets.
  The seed, both complete words and forward log are supplied as input.
  Query and log bounds exclude the work of generating that input,
  preprocessing and retained advice. The honest single-fold control
  does not discharge these assumptions or transfer to fixed Poseidon2.
- **Consumed randomness.** [PermutationPrefix](formal/ProtogaLattice/Claims/Security/Reductions/PermutationPrefix.lean)
  gives the reporter the tested gamma proposals, consumed sampler
  bits, seed, producer tape and ordered log. Prefix lengths depend on
  the execution. The same full uniform words determine their weights.
  `permutation_prefix_recover` assumes a guarded family and sufficient
  ticks. The two reductions require a packed-output machine and two
  `PrefixBound` assumptions for this exact input. The three compiled
  readers only separate supplied fields. Generating the observation,
  computing the report efficiently and pricing retained advice remain open.
- **Ordered replay.** [PermutationAnswers](formal/ProtogaLattice/Claims/Security/Reductions/PermutationAnswers.lean)
  projects a generated observation to one answer per forward call.
  Repeated calls retain separate copies of the same answer.
  `permutation_answers_complete` assumes the guarded family and
  sufficient confirmation ticks. It uses the order of calls to
  recover the original result. Never use this reader to authenticate
  a caller-supplied stream. The `answersUntrusted` control exhibits
  inconsistent replies to a repeated query. The machine price covers
  projection and the reductions charge handoff. Producing the log,
  limiting reporter storage and bounding the two games remain open.
- **Local selection.** [PermutationIndex](formal/ProtogaLattice/Claims/Security/Reductions/PermutationIndex.lean)
  recovers the visit and preserves both observation traces for a generated
  run under a permutation. The 5,388 units per entry count tree operations
  and comparisons. The guarded gamma bounds include stopped probes.
  The exact charge depends on the completed trace. The separate reserved
  clock uses 5,389 units per gamma tick without reading future answers.
  Both means require N < q⁵ and uniform permutations and words.
  These prices exclude key encoding, list construction, producer work
  and machine execution. Arbitrary logs remain unauthenticated.
- **Timed sampling.** [PermutationSamplerClock](formal/ProtogaLattice/Claims/Security/Reductions/PermutationSamplerClock.lean)
  charges index work on the public and private paths using one remaining
  query count. In the ideal experiment with a guarded budget and N < q⁵,
  `permutation_indexed_timeout` bounds a change to the original return
  over uniform permutations and words. The 2¹⁶⁵-unit long deadline can
  change a report. The one-fold reduction charges this difference and
  still assumes the full packed reporter and both output game bounds.
  These abstract units exclude producer and machine execution.
- **Finite report production.** [PermutationReporter](formal/ProtogaLattice/Claims/Security/Reductions/PermutationReporter.lean)
  constructs a machine on the generated observations of each fixed family.
  Its program can encode every possible answer sequence. The model counts
  control syntax, including terminal pushes, and TM2 transitions. It gives
  no bound on the work to construct that program. The short and long
  reductions require a producer budget of 978,961 and both game bounds
  at the derived family-dependent charge. A small mean alone cannot
  justify either bound. The input prefixes, preprocessing and transfer
  to the deployed permutation still require separate arguments.
- **Ten-bit joint error for kind 15.** At L2, [`kind15_direct_ten`](formal/ProtogaLattice/Claims/Compression/History/Direct.lean)
  bounds false acceptance below 2⁻¹⁰ at mean work up to 2²². The fixed
  lane count and circuits are public. The producer can choose every
  step count and endpoint pair. `kind15_direct_reduction` first bounds
  the original event for arbitrary candidate reductions. It charges
  mismatches, collision reports, solver wins and missing outputs
  without assuming these probabilities are small. The [assumptions](formal/ProtogaLattice/Claims/README.md#ten-bit-conditional-bound-on-the-executable-verifier)
  include an efficient two-table recovery program, a 2⁻²⁰ unreported
  opening error, a 2⁻²⁰ replay gap and a total mismatch allowance of
  63/2²³ over the predecessor stages in each lane. Digest reports,
  capacity reports and reached collisions of the lane scheme hash each
  need a 2⁻¹⁹ bound in their own experiment. Assume admitted
  machines emit the actual kernel evidence within the joint mean work
  ceilings. The fixed-input Module-SIS success rates per unit of work
  are at most 2⁻¹³⁷ for folding and 2⁻¹¹⁸ summed across Akita targets.
  These are hypotheses, independent of lattice attack estimates.
  The finite program limits, public input, ideal comparisons, query
  caps and reporting costs need justification for deployment.
  `kind15_direct_reference` checks the budget for resubmitting a
  published valid file. The native vector test covers one execution.
- **Conditional 10-bit work factor.** [Batch](formal/ProtogaLattice/Claims/Compression/History.lean)
  covers a fixed batch at the registered kind-15 Lean verifier. For
  each table-priced machine profile, charge control including instruction
  tables, random bits and expected transitions at input length 256,
  plus supplied preprocessing work. The caller must account for the
  latter. Lean does not verify how the retained program was found.
  `kind15_batch_loss` pays for the shared compression error and opening events
  once, even with correlated histories. At the caps below its joint bound is 641/2²⁰.
  `kind15_batch_ten` assumes the setup premises, fold extraction and
  closure, one statement-preserving checkpoint per admitted attacker,
  stage admission and bounds on the four checkpoint events and two
  valid terminal reports. Its selected rates are sufficient conditions.
  They remain unproved for deployed v1. Work below 1,024 implies
  success below one half under those conditions. The [output control](formal/tests/Compression/CheckpointRegression.lean)
  `tenAcceptance` proves the same threshold for *all* acceptance in a
  nonempty batch from file size alone. For the concrete v1 layout,
  `kind15_registered_setup` proves the setup premises for up to 64 runs.
  With the pinned seed, invalid flag clear, terminal plan and offset zero,
  `kind15_registered_verify` equates acceptance of byte-aligned output
  to the [executable verifier](formal/ProtogaLattice/Implementation/Compression/Akita/Registered/Main.lean)
  returning a file with the same runs, given the circuit-derived inputs.
  The [vector check](formal/scripts/kind15_vector.lean) runs it on the 64-step proof.
  Given acceptance of 118,123 bytes, `kind15_recorded_acceptance`
  gives a deterministic resubmission with acceptance probability one
  at 2,835,242 units plus supplied preprocessing. The byte comparison
  is a native test. Proof generation and preprocessing remain unpriced.
  For at most 32 runs
  and Q ≤ 2¹⁰⁰, `kind15_registered_ten` gives joint failure below
  2⁻¹⁰ at any admitted profile assuming lane fit, extraction with
  error at most 2⁻²², closure, checkpoint coupling, stage admission
  and the six event bounds at 2⁻¹⁹ each. Those assumptions, concrete
  reduction costs, correspondence to Rust and the 100-bit requirement
  remain open.
- **Priced reductions for kind 15.** At L2, [`kind15_registered_work`](formal/ProtogaLattice/Claims/Compression/History.lean)
  uses two finite programs. Preparation reads the pinned seed. The online stage
  sees the fixed public bits followed by generated advice. Each machine pays for
  both instruction tables, both random tapes, the public bits and the certified
  transition counts. W caps the attacker's mean work. Reduction solvers have
  separate replay budgets. `Solver.Hard` covers every solver within its control
  cap, with no mean-work cap. The experiment fixes public data and primitive rates before choosing
  the attack. Supplying a different public input requires rechecking the assumptions.
  A reduction must emit the same kernel bytes on coupled tapes. Its certified cost
  must fit the replay account pointwise. Hardness bounds success by mean cost
  times a rate for every admitted solver on this input. The folding rate is
  2⁻ʰᶠ. The Akita rates sum to at most 2⁻ʰᵃ. These are expected-work assumptions
  at the deployed keys. Estimated attack costs cannot discharge them.
  For an application, `kind15_fold_control` requires less than 6,442,451,008
  control units when 6,442,451,268 plus twice the public length is below 2^hf.
  For the loaded degree-64, rank-two, width-77 matrix, `kind15_akita_control`
  requires less than 946,240 units when 946,500 plus twice that length is
  below 2^ha. Otherwise a nonuniform program could store a guaranteed solution.
  Smaller limits alone give no security proof. The [claims guide](formal/ProtogaLattice/Claims/README.md)
  gives the full experiment, conditional profile calculations and missing reductions.
- **Mean work and cutoffs.** [`kind15_registered_curve`](formal/ProtogaLattice/Claims/Compression/History/Curve.lean)
  separates mean attacker work u ≤ W, a per-tape cutoff H and an
  independent restoration limit Q. It assumes a coupling of the
  truncated submission to the ideal game, one selected extraction chain
  per lane, bounds on the remaining events and affine mean work bounds
  for the admitted kernel solvers. It charges u/(H+1) once for restoring
  the original experiment. At 32 lanes, even hf = 177 and ha = 214 give
  a full-replay expression at least one for every H = Q when u = W and
  both run prices equal 2¹⁰⁰. This rules out certifying the target by
  that calculation. The cheaper linear prices in `kind15_hundred_linear`
  remain hypothetical. The [claims guide](formal/ProtogaLattice/Claims/README.md)
  distinguishes the half-success work target from a 2⁻¹⁰ error target.
- **Ideal restoration.** [`kind15_reference_restoration`](formal/ProtogaLattice/Claims/Compression/History/Honest.lean)
  constructs a 64-step hash-chain run with the registered setup. The
  ideal verifier returns the matching run with valid witness slices
  with probability at least 1−2⁻⁴⁷ in 82 draws. Its prover uses
  unpriced classical choice. For a fixed tuple returned by the byte
  verifier and 922 ≤ Q ≤ 2¹⁰⁰, `kind15_submitted_iff` equates an ideal
  match at this probability with existence of the running and fresh
  witnesses. File acceptance alone has yet to provide those witnesses.
  Extracting them from a computational prover, handling a distribution
  of statements and pricing the reductions remain open.
- **Replay costs.** Applying [Akita (197)](https://eprint.iacr.org/2026/1983.pdf#page=94)
  with one application checkpoint gives K between 362,308,310,138,880 and
  1,879,013,896,224,768 on the six registered schedules. [Remark 10.50](https://eprint.iacr.org/2026/1983.pdf#page=104)
  charges the query count and attached work in addition to this factor.
  At 2¹⁰⁰ queries and 2¹⁰⁰ work per replay, `kind15_replay_hundred` puts
  the full-replay expressions between 2²⁰⁷ and 2²⁰⁸ per history for folding
  and between 2²⁴⁸ and 2²⁵¹ for compression. These are values of proposed
  upper bounds. They establish no lower bound on extraction or attack cost.
  The actual schedules, adaptive resampling and deployed hash computations
  still require a proof of the checkpoint hypotheses.
- **Producer descriptions.** [PermutationAdvice](formal/ProtogaLattice/Claims/Security/Reductions/PermutationAdvice.lean)
  proves a limitation of the query-only producer class. Fix a trial
  encoding and an output reader before choosing the producer. There is
  an always-accepted reference family of mixed cost at most 65,638 for
  which every observed machine below 2²⁵⁰ control units agrees with the
  full original replay on fewer than 1/40 of ideal trials. This result
  allows any mean transition budget. The family can store an arbitrary
  depth table. A producer-dependent input stream could supply the answer.
  The bound concerns producing the complete row from a fixed interface.
  It leaves open the cost of producing just the two game outputs.
  It implies no attack on the deployed verifier.
- **Witness-only replay.** [`deployed_witness_loss` and `seeded_witness_loss`](formal/ProtogaLattice/Claims/History/PhysicalReplay.lean)
  bound failure to return a valid witness history for the original claim. The first assumes
  acceptance at a fixed setup. The second counts joint acceptance and failure over a uniform
  32-byte seed, the original prover tape and capped replay coins. The application may depend
  on the seed and prover tape. Both charge missed openings, valid collision outputs and
  valid Module-SIS outputs. [The exact partition](formal/ProtogaLattice/Proofs/History/Checkpoint/Deployed/Witness.lean)
  counts only valid histories as success. These probabilities describe the capped permutation
  replay. They supply no machine budget for the separate kind-14 reduction. In particular,
  `fixed_record` proves that replaying a fixed accepted record with nonzero fresh commitment
  can miss on every tape. A small numerical witness-loss bound needs additional evidence.
- **Key eligibility.** Rust checks [`V1LaneBindShape`](formal/ProtogaLattice/Spec/Parameters/LaneSecurity.lean)
  when the profile equals `Profile::V1`. The limits are 19 position bits and 255 front-end
  units. The caller still has to bind the profile, package, application and public parameters
  to the intended statement. A custom profile carries no v1 security claim.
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
`lane_golden/`, `circuit/`, `lane_package/`, `memory_run/`, `ivc/` and `compressed/`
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
for word. Rust loads the whole-run step and close blocks (`LeanBlock::from_bytes`) and rebuilds the
golden run's assignments word for word (`vectors/memory_run/`). Lean proves, at v1, what Rust's assembler must compute. For every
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
layout at every `ℓz` with its words in `pgl/pp` (`crates/DESIGN.md`, DR-030's unit H7b2, DR-033's
item 4). Lean emits `F'` at `ℓz = 17`, and at the wider `ℓz` Rust's
assembly picks `F'` alone is that package widened, with the same rows, cells and terms
(`v1LaneAlone_eq_padCols`). Constant-time behaviour rests on code review, a reading
of the release assembly on x86_64 and aarch64, ARM's data-independent timing (DIT), which
`lane::prove_lane` and `lane::decide_lane` turn on where the CPU has it, the blinded commitment of the CPU
backend, and the dudect test in `crates/protogalattice/src/tests/ct_timing.rs`. The reading of the
release assembly covers the kernels of the step before DR-030, not the lane prover's new kernels,
and the dudect test has run on those kernels only as two smoke runs on a loaded machine
(`crates/DESIGN.md`, DR-030's unit H6f). On x86_64 it relies on `core::hint::black_box`, which
Rust provides on a best-effort basis (`crates/DESIGN.md`, open question 8).
The M5 Ultra preset and required Metal compression assume a trusted local Metal device and
driver. Both masked operands and their masks reside on that device. GPU timings and the Akita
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

The [public ledger lemmas](formal/tests/Exec/ExecChange.lean) start after decoding
and resolving outpoints. The public soundness theorem assumes extraction
of executions for accepted histories and treats static initialization and
public statement checks as parameters. It transfers those checks to the
recovered executions unless the compared histories or endpoints collide.
Public completeness assumes successful statement checks and a proof accepted
for the honest lane ends. The results leave the Starstream compiler, CBOR,
SHA-256, snapshot mapping and Rust circuit correspondence in the trusted
base. The v1 folding, compression and Akita assumptions still apply.

### Three registered change spends

[`joint_change_ten`](formal/ProtogaLattice/Claims/Compression/Nightstream/JointChange.lean)
uses a [checked registration](formal/akita296/K30ChangeLive.lean). The ledger fixes
the issuance, contract, three transactions and layout. It checks the starts,
public RAM and application openings. A certificate for each of the WASM and
interleaving circuits connects the registered rows to the lane relation.
Trust the source of these rows, the static program mapping and the registration
digests. This is a claim about the registered relation. It does not verify
the WASM compiler, enforce external unspentness or authenticate a signer.

The experiment samples the seed, Akita matrix supply, prover tape, classical
random oracle and extraction coins. A producer may choose its output adaptively
using up to 2²¹ oracle requests. The typed verifier keeps one terminal packet
and the public boundaries. Predecessors are recovered privately. On success
[the ledger proof](formal/akita296/K30ChangeDelivery.lean) links the recovered
invocations to the three spends. The probability below includes rejected
trials in its denominator.

| Contribution | Bound | Basis |
| --- | ---: | --- |
| Akita extraction miss | 2⁻²⁰ | Lean checkpoint and retry analysis |
| Akita matrix reports | 2⁻¹² | Assumed sum over the registered family, averaged over the seed |
| Folding Ajtai binding | 2⁻¹³ | Assumed probability of the extracted short nonzero kernel |
| Recursive state binding | 2⁻¹³ | Assumed probability of a reported Poseidon2 collision |
| History or endpoint binding | 2⁻¹³ | Assumed probability of a reported collision on these domains |
| Four lanes, two predecessors each | 8 × 2⁻¹⁹ | Assumed single-fold knowledge on each reached request |

The [local knowledge game](formal/akita296/K30ChangeGame.lean) concerns the
fixed recursive challenge. For each continuation and position a program must
be selectable before the fresh seed and extraction coins. The assumption
bounds the fraction of trials reaching that request and failing extraction.
The three report bounds hold for every selection of programs. Ordinary MSIS
hardness alone does not establish local knowledge. No independence across
positions or between the reports is required.

[The typed bound](formal/akita296/K30ChangeBound.lean) is 657/2²⁰.

[`change_bytes_ten`](formal/ProtogaLattice/Claims/Compression/Nightstream/JointChange.lean)
also covers a producer that submits bytes. It may make up to 2²⁰ challenge
queries and 2²⁰ compact digest queries. The verifier adds at most 735 and
two respectively. The classical random oracle model gives a fresh
independent reply at each new address. A challenge address includes the
visible transcript prefix, work and response nonces and any compact tags
already sent. The reply is the full 2,049-slot word. The two 32-byte
digests use separate input types. The argument requires these oracle
semantics even where the native code uses deterministic functions.

[The transfer](formal/akita296/K30ChangeSubmittedMass.lean) charges at most
2⁻²⁰⁰ for accepted trials with a digest collision or a premature digest
guess. It counts them even if recovery might succeed. On the remaining
trials, the typed analysis bounds the probability of accepting without
[recovering a receipt](formal/akita296/K30ChangeSubmittedRecovery.lean).
The same choice of local programs works for every filter on accepted
results. Hence the joint failure probability, including any acceptance
of a false execution, is at most 2⁻²⁰⁰ + 657/2²⁰ < 2⁻¹⁰.

The registration checks bind the module and layout by SHA-256 and compare
the transactions to the registered bytes. The result assumes trustworthy
registration and efficient local programs for the efficiency claim. It
does not prove that fixed hashes implement random oracles, that Rust refines
the Lean verifier or that a particular work factor follows.

## Proposed permissionless opening check (DR-045)

[DR-045](paper/decisions/DR-045-fresh-opening.md) changes the typed
recursive relation. It leaves the registered byte bounds above unchanged.
[`fresh_opening` and `fresh_gate`](formal/ProtogaLattice/Claims/Compression/Nightstream/FreshOpening.lean)
bound the joint probability of acceptance and a missing norm-one-or-smaller
Ajtai opening by **41/2²⁶ < 2⁻²⁰** for one position or one local check.
For the reached-fold theorem, the run must also reach the specified
position. Rejected or unreached trials contribute zero to these bounds.

[`fresh_fold`](formal/ProtogaLattice/Claims/Compression/Nightstream/FreshOpening.lean)
gives the same bound for a single adaptively submitted fold under an aggregate
5/2²³ report cap. The event requires successful verification and
a valid folded witness. No terminal history is needed.

For a [shared run across four lanes](paper/decisions/DR-045-fresh-opening.md#choosing-a-position-after-the-run),
`fresh_batch` bounds a miss anywhere by 2⁻²³ plus the probability of
any report. The per-position caps yield 41/2²³ for the eight positions
together. A single 5/2²³ cap on all reports together would give
6/2²³ < 2⁻²⁰. The individual caps alone do not imply the single cap.

The same reader also has [an honest recovery guarantee](formal/akita296/K30FreshRoundTrip.lean).
For a fixed short input and at most 196,608 address bits,
`fresh_honest` bounds failure of the local update or exact recovery
by 5/2²⁸ over the ticket table. It covers every mask and accepted prior
at once. It requires the registration data and completeness equations.
It uses none of the five report assumptions. Under the same size limit,
[`fresh_attach`](formal/ProtogaLattice/Claims/Compression/Nightstream/FreshOpening.lean)
carries this guarantee to a fixed accepted base fold with a supplied
short opening of its fresh commitment.

In the [optional nonce profile](paper/decisions/DR-045-fresh-opening.md#choosing-the-honest-input-after-earlier-replies),
the honest prover draws a uniform 64-bit nonce after choosing the input.
Under its validity, size and combined query limits, `fresh_adaptive_attach`
bounds the joint probability of valid inputs and a failure to attach or
recover the exact opening by 21/2²⁸. For two local updates, `fresh_pair`
bounds failure by less than 11/2²⁸ even when the second input depends
on the first packet and log. [`Nonce.readLoss_le`](formal/akita296/K30FreshNonceFold.lean)
also covers exact reading with an arbitrary prior state, including
rejected submissions. These honest bounds need no report cap.
An arbitrary producer remains free to choose its nonce.

The producer has Q requests with Q + 16 ≤ 2⁴⁰. It sees a classical
ticket oracle **and a masked polynomial oracle**. This second ideal
primitive lets the verifier check one pending point outside the fixed
recursive update. No public implementation or transfer from ordinary
random oracles is known here. The registration supplies the codecs,
two commitment schemes, a challenge function, and for recursive use
the extended digest and decoder.

For one joint proof experiment, the
[finite sampler](paper/decisions/DR-045-fresh-opening.md#sampling-the-proof-experiment)
reproduces the original output and full query log using Q independent
field elements and at most Q ticket lookups. [Checking the pending
point](formal/akita296/K30FreshDecision.lean) costs at most one more
lookup and preserves the log used by the reader. The sampler has
private state. It cannot supply a common public verifier oracle.

The reached-fold and local theorems assume a cap of 2⁻²³ for each of
[five report probabilities](paper/decisions/DR-045-fresh-opening.md#the-five-computational-assumptions)
for the selected producer. [`Lane.joint_bound`](formal/akita296/K30FreshJointRate.lean)
also suffices with a single 5/2²³ cap on their union. Two reports cover
curve checks and three cover the row commitments. In particular, agreement at the
actual derived challenge needs its own bound. Ordinary MSIS hardness
does not establish those assumptions. The argument gives one opening.
The exceptional-challenge bound, full predecessor extraction and
registration of the revised circuit remain open.

## Masked Change responses (DR-046)

[Seal.profile_security](formal/akita296/K30RomSealReports.lean) bounds
joint response failure below 2⁻¹⁹ for the registered maskedChangeV1
profile in the classical ROM. It assumes the registered setup, at most
2²⁰ requests per oracle, auxiliary MSIS report probability at most 2⁻²³,
and per lane at most 2⁻²³ each for the fixed challenge collision and
zero-preimage reports. [DR-046](paper/decisions/DR-046-masked-opening.md#joint-experiment)
explains how the reduction produces these reports. No minor check rejects
proportional commitments. [Seal.ten](formal/akita296/K30RomSealChange.lean)
still needs the exceptional-root bound and terminal matrix, binding,
state and endpoint caps. Legacy kind 15 lacks the certificate.

The [kind 18 codec](crates/protogalattice/src/lifecycle/compressed/masked_change.rs)
checks syntax only. [Restart.bound](formal/akita296/K30RomSealRestart.lean)
limits exhaustion at the first two work checks to below 2⁻²² given a
generator that reads only earlier oracle answers.
[SetupFold.bound](formal/akita296/K30RomSealOffload.lean) bounds a joint
event involving a separate independent setup screen. The pinned vector's
pass probability remains unknown. The [alternative packing](paper/decisions/DR-046-masked-opening.md#alternative-setup-packing)
removes that screen from the stage 144 estimate.
[Repack.original](formal/akita296/K30RomSealRepackBinding.lean) transfers
its MSIS solutions to the existing matrices on the same setup vector.
The [maskedChangeV2 Lean selector](formal/akita296/K30RomSealProfile.lean)
requires the repacked certificate under the original kind 15 checks and
the revised header conditions. The V1 joint bound has not been transferred
to V2. Under Key20.Kept and causal input selection, [Last.exhausted](formal/akita296/K30RomSealRepackTerminal.lean)
charges terminal search failure to the probability of source energy above
1492033 plus (7/8)⁴⁰⁹⁶. No bound on the first term follows from that theorem.
[Seal.registered_failure](formal/akita296/K30RomSealRepackCarry.lean)
uses the actual terminal norm acceptance rate for the sixth trace output.
Given a matching accepted kind 15 reading, Key20.Kept and a causal handoff,
it charges failed earlier rounds, terminal fit rates below 1/16 and 2⁻⁴⁶.
The first two probabilities remain open.
[Seal.registered_retry_failure](formal/akita296/K30RomSealRepackRetry.lean)
requires an initial branch fixed before stage 200 and each work message
fixed before its own challenge. It charges 5/2⁴³ plus five low acceptance rate events
for the fold searches and retains the remaining round and terminal risks.
Retry.filtered proves full fit under Key20.Kept and the stated column and
energy limits. [Seal.adaptive_failure](formal/akita296/K30RomSealRepackAdaptive.lean)
uses the root and setup generators to bound the first low-rate event by
2⁻²⁰. Its remaining four moment terms depend on the filtered responses
and the generated inputs. Their smallness remains unproved. The supplied
writers see the earlier oracle table. A concrete honest prover still has
to implement them and satisfy the round checks on the same path.
[Tensor.accepted](formal/akita296/K30RomSealRepackTensor.lean) verifies
the five tensor reductions on supplied replies and nonces.
[Filtered.generated_failure](formal/akita296/K30RomSealRepackFiltered.lean)
bounds each filtered search under Key20.Kept by its source-limit violation
probability plus 2⁻¹⁸⁷, 2⁻³⁸¹, 2⁻⁷⁸⁹ or 2⁻⁷⁸⁹ respectively. Those violation
probabilities remain open.
[Online.recorded](formal/akita296/K30RomSealRepackOnline.lean) proves replay
of all 627 oracle replies for a supplied certificate template and coefficient
table. Online.on_path preserves each successful nonce selection through later
searches. Under Key20.Kept, Online.joint bounds failure of the five searches
by the four input violations, the terminal energy violation and the five
retry allowances. Online.violation bounds each filtered input term by a
moment of the generated maximum column norm and total energy. Those moments
have no numerical estimates. Online.search_failure also includes the
coefficient search for a template and table fixed before reply 200.
It charges an additional 2⁻⁴³ and guarantees the coefficient response
only when the table satisfies Suitable. Online.checked requires Carry.Rounds and
terminal search success under Key20.Kept. Replay alone gives no assurance
that the supplied non-tensor pages pass the round checks.
The abstract
[unpack](formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Extract/Wire.lean)
chooses a surjection and [workZeros](formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Extract/Work.lean)
uses a finite ordering. Rust verification would require explicit compatible
choices for both and a proof that the decoded certificate and headers
satisfy the registered checks.
