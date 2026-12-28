# What is trusted

A proof can establish the wrong statement. A program can implement the wrong verifier. Use the [audit guide](AUDIT.md) to trace a particular execution claim, [the audited inventory](formal/STATUS.md) to check each target's hypotheses, and [the coverage notes](formal/DEVIATIONS.md) to compare the formal experiments with the deployed verifier.

This account follows the structure of Plonky3-lean's `TRUST.md`.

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
an array, which no theorem equates to the prover's fill. Lean checks
every row on these assignments before it writes.

The [vector guide](vectors/README.md#regenerate-the-files) identifies the producer and checker for each family. In particular, Rust generates the IVC and compressed proof fixtures. The Poseidon2 constants come from [the parameter script](paper/checks/poseidon2_params.py). The [citation check](formal/scripts/doc_names.py) validates theorem names where supplied.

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

Inspect the statement even if its proof passes. A target may be conditional, refuted or open.
[The status report](formal/STATUS.md) records the axioms and named assumptions of qualifying
theorems. A target fingerprint covers the project definitions reachable from its statement,
with proofs erased. Moving a declaration does not change its meaning. Changing a definition
requires review of any [specification pin](formal/scripts/spec.py) that depends on it.

- **The paper as printed.** Targets in `formal/tests/Paper/` encode this project's reading of the
  paper pinned by SHA-256 in `paper/errata.py`. A misreading gives a true theorem about the wrong
  statement.
- **Numbers.** Targets that pin a parameter (`formal/tests/V1/Profile.lean`, `Knowledge.lean`,
  `Chain.lean`, `StackChain.lean`, `LaneStep.lean`, `LaneRun.lean` and `Binding.lean`) are checked
  by the kernel, but which number matters is decided in the decision records.

## 4. Assumptions and cited theorems

The [audited inventory](formal/STATUS.md) lists named assumptions for each target.
DR-018's Assumption 1 applies to ten indexed results, including the IVC history and joint memory reductions.
Three compressed lane results take opening knowledge. The direct joint checkpoint and live soundness
results require a checkpoint coupling. [The audit](formal/STATUS.md) gives the assumptions per target.
The extraction theorems end in an explicit alternative instead:
valid witnesses, or a solution of Module-SIS at a stated instance, and for the IVC's knowledge also
a collision of the state hash. What makes them security claims lies outside Lean:

| What | Where it is used | Status |
|---|---|---|
| Module-SIS is hard at v1's instance `(κ, m, N, q, β) = (17, 2^19, 64, q, 16777216)` | The alternative output of every extraction: `V1LaneBindKnowledge`, `V1LaneStepTreeSS`, and the chain of `V1LaneFoldChain` and `V1LaneKnowledge`, whose every node is at most 12484608 and within `chainMSIS` = 16777216, on the circuit's key of `2^19` ring elements, which `V1MSIS` pins (DR-027, "Dropping the refresh"; DR-030, section 4; DR-033, item 5). Without the refresh it is v1's largest bound. `V1LaneBindKnowledge` covers keys up to this width, `2^19`, and a solution on a narrower key pads to one on a key of this width that begins with it (`MSISPadWidth`) | Estimated (section 5): by `msis_cost.py`, which CI runs and which agrees to 0.005 bit in each cost model with the lattice estimator's run at v1's rank, bounds and key of `2^19` ring elements, the chain's bound 16777216 included. At κ = 17 that bound gives 177.40 bits in the estimator's default model and 137.27 in ADPS16 quantum core-SVP on v1's key (computed, DR-033). κ = 16 would give 126.14 there, and at least 120 on every bound (computed); v1 keeps κ = 17. `Params.MSISHardFor` expresses the assumed bound; for a verdict antitone in the bound, hardness at the chain's instance gives it (`V1MSIS`) |
| AFK22's Theorems 1 and 3 (Attema, Fehr and Klooß, J. Cryptology 36(4), 2023): special soundness on trees gives knowledge soundness with error `Er(k; N)`, by an extractor of `K = ∏_i k_i` expected prover calls, and `(Q + 1) Er` after Fiat–Shamir against `Q`-query provers | DR-012's 120-bit count: one step's `Er` lies between `235/2^128` and `237/2^128`, below `2^−120` (`V1LaneKnowledgeErrors`) | Cited, not stated. Lean proves the premise, the whole step on the lane cube special sound on trees at the arities counted (`V1LaneStepTreeSS`). The extractor needs `2^38 · 3 · 9^25` expected prover calls, between `2^118` and `2^119` (`V1LaneKnowledgeErrors`), about `2^118.83` (computed). Module-SIS gives 137.27 bits in ADPS16 quantum core-SVP at the chain's bound on v1's key (the row above), so a reduction through this extractor keeps about 18.4 of them (computed), far below the target, and this route gives no concrete knowledge bound at 120 bits. Only the binding route does, with no assumption beyond MSIS: threshold below `3/2^121`, about `2^−119.49` at v1's CCS (computed), and fewer than 365 expected prover calls for any shape within the 255-unit budget, 346.09 at v1's (`V1LaneBindKnowledge`, `V1LaneBindArithmetic`; `step_security.py`, computed) |
| Challenges uniform in `E` and `C` (DR-027) | Every knowledge error and the binding route's threshold, so the step's margin: at `2^19` it spends 236 of the 255 units that keep a sum below `2^−120` at `\|E\| = q²` (`V1LaneBindShapes`) | Assumed with the next two rows. Lean states every error for uniform challenges: `V1LaneKnowledgeErrors` counts each challenge's bad values out of `\|E\| = q²` or `\|C\| = 5^64`. The transcript draws an element of `E` as two field elements of the sponge, which is uniform on `E` when they are (inferred), and a challenge of `C` within `2^−173` of the uniform law from uniform elements (`V1DrawLaw`). DR-027's stacked step rested on the same assumption (DR-027, The review) |
| Fiat–Shamir for the non-interactive step that Rust runs | The deployed verifier | Not proved. Lean proves what the verifier accepts (`LaneFSVerifyAccepts`: DR-027's stacked front end on the lane cube at the challenges the transcript gives, then the fold's output at degree 1), why it rejects (`laneFsCheck_eq_error_iff`, `LaneFSRejectsLength`) and completeness (`LaneFSHonest`). For the AFK22 route, `(Q + 1) Er < (Q + 1)/2^120` for Q queries is arithmetic on the cited theorem, and Lean proves it at v1's step, whose `Er` is below `237/2^128` (`V1FiatShamirErrors`, `V1LaneKnowledgeErrors`). It gives no concrete level, since that theorem's extractor makes about `2^118.83` prover calls, which leave about 18.4 of the 137.27 bits that Module-SIS gives in ADPS16 quantum core-SVP at the chain's bound on v1's key of `2^19` ring elements (computed). For the binding route no published theorem gives Fiat–Shamir (DR-002). DR-013 (accepted) names the assumption, as SuperNeo does, against the actual verifier and the binding route's success event, and starts a proof. Lean proves the random oracle's escape bound (`OracleEscapeBound`, adapted from Ironwood), a uniform permutation's escape bound (`PermEscapeBound`), the capacity collisions (`CapCollisionBound`, specialized to v1 by `V1CapCollision`), that the sponge's calls are queries to the permutation's oracle (`SpongeOnPerm`), and that a step makes at most 177 of them at state width 0 (`V1LaneSpongeCalls`). Lean also proves the sponge's trace in DR-008's adding mode (`DuplexTrace`), that Chiesa and Orrù's BackTrack and LookAhead never err on a trace of a permutation with no capacity collision and that BackTrack keeps what it finds (`BackTrackUnique`), that after any adversary BackTrack at the sponge's own calls returns its root and blocks (`BackTrackHonest`), and that for Q ≤ q¹², BackTrack is stable outside a set of permutations whose share is bounded by the v1 collision term (`V1BackTrack`). The simulator of their proof (their sections 5.4 and 5.5), Lemma 5.1's bound, the experiment against the actual verifier, the challenges' bad sets and the forking step are not yet stated. Until they are, no number covers the non-interactive step (DR-013, decision 3 and Next) |
| DR-018's Assumption 1 (A1), that v1's non-interactive fold verifier is knowledge sound, with one error `ε` for every admitted adversary, even against a prover whose circuit computes Poseidon2 and the commitment. Since DR-027 that verifier is the stacked light fold below the cap, on the lane cube since DR-030, and v1 has no refresh | IVC knowledge soundness (`V1LaneKnowledge`, and with compressed final proofs `LaneFinalKnowledge` and `V1LaneFinalKnowledge`, through `IVCLemma17`) | A named hypothesis, `Assumption1`, taken with Lemma 17's composition premise `Closed`. The [v1 computational claims](formal/ProtogaLattice/Claims/Security/Open/Security.lean) instantiate admission and efficiency with finite machine control, a bounded random tape and an expected transition bound on each encoded input. Table-free polynomial recursive updates and bounded child-tape composition are proved in `RecursiveUpdate.closure`, `RecursiveUpdate.adaptive_runtime`, and `RecursiveUpdate.adaptive_child_bounded`. Constructing a compact fold extractor and proving end-to-end (A1) soundness for the deployed verifier remain open under DR-018's (A4). (A1) extends DR-013's assumption, and Lean states neither DR-013's transfer nor a derivation of (A1) from it (DR-013, Status). No number bounds `ε`, and Lemma 17's rewinding gives no concrete level at 64 steps, so the claim there rests on (A1) as a heuristic (DR-018, item 5) |
| Akita's knowledge soundness with the error `εAkita` (DR-028, section 7) | The compressed final verifier with Akita's openings (`LaneFinalRealSound`) and the IVC's knowledge with compressed final proofs and Akita's openings (`LaneFinalRealKnowledge`, `V1LaneFinalKnowledge`) | A named hypothesis, `AkitaKnowledge`, in the shape of SuperNeo's `FinalVerifier.AkitaKnowledge`, which its `FinalVerifier.real_soundness` takes as a hypothesis and its `FinalHistory.real_soundness` takes for one prover (SuperNeo's Lean at `b4e170d`). It says that for every prover with Akita's openings there is a prover of the game with ideal openings and the same `Q` queries whose probability of the target's event is at most `εAkita` lower. The event is an accepted run that the verifier in the clear rejects with every witness of its `U_n` and its last fresh instance, or a false history of a run. With ideal openings Lean proves the rest. The verifier's bound is `Q · error` (`LaneFinalSound`), with `error` at most `2^−120` at v1 for up to 64 runs, 128 claims (`CompressLaneError`), and each run's knowledge error is `(L − 1) ε + Q · error` (`LaneFinalKnowledge`), since the compressed final proof has no last fold (DR-033, item 6). No number bounds `εAkita`. One premise of Akita's extractor, that challenge differences are units, is proved (`AkitaRingUnits`). Akita's Fiat-Shamir proof is in the classical random-oracle model only, and Akita is unaudited (DR-028, Open). For SuperNeo's parallel Lean formalization of Akita's key30 schedule, fold, and extraction, see SuperNeo PR #296 (`5fd5f2ae`); `formal/tests/Meta/PremiseAudit.lean` adopts its fail-closed premise audit (credited in `NOTICE`) |
| The two-slot additive fold assumption: every fold has an extractor that costs its prover plus a fixed overhead (DR-041, Problem) | The earlier two-slot long-run theorem (`knowledgeSound_of_additive_fold`, `v1TwoSlotStepsAdditiveLongRun`) | A named hypothesis, `two_slot_additive_fold_knowledge`, which the status report tracks. Its class is over profiles and stages. `additive_fold_classes` proves it at a class with stages only through an extractor that writes one hardwired kernel vector (DR-049, section 6). No extractor that finds its output is known, and the known extractor rewinds. The certificate route of DR-041 does not take it |
| DR-041's certificate log, variant L: one random permutation shared by the certificates' transcripts and trees, with forward and inverse queries; the state and digest sponges are a different, fixed permutation | Long-run knowledge of the two-slot IVC (`V1CertifiedRunFirstFail`, `V1CertifiedKnowledgeSoundFirstFail`) | Proved in that model: below `2^-54` of the permutations at `2^64` queries and chains of at most `2^49` certificates a kind, the final verifier accepts while the extractor returns neither a valid history nor a collision of a fixed sponge on different in-range inputs. The error does not add over the certificates: their number enters through the verifier's query count. This is not a bound on accepting a false claim. Open: collision resistance of those sponges (`OpenSecurity.two_slot_sponge_collision`, which is stated for a fixed instance, so a machine that holds one collision breaks it), the extractor's cost (`OpenCost.two_slot_certificate_extractor`), the transfer from a random permutation to Poseidon2, and any relation between the certificates' tags and the other transcripts' tags. The final verifier checks every certificate, so it is not succinct: at chains of at most `bound` certificates it makes at most `2 · (5,634 · bound + 21,523,360)` permutation calls (`v1Compilers_certCalls`). Variant R, which verifies a certificate in each refresh circuit, is the next row |
| DR-041's variant R, a certificate verified in each refresh circuit. A refresh step runs the rest block and no step of the application (DR-046): a run on the schedule holds one rest witness at each refresh step, and a claim of n steps is read as n − `restCount` cap n steps of the application: a claim has a run on the schedule exactly when the application has a valid run of that many steps (`scheduledRun_iff_application`). For the ideal scheme this reading is a bound, the ideal error plus the share ε of the permutations on which the extraction is a collision of a fixed sponge (`V1RIdealApplicationSound`). For the deployed scheme it rests on the open transfer, which is assumed (`V1RTransferGivesApplication`, `V1RDirectCloseTransferGivesApplication`). Several lengths give one count, 65 and 66, or 4,289, 4,290 and 4,291 (`applicationSteps_same`), with no effect on soundness. For its ideal scheme: a uniform permutation σ for the certificates' transcripts and trees, with forward and inverse queries, and the fixed Poseidon2 sponge for the state hash and the pending, accumulator and export digests. For its deployed scheme: knowledge soundness of the scheme with one fixed Poseidon2 up to collisions of its fixed sponges, assumed outright. Nothing is inherited: the ideal scheme's theorem is evidence for the assumption and not a premise of it | Long-run knowledge of the two-slot IVC. The ideal scheme, whose final proof grows with the run: `V1RIdealSound`. The deployed scheme, whose final proof holds no exported certificate: `V1RComplete`, `V1RCompleteExplicit`, `V1RBridge`, `RDeployedSound`, `V1RVerifierCalls`, `V1RProofSize` | Proved for the ideal scheme, whose refresh circuits have no verifier block and whose final verifier is given every exported certificate: below `2^-54` of the permutations at `2^64` queries and at most `2^49` exported certificates a kind, the verifier accepts while the extractor returns neither a valid history nor a collision of the fixed sponge. The bound is above `2^-55` at every export bound. `2^49` a kind cover runs of at most `65 · 2^49` steps, not every run below `q`. The ideal verifier's own calls, between `2^62` and `2^63` at that bound, are inside the error, and that verifier is not succinct (`rIdealError_values`, `refreshCount_run`). This is not a bound on accepting a false claim. For the deployed scheme no probability is proved. Proved: a satisfying refresh assignment holds a certificate that verifies on Poseidon2 for the exported statement (`RDeployedSound`), completeness on Poseidon2 for every run on the schedule below `q` (`V1RComplete`), the call count of one final verification, the size of an accepted final proof, and that deployed acceptance with certificates that verify on Poseidon2 and open the export digests is acceptance by the certificate-checking verifier over the deployed systems (`V1RBridge`). One final verification makes at most 129,153,736 permutation calls with nine children and 129,153,838 with ten, on every claim (`V1RVerifierCalls`, `V1RVerifierCallsTen`). Of these, at most 129,152,006 are the certificate checks' and at most 637 the digests' on the fixed sponge, both query bounds of computations, and the verifier reads the fixed sponge through those digests and the last fold's verifier alone (`rClaimCalls`, `rDigestCalls`, `rAccepts_iff_with`). The remaining 1,093 or 1,195 are the last fold's verifier's, on every fold proof, a query bound of a computation too (`queryBound_foldM`). Each total is the query bound of one computation, `VariantR.verifierM`, which is the deployed final verifier: on every claim, `RAccepts` holds exactly when the proposition that it returns holds (`rAccepts_iff_verifierM`, `queryBound_verifierM`). It returns a proposition and not a Boolean, and the bound counts calls and not the work between them. The count is of the queries of `VariantR.verifierM` and nothing else. A program that runs the check also does the following, read from the definitions, and none of it is a counted query. (a) It derives the commitment key from the seed with SHAKE128: 17 × 2^20 ring elements (`deriveKey`, which the lattice final check `finalCheck` reads). (b) It runs the lattice decider on each of the two slot witnesses in full: the commitment equation A·w = cm, the claim rows and the norm bound (`laneDecide`). (c) It computes each kind's parameter digest, a Poseidon2 hash of the seed, the kind's whole constraint system and its layout words (`ppDigest`, read as the key `ppElems`). These are calls of the fixed sponge's permutation, and `VariantR.verifierM` takes the key as given. `VariantR.keyedVerifierM` computes the key first and is counted: the totals above and ⌊(n − 1)/12⌋ + 1 calls a kind for a digest input of n elements, 10 and the constraint system's words and the layout words (`queryBound_keyedVerifierM`, `V1RKeyedVerifierCalls`, `V1RKeyedVerifierCallsTen`). That term grows with the application's block. The constraint system's words are at most 170 and three for each term of the kind's rows and of the block's, where a row's terms are those of its four linear forms and one for each form's constant. So a kind's digest takes at most ⌊(179 + 3T + layout words)/12⌋ + 1 calls for T such terms (`length_ccsWords_rStepIVC_le`, `V1RKeyedVerifierTerms`, `V1RKeyedVerifierTermsTen`). T has no number for the reference block or any other: the size theorems of the step circuits count rows and columns, and a form's terms are not bounded by a constant, because gadgets return sums of their columns and add such sums with no row. The digest is a constant of the parameter set, so a verifier can compute it once and keep it. (d) It derives the sponges' tags with SHAKE256 (`Duplex.tag`). (e) It runs the fold verifier's sum-check and recombination checks (`laneHolds`, `laneRefreshHolds`). (f) It does the algebra of the compiled verifier and of the two hash deciders between their calls. (g) It compares the fresh instance's output with the state hash and checks that the step count is below q. The deployed final verifier never reads the exports, and a deployed claim accepted with no certificates is outside every theorem. An accepted final proof holds at most 419,573,410 elements of `ℤ_q` with nine children and 419,574,638 with ten, at any number of steps (`V1RProofSize`, `V1RProofSizeTen`), about 3.126 GiB at 8 bytes an element (computed). Its certificate part is at most 285,338,912 elements (`rFinalElems`), of which the two deciders' witnesses are 285,212,672. Both final verifiers reject a pending list longer than the cap. The accumulators and their witnesses are counted through injective encodings, a certificate field by field of its type and the lattice part through the two-slot scheme's encodings; no encoding of the whole proof is given. These numbers are constant in the sense that they do not depend on the run's length. They are not small, and the verifier reads the whole proof. The non-vacuity targets (`V1RIdealNonVacuous`, `V1RCompleteNonVacuous`) name a run on the schedule for each number of steps and the honest prover's claim for it. `V1RIdealHonest` gives an adversary of the ideal theorem within its query bound with nine children, and `V1RIdealHonestTen` with ten: a computation of at most 6,644,395,846,137 queries, below `2^43`, whose claim for a run of 66 steps the ideal final verifier accepts on every permutation. The claim holds one exported certificate of the light kind and none of the refresh kind, so it passes the first refresh of the light chain only. The count is 69 · 96,295,591,973: one starting accumulator and one certificate charged to each of the 66 steps, to the final proof and to each kind's default certificate (`rComputes_proveIdeal`). `V1RIdealHonestExtracts` and `V1RIdealHonestExtractsTen` state the ideal theorem of that same computation, for every choice of lattice layouts: the extractor returns a run on the schedule or a collision of a fixed sponge on all but a share below `2^-54` of the permutations, and they do not say that it returns the run. `V1RIdealHonestRun` and `V1RIdealHonestRunTen` add that the run is the only run on the schedule of 66 steps from its initial state, so on those permutations the outcome is the run's own witnesses or a collision of a fixed sponge, and the collision is not excluded. `V1RIdealHonestExact` and `V1RIdealHonestExactTen` say it of a second computation of the same claim, of at most 6,681,329,932,689 queries, below `2^43`: on all but a share below `2^-54` of the permutations the extractor returns the run's own witnesses, not a collision and not another run. That computation also recomputes, for each of the honest prover's 66 states and each kind, the fresh commitment of the certificate the state holds, 36,934,086,552 queries more, and the proof reads the honest codewords from those calls. For a computation of the honest claim without them the collision outcome is not excluded. The computation is shown to exist with the bound of recomputing every commitment, at most 96,231,021,892 calls a certificate (`rProveCalls`), which is not an efficient prover's cost. Hashing every leaf and every node of the two commitments of one certificate is 344,373,767 calls, so at that count `2^64` calls hold `2^35` such pairs and not `2^36` (`rCommitCalls`). That figure counts this prover's `commitM` alone and is no lower bound: the commitment to the zero word is computed within 22 calls in the fresh tree and 17 in an accumulator's (`V1RCommitZero`). Proved from below: a computation that returns, on every function on the sponge's states, the commitments to `k` words of `n` rows that all differ in their first 12 elements makes at least `k · n` calls, at the deployed tags, where each tree's leaf tag differs from its node tag (`V1RCommitLower`). So `2^64` calls of such a computation return at most `2^39` such commitments of `2^25` rows (`rCommitReach`). When the rows also differ in their first 12 elements from the zero row that pads a word and `k ≤ 2^200`, it makes at least `k · (6n + N)` calls in the fresh tree and `k · (n + N)` in an accumulator's, with `N = Σ_{l<16} ⌈n / 3^(l+1)⌉` the nodes that have a row below them (`V1RCommitLowerAll`). Words that meet these hypotheses exist for every `k ≤ 2^63` and `n ≤ 3^16` (`V1RCommitLowerAllMet`), and at `n = 3^16` the bound is met on them: `commitM` computes their commitments within `k · 279,803,686` and `k · 64,570,081` calls and no computation of that kind within fewer (`V1RCommitTight`). The bound is for a computation that is right on every function on the sponge's states and asks it forwards only. It is not a bound on the adversaries of `V1RIdealSound`, which query a permutation in both directions and whose claim has to be accepted on a share of the permutations only. Nothing is proved about the number of certificates of an accepted claim. The `2^49` exported certificates a kind are the range of a bound on adversaries, and the honest prover written here stays far below it by its own count. Open and assumed by no theorem: knowledge soundness of the deployed scheme (`OpenSecurity.two_slot_recursion_transfer`). Despite its name it transfers nothing: it states that knowledge soundness outright, up to collisions of the fixed sponges, with a free `ε` that is tied to no bound of the ideal scheme. Its experiment samples a 32-byte seed that is in the parameter words of every tag of a fixed sponge, and the tapes of the adversary and the extractor. It takes that the state hash has at least one output element and that `q ≤ 2^64`, and its collisions are between inputs that the scheme's sponges absorb. `V1RTransferPremises` proves that its hypotheses hold together at the seed-keyed v1 instance with one error for all seeds, which is non-vacuity of the hypotheses and neither a proof of the proposition nor an assumption. At that instance, for every block that fits, the proposition holds exactly when ε is not negative, the attack profile admits an honest machine (`V1RDeployedHonest`) and its bound holds, which `V1RDeployedKnowledgeSound` writes out (`V1RTransferGives`). That is an equivalence of two unproved statements and proves neither. Fixed before the adversary are the family of instances, the encodings of claims, a bound on the claim's steps, both machine profiles and Poseidon2, which is never sampled. The deployed instance of every v1 target has the seed in its parameter words (`AtDeployed`), and for a deployment, which fixes its seed, the bound is an average over seeds. It is the heuristic step of recursive proof composition and cannot be proved in the random permutation model because the circuit computes the permutation, and the ideal and deployed schemes have different refresh circuits and equation systems. Also open: collision resistance of the fixed sponges over the same sampled seed (`OpenSecurity.two_slot_ideal_sponge_collision`); and the ideal extractor's cost (`OpenCost.two_slot_ideal_extractor`). The certificates' five tags are fixed at the deployed instance (`rCertTags`), and `V1RTagSeparation` proves that the five capacities a kind's certificate hashes start from differ from each other and from the capacity of the state, digest, pending, accumulator and export sponges and of the fold transcripts, by the hash's index in the third capacity element. Each kind's certificate transcript starts from its own capacity, with the kind's element in the fourth, in the compiled steps, the refresh circuit and the final verifier (`VariantR.KindsSeparated`). Both statements are of the states that the hashes start from: nothing is proved of a later state, the two kinds share the four tree capacities, and no theorem says that a certificate accepted for one kind is rejected for the other. With nine and with ten children the honest prover is a function with no chosen witness in its data (`V1RCompleteExplicit`, `V1RIdealCompleteExplicit`, `V1RCompleteExplicitTen`, `V1RIdealCompleteExplicitTen`), checked by an audit. `#audit_explicit` (`tests/Meta/ExplicitAudit.lean`) walks every constant that the data of both provers reaches outside proofs and propositions: through this package, Mathlib, the other pinned dependencies and the toolchain, down to constructors and recursors. Types and proofs are not walked. It checks that none of those constants returns a witness of an existence statement or an element of a type known only to be nonempty. That is what "no chosen witness in the prover's data" means here: each value in the final proof is built from the prover's arguments by constructors, recursors and arithmetic, and none is taken from a proof that one exists. It does not mean that the prover runs. The provers do decide propositions by the excluded middle, in one place: the polynomial arithmetic of Mathlib builds finitely supported functions through `Finsupp.single`, `Finsupp.zipWith` and `Finsupp.onFinsetSupport`, which decide classically whether two exponents are equal and whether a coefficient is zero. The audit allows a classical decision inside those three definitions and nowhere else, and the list is pinned for both provers (`#audit_classical_arithmetic`). No definition of this package is exempted. The audit refuses the provers of `V1RComplete` and `V1RIdealComplete`, and `tests/Meta/ExplicitAuditNegative.lean` pins that it refuses a witness taken through `Set.Nonempty.some`, `Function.extend`, `LinearEquiv.ofBijective` or `Finite.equivFin`, and the least element that `sInf` finds in a set of naturals. The step's code is built from the encoder alone (`LinearCode.extendOnCube`). It is a function and not an executable program, and no theorem gives its running time. Every limitation of variant R is listed once, with the Lean name that shows it, in the section "Limitations of variant R" of `formal/ProtogaLattice/Claims/README.md`. The ideal theorem takes nothing from the lattice fold |
| Akita's knowledge soundness with the error `εAkita`, for the slot game of variant R (DR-043, section 3; DR-028, section 7) | The compressed slot check, which puts one compression argument in place of the two lattice slot witnesses of variant R's final proof (`V1RSlotCompression`, `V1RSlotCompressionTen`, `TwoAccumulator.slot_compression_knowledge`) | A hypothesis in the shape of `AkitaKnowledge`, written as `OpeningKnowledge` at `SlotCompression.game` for the event `SlotForged`: the verifier accepts a lattice running instance that no slot witnesses make pass the two-slot final check. It is the previous Akita row's assumption made for one more game, and not a new kind of assumption. With ideal openings Lean proves the rest: a prover with `Q` queries wins with probability at most `Q / 2^121` at the deployed instance with 9 and with 10 children, at table bounds of at most 9,472 and 9,600, and with Akita's openings at most `Q / 2^121 + εAkita`. No number bounds `εAkita`. Akita's extractor rewinds in the classical random-oracle model, so `εAkita` is a computational term of its own, and no theorem adds it to the permutation-query bounds of variant R. This is defence in depth: `V1RIdealSound` does not read the lattice final check, and no probability is proved for the deployed scheme with or without the argument. Completeness is proved at the level of the claims only. The argument's size is not measured at this shape, and nothing is implemented in Rust |
| DR-044's direct close of variant R, a final verifier with no tail certificate and no lattice witness. For its ideal scheme: a uniform permutation σ for the certificates' transcripts and trees and for the two spot-check deciders, with forward and inverse queries, and the fixed Poseidon2 sponge for the state hash and the pending, accumulator and export digests. For the deployed step circuits: knowledge soundness with one fixed Poseidon2 up to collisions of the fixed sponges, assumed outright | The final proof of the two-slot IVC that a later Akita argument compresses. The ideal scheme: `V1RDirectCloseSound`, `V1RDirectCloseIdealComplete`. The deployed circuits with the clear verifier: `V1RDirectCloseComplete`, `V1RDirectCloseVerifier` | Proved for the ideal scheme: with 134 opened positions a kind, below `2^-54` of the permutations at `2^64` queries and at most `2^49` exported certificates a kind, the verifier accepts while the extractor returns neither a valid history nor a collision of the fixed sponge. The bound is above `2^-55` at every export bound, and at 133 positions it is above `2^-54` (`rDirectError_values`). This is not a bound on accepting a false claim. Proved for the clear verifier: completeness on Poseidon2 for the honest prover as a function, that it is one counted computation of at most 1,403,359 permutation calls, and that an accepted proof holds at most 287,366,797 elements of `ℤ_q`. Open: knowledge soundness of the deployed circuits with this verifier (`two_slot_direct_close_transfer`, whose hypotheses `V1RDirectCloseTransferPremises` proves at the deployed instance), collision resistance of the fixed sponges, and the extractor's cost. The final verifier does not run the last lattice fold and decides neither lattice accumulator. Under the direct close nothing that the final verifier accepts depends on the lattice commitment. A fold verifier whose accumulator is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone. The scheme as closed this way is hash-based, with a lattice fold that gives no assurance, unless the optional slot check of DR-043 is added. The final proof holds up to 129 assignments in the clear, so nothing is zero knowledge. The call count leaves out the evaluation of the constraint system on those assignments. The Akita argument that wraps this verifier is the next row's. Nothing is implemented in Rust |
| Akita's knowledge soundness with the error `εAkita`, for the compression game of the direct close (DR-045, section 4; DR-028, section 7) | The interactive table games that model the planned Akita-compressed final output; no final output is defined (`V1RDirectCloseCompression`, `V1RDirectCloseCompressionTen`, `V1RDirectCloseCompressionDeployed`, `TwoAccumulator.direct_close_compression_knowledge`) | A hypothesis written as `OpeningKnowledge` at `DirectCloseCompression.game` for the event `CloseForged`: the verifier accepts a statement that has no clear claim accepted by `DirectCloseAccepts`. It is the earlier Akita rows' assumption made for one more game. With ideal openings Lean proves the rest for a setup of the game: a prover with `Q` queries makes the verifier accept two tables whose clear claim the clear verifier rejects with probability at most `Q / 2^119` at the deployed instance with 9 and with 10 children, and with Akita's openings at most `Q / 2^119 + εAkita`. In this game and the compact game the opened positions are the spot-check decider's own draw from the whole message, and the verifier's view holds them: these are games of a verifier that is given the positions, and the step to a verifier that holds a commitment is inside the hypothesis. The game with drawn positions of DR-045, section 10 (`DirectCloseCoin.game`, `V1RDirectCloseCoin`, `V1RDirectCloseCoinTen`, `TwoAccumulator.direct_close_coin_knowledge`) removes that step from the hypothesis: the verifier draws the positions as coins after the first message, the spot check is a count for one fixed word, at most `2^-121` for both kinds at 134 positions, and the game concludes the relaxed predicate `DirectCloseRelaxed` and not `DirectCloseAccepts`, with the same `Q / 2^119` and `Q / 2^119 + εAkita`. No theorem compiles its coins by Fiat–Shamir; grinding over first commitments is the factor `Q`. No number bounds `εAkita`. Akita's extractor rewinds in the classical random-oracle model, so `εAkita` is a term of its own, and no theorem adds it to the permutation-query bounds of variant R. For the ideal step circuits and a register on every permutation, the game's bound and the ideal direct close's are one inequality in one experiment over a uniform permutation and the coins: `queries / 2^119 + rDirectError` (`V1RDirectCloseComposed`), and `queries / 2^119 + rCoinError` for the game with drawn positions (`V1RDirectCloseCoinComposed`), each second term below `2^-54`. That experiment's event covers provers whose output carries certificates that verify; it is not a bound on accepting a false statement, and its register is idealised, since the deployed register is on fixed Poseidon2, where the statement is the open proposition. For the game with drawn positions the event no longer asks that the declared word is the word under the root. The first message of the game carries a list of the experiment's permutation queries, which is not sent, and the declared word is the word read from that list under each accumulator's root (`wordUnder`, `DirectCloseCoin.withLog`). The bound covers runs with legal positions (`Interaction.Restores` with `DirectCloseCoin.LogLegal`): the list is a prefix of the queries asked so far, and each root is the digest of a listed output or a child of a listed input (`RootFixed`). For every such run the word is the word under the root (`DirectCloseCoin.restores_anchored`). Legality restricts the experiment that those theorems take, and the second condition is no consequence of the first. Every state-restoration prover of the game without the list lifts to such a run (`DirectCloseCoin.lift_preserves`, `TwoAccumulator.direct_close_coin_lift`): the lift records the queries asked when an opening is first named and asks one forward query for each root (`rootFixed_touch`), with the same restorations and at most `2 · (restorations + 1)` more queries, and it is accepted with any property of the output, the two tables and the drawn elements at least as often as the prover. The composed bound for every prover is the bound for its lift (`coin_composed_knowledge_every`): the extractor reads the lift's queries, and the part of `CoinExtractionFails` that reads the queries does not pass between a prover and its lift in either direction, so the prover's acceptance with valid certificates is bounded by the lift's event plus the probability that the extractor succeeds on the lift's queries (`coin_certified_knowledge_every`). Over a uniform permutation those theorems take one setup's data whose register binds on every permutation, and no setup with an accumulator is exhibited that does. With Akita's openings the hypothesis is `OracleRestoreKnowledge` in place of `OracleOpeningKnowledge`, where the experiment with ideal openings that is assumed of the Akita argument must itself be such a run on every permutation, or `LiftedOpeningKnowledge` (`coin_composed_knowledge_real_every`), which asks any state-restoration prover of the game without the list and compares the real prover with the event of that prover's lift. For the deployed circuits `V1RDirectCloseCompressionDeployed` and `V1RDirectCloseCompactDeployed` take three hypotheses, the open proposition, Akita's opening knowledge and a setup that no theorem constructs, and their two conclusions are about two experiments that no theorem links. Under the direct close nothing that the final verifier accepts depends on the lattice commitment. A fold verifier whose accumulator is never decided binds nothing. The proved and the heuristic security both rest on the hash certificates and Poseidon2 alone. The scheme as closed this way is hash-based, with a lattice fold that gives no assurance, unless the optional slot check of DR-043 is added. A setup is constructed for the game with drawn positions alone. For a claim with no hash accumulator it is (DR-045, section 11; `rRegisterSetup`, `V1RDirectCloseSetup`, `V1RDirectCloseSetupTen`): the statement, both depths and one table of cells of `ℤ_q`, with a register of the kinds' shared step lanes, the closing lane with no opening and the clear check of the step count and the depths. Its binding is proved, so at this setup's game the verifier accepts two tables whose clear claim `DirectCloseAccepts` rejects with probability at most `Q / 2^119` on any `O`, and `Q / 2^119 + εAkita` under `OpeningKnowledge` at that setup's game, and `V1RDirectCloseSetupDeployed` and `V1RDirectCloseSetupDeployedTen` have two hypotheses and no setup among them. At this setup the hypothesis `OpeningKnowledge` asks of Akita a strategy of the game with ideal openings whose first message is the statement alone and which, after the positions and the consistency point are drawn, sends both depths and a table of `2^wVars` cells with values in the base field `ℤ_q`; no theorem proves that Akita's extractor returns one. In `V1RDirectCloseSetupDeployed` the experiment and its winning probability are bound variables, any type and any function, so its second conclusion is the transfer inequality for every experiment and has no content until an experiment of Akita's opening is given for them. The honest run has no hash accumulator up to 65 steps (`honest_early`), and the verifier of this setup's game accepts: every claim with a final proof and no hash accumulator that `DirectCloseAccepts` accepts and that fits the shape is accepted with probability 1, on a transcript whose clear claim is the claim with each step's witness as its slot reads it, and the honest prover's claim of a run on the schedule of at most 65 steps is accepted as it is (`V1RDirectCloseSetupComplete`, `V1RDirectCloseSetupHonest`, `V1RDirectCloseSetupNonVacuous`, each with a twin with 10 children). For a run past its first refresh a setup is constructed on the fixed Poseidon2 alone (DR-045, section 12; `rAccSetup`, `V1RDirectCloseAccSetup`, `V1RDirectCloseAccSetupTen`): the first message holds each accumulator with its message and coefficients and a declared word, and the register adds the closing lane with 134 openings a kind and the linear claims of the check on each accumulator's two tables. Its binding is proved, so the verifier accepts a transcript that lacks the relaxed predicate `DirectCloseRelaxed` on Poseidon2 at its drawn elements, or is not spot-checked against the declared word, with probability at most `Q / 2^119`, and `Q / 2^119 + εAkita` under `OpeningKnowledge` at that setup's game, and `V1RDirectCloseAccSetupDeployed` has two hypotheses and no setup among them. Its target is the relaxed predicate with the spot check and not `DirectCloseAccepts`. No row of its register binds the declared word, which the prover names in its first message, so of an accepted transcript the bound gives that the first table's message satisfies each accumulator's claim and that each root opens to that message's codeword at the 134 drawn positions, and nothing of the other leaves; nearness to the word under the root needs the declared word anchored to the root. For the same setup with a list of queries in the first message, a run with legal positions has the word anchored on Poseidon2 but for `Q / 2^119` (`V1RDirectCloseAccSetupAnchored`), and over a uniform permutation the extractor fails on an anchored transcript with probability below `2^-54`, at the ideal step circuits (`V1RDirectCloseAnchoredExtraction`). No theorem joins the two halves: the only step not proved is replacing the uniform permutation by Poseidon2 inside the one event `AnchoredExtractionFails`, and on one fixed permutation that bound does not hold for every experiment. Both halves are stated for one experiment at one instance, the lift of any state-restoration prover at the ideal step circuits, with Poseidon2 as a permutation of the blocks of `ZMod q` (`Poseidon2.Pinned.fieldPermutation`, whose forward map is `Duplex.poseidonZ`): on Poseidon2 the lift has `CoinExtractionFails` with probability at most `restorations / 2^119` plus that of `AnchoredExtractionFails` on Poseidon2, and that last probability is not bounded (`V1RDirectCloseAccEvery`, with a twin with 10 children). For the prover's own event the claim is one with no valid run of the application of the claim's steps less its refresh steps (`NoValidRun`), and the two terms on Poseidon2, that of `AnchoredExtractionFails` and that of the extractor returning a collision of a fixed sponge (`CoinCollisionExtracted`), are bounded by no theorem and by no stated assumption. A seeded proposition assumed a bound on the mean of their sum over a uniform 32-byte seed for a machine-bounded prover. It is deleted (DR-048): its class of provers was over injective codes of the game's moves, which do not exist at the table game of v1 (`rAccSetup_no_move_code`), so it held there of no prover, and with a class that is not empty it is expected false. The seed is in the parameter words of every tag of the family (`V1RDirectCloseAccSeededPremises`). The soundness of the table game of the deployed register is stated outright as the open proposition `two_slot_direct_close_compressed_transfer` (DR-048), for machine-bounded provers over a sampled seed, at codes that the statement names. At v1 the codes are the canonical ones of DR-049 (`v1Codes`, `V1RDirectCloseCompressedTransfer`), which read every prover whose main table is zero from cell `2^29` on, and the proposition bounds those provers. No proof of a bound on the two terms is possible while the closing lane arithmetises Poseidon2. The form with no seed and no machine, `two_slot_direct_close_poseidon_terms`, is dropped: one strategy tree that holds a collision of a fixed sponge refutes it (`DirectCloseCoin.terms_false_of_one_tree`). It is an assumption of the kind of `OpenSecurity.two_slot_recursion_transfer`. A proof over a uniform permutation would have to program the answers that the extractor reads, and the nodes of the paths are computed inside the lift and are not answers to the verifier's queries. It is stated for strategies at one fixed instance with no seed and no machine, so a strategy that holds a collision of a fixed sponge is among them and no theorem says for which ε it holds; it is proved at ε = 2 alone. That setup is not a setup on every permutation, so the one-experiment bound does not cover a run past its first refresh. At that setup `OpeningKnowledge` asks of Akita a strategy that sends, before the coins, each accumulator's instance, message and coefficients and a declared word, and after the positions and the consistency point both depths and a table of `2^29` cells of `ℤ_q` whose first-table cells are those of the first message; no theorem proves that Akita's extractor returns one. `V1RDirectCloseAccSetupExists` and `V1RDirectCloseAccSetupExistsOne` say that the type of setups has a member, which a setup with an empty main message also is, and are no evidence of binding. Completeness is proved at the level of the claims, for the first game's run under `RegisterComplete`, which is proved for no setup, for the constructed setup's run with no hash accumulator from the clear final verifier's acceptance, as above, and for the setup past the first refresh, on Poseidon2, from the clear final verifier's acceptance and the condition that each accumulator is of a hosted kind and has as root the commitment to the codeword of its message (`V1RDirectCloseAccSetupComplete`). The honest prover's first message declares that codeword and its main table opens it at the drawn positions, so the claim's own paths are not read, and the accepted transcript's clear claim is the claim with the honest paths at the drawn positions and each step's witness as its slot reads it, with the relaxed predicate and the spot check. The honest final proof of every run on the schedule of fewer than `q` steps meets the condition, with an accumulator of the light kind from 66 steps and one of the refresh kind from 4,291, so the verifier of that setup's game accepts the honest run with probability 1 at a shape that hosts its accumulators (`V1RDirectCloseAccSetupHonest`, `V1RDirectCloseAccSetupNonVacuous`, each with a twin with 10 children). For an accepted claim that is not the honest run's the condition on the roots stays a hypothesis, since the clear final verifier checks 134 paths a kind, and in the game of that setup the word that the spot check reads is still the one the prover declares. In the game with the list the honest experiment past the first refresh is a run with legal positions that the verifier accepts with probability 1 (`V1RDirectCloseAccLoggedHonest`, with a twin with 10 children), built for one oracle that answers forward queries by Poseidon2, with 72 restorations (`V1RDirectCloseAccLoggedHonestWithin`, with a twin with 10 children). Not proved: that the word read from the honest list is the honest codeword, which needs that the honest tree's calls hold no second preimage of a digest under Poseidon2; `εAkita`; the Fiat–Shamir compilation of the drawn coins; and the probabilities of `AnchoredExtractionFails` and `CoinCollisionExtracted` for the lift on Poseidon2, which no theorem and no stated assumption bounds: the seeded proposition on them is deleted (DR-048). The compact game has no theorem that its run accepts the honest prover. Nothing is zero knowledge. Outside the opening the output is 985 elements of `ℤ_q` for one step, 1,533 at 65 steps and 4,499 past the first refresh, as the game sends its messages; with measured openings one step is about 77.6 KB by that count and longer runs are above 80 KB. The compact game of DR-045, section 9 (`DirectCloseCompact.game`, `V1RDirectCloseCompact`, `V1RDirectCloseCompactTen`, `V1RDirectCloseCompactDeployed`, `TwoAccumulator.direct_close_compact_knowledge`) shows the same five parts of the same two tables under the same hypothesis, stated at that game, with the same bounds `Q / 2^119` and `Q / 2^119 + εAkita`; it sends 479 elements for one step, 601 to 605 before the first refresh and 903 or 1,127 past it by the compact count; the constructed setup past the first refresh sends 4 more, 907 or 1,131 (`accRegisterShape_elements`), of which the 208 elements for `α`, `τ` and `η` of each instance are carried from the compact count and not proved of the setup. With measured openings that is about 73.6 KB for one step, about 78.8 KB up to 7 steps, 79.7 to 80.6 KB at the cap before the first refresh, and 82.7 to 84.4 KB past the first refresh by the constructed setup's count, so runs past the first refresh stay above 80 KB by 2.7 to 4.4 KB. For the compact game the field part of the setup and the true rounds of the bundled sums are proved at the deployed instance (`rCompactField`, `rCompactBundle`); its batch and its register's binding are not constructed. Every total here, the one-step totals included, is the count of a specified layout plus a measurement of Akita's commitments and opening alone, on synthetic dense tables, on a probe branch. No argument is measured as a whole, and nothing is implemented in Rust |
| Four propositions for the final verifier of the direct close (DR-050): the table game's soundness (DR-048), a two-checkpoint variant of the opening assumption, Fiat–Shamir at fixed Poseidon2, and a lift from provers of the committed game to provers of the table game | A conditional end-to-end bound for the final verifier of the direct close of the two-slot IVC, which is parametric in the commitments and the opening argument; no final output exists (`direct_close_final_composition`, `v1_final_composition`; for truncated tables as commitments `truncated_final_composition`, `v1_truncated_final_composition`) | Four named hypotheses, none proved in general. `DirectCloseCompressedSound` (at v1 `V1RDirectCloseCompressedTransfer`) is the assumption of DR-048. `two_checkpoint_opening_assumption` is not Theorem 10.45 of ePrint 2026/1983: the second commitment comes after the first coins and the conclusion reads the accepted path, so it is an extension that needs a cryptographer's review. `fiat_shamir_fixed` is a heuristic: over a uniform permutation the step is a theorem (`Committed.final_uniform_le_sim`), which the bound does not use. `explained_path_lift` is an unfinished proof, not an assumption: the lifted prover must send a first table before the first coin, and rewinding finds the table only after coins. Its structural part is a theorem for every commitments and opening argument (`DirectCloseCoin.fine_explained_aligned`), and the open part alone is `aligned_path_lift` (`explained_path_lift_of_aligned`). With them Lean proves that a machine admitted by a profile makes the final verifier (`directCloseFinalVerify`) accept a claim with no valid run of exactly `steps − restCount` application steps with probability at most `slack · ((n + 1)(εopen + ∑ es) + δsetup + δ attackC n + ε m + lifterr) + fserr`, over a uniform 32-byte seed and the machine's tape; at the v1 sizes `∑ es = 72 / 2^119`. Here `n` and `m` bound restorations, not queries to the permutation and not the statement's step count. Each of the three new propositions holds at errors 1 and has lemmas that refute it at degenerate parameters; the refutations by a bad opening argument are about a toy protocol or are conditional (DR-050, sections 2, 4 and 6). The parameter list has a concrete inhabitant at v1 only at errors 1, with an opening argument that accepts everything and a machine that breaks the verifier with probability 1 (`v1_final_parameters_inhabited`, `v1_final_break_occurs`); a bound below 1 alone is no milestone, since a verifier that accepts nothing has all four proved at `72 · 2^−119` (`v1_rejectAll_bound`). The milestone is `DirectCloseFinalMilestone`: a complete opening argument, an accepted honest proof, a machine within the attack profile that prints one, codes of the table game whose decoder reads every move within the verifier's bounds (`Restorer.Codes.Faithful`), an honest family in the class of each game, the four propositions with the lift at the map of the two trees (`direct_close_aligned_lift`), a claim with no valid run at every seed, and the bound at most a named target error below 1 (DR-050, sections 8 and 9). `Faithful` constrains the decoder alone: codes that read a breaking move from a string with a key only are faithful and make the table game's bound a bound on printing the key (`keyedCodes_faithful`, `keyed_table_zero`). So the generic milestone is a statement about the game only at codes that are named, and at v1 the codes of the table game are fixed to the canonical ones (`V1FinalMilestone`). The milestone does not hold with no restoration, where every claim has a valid run, or where a machine within the attack profile breaks the verifier with probability 1 (`not_milestone_zero`, `not_milestone_of_valid`, `not_milestone_of_breaker`), and it holds at every larger target (`milestone_target_mono`), so its security level is the target it is stated at. At v1 the claim with no valid run is a claim of no step between two states (`v1_nontrivial`); no claim of one step or more is shown to have none. A profile with no control, codes cut down to make the table game's bound hold at 0, and maps that keep nothing each made an earlier form hold with no content (`fiat_shamir_fixed_of_no_control`, `direct_close_table_zero_of_cleanCodes`, `aligned_path_lift_cut`) and are excluded (`not_milestone_of_no_control`, `not_milestone_of_cleanCodes`). For a verifier that accepts an honest proof, one instance has two of the four proved: with truncated tables as commitments and the clear check as the opening argument, the opening assumption holds at errors 0 and the lift at error 0 (`v1_truncated_opening`, `v1_truncated_lift`), a codec exists, the argument is complete and the verifier accepts a proof for a run of every length `1 ≤ n < q` at the reference block (`v1_truncated_codec_exists`, `v1_truncated_complete`, `v1_truncated_verify_accepts`). Its bound `slack · ((n + 1) · 72 · 2^−119 + ε n) + fserr` and its milestone are conditional on the table game's soundness and on `fiat_shamir_fixed` at the codes `truncatedCodes` (`v1_truncated_final_composition`, `v1_truncated_milestone`), and on numbers that are not named, so no instance with a bound below 1 is proved for a verifier that accepts an honest proof. The milestone of that instance at v1 takes two unproved premises about honest machines, for every accepted family of provers of the committed game with at most `n` restorations (`v1_milestone_of_prints`): a machine within the attack profile that prints an accepted honest proof (only a table of `2^256` proof strings is shown, `v1_truncated_honest_printer_exists`), and a machine within the profile of the two classes that prints, at the canonical codes, the image of that family under the map of the trees. The honest families of the two classes follow from the second. One such family is a definition, `v1Honest`, a function of a valid run at each seed, with 72 restorations (`v1Honest_honest`, `v1_milestone_of_honest`): each message is named, and the family is no computable object: the main table is `Classical.choose` of an existence statement (`accMain`), the final proof that the first table is read from holds certificates chosen from existence statements (`rCert`, `rDefaultCert`), and the setup defines the bundled claims' round polynomials by `Exists.choose` (`accBundle_exists`). No machine is built that prints it. That instance sends the tables and is not succinct. Its whole soundness error is the table game's soundness, which is the full soundness of the interactive final proof at fixed Poseidon2 for a machine profile that is not named; it has no security content beyond that assumption and the Fiat–Shamir heuristic, and its value is that the composition is consistent in form for one complete verifier. Of its opening argument only completeness and `Reads` are proved. Its honest proof string and the `z0` of its statement come from existence statements and are not explicit objects. The class of committed provers at `truncatedCodes` leaves provers out (`truncated_class_excludes`); every path the committed verifier accepts is at a position those codes keep, so a family of provers confined to kept positions is accepted at least as often (`truncated_accepted_kept`, `truncated_confined_share`), which is a statement about provers and not about machines. A table-game break that a prover can ensure against every coin gives a proof string that breaks the final verifier (`truncated_final_breaker_of_ensure`); no converse is proved for a prover that wins with probability below 1. At a fixed permutation every fixed family is printed within some profile, so the table game's soundness and `fiat_shamir_fixed` can hold only at profiles too small to hardwire a break, and no profile is named. An earlier version of the statement was vacuous, because the committed game had no proof codec (DR-050, "The first version was vacuous"); a codec now exists (`v1_final_codec_exists`). The committed protocol is `DirectCloseCoin.fine`; an accepting strategy of the table game within the size bound is one of the protocol with ideal openings (`DirectCloseCoin.fine_ideal_canEnsure`). The opening argument, both commitments, the key, the proof codec and the codes of the committed game are parameters. No final output is built, the sizes are counted and not measured, completeness is given a complete opening argument and an accepting table game (`v1_final_complete`) and is instantiated at the reference block for runs of every length `1 ≤ n < q` and every complete opening argument (`v1_final_verify_accepts_every`), and nothing is implemented in Rust |
| Runs of at most 64 steps | The IVC's run | Lean proves extraction backwards deterministically, every node's binding break bounded, over a run of at most 64 folds from the zero accumulator: a node with `j` folds below it at most `6T(8192 + 128 j)`, so every node at most 12484608 and within 16777216, and the witness at `8192 + (64 − d) · 128` at depth `d` (`V1LaneFoldChain`). For the IVC, `V1LaneKnowledge` proves knowledge soundness in Lemma 17's shape at v1 from (A1) and `Closed`, for every application block that fits, at the one size Lean emits, `2^19` (DR-030, DR-033). For every admitted adversary whose claims take at most `n` steps, `n` stages of efficient extractors leave at most an `n ε` share of its tapes and coins with an accepted claim and no valid extraction. A valid extraction is the application's witnesses of the run, a collision of the state hash or a Module-SIS solution at 16777216. Without (A1) nothing probabilistic covers a run, since nesting one step's binding-route extractor in the next multiplies the cost at every step (inferred, DR-002). The IVC verifier is proved to accept exactly what HyperNova's Construction 2 accepts over v1's step (`V1LaneVerifyAccepts`, in `LaneIVCTargets`), and at v1 every honest run of at most 64 steps (`V1LaneComplete`). It rejects a longer run (`SPEC.md`, Algorithm 5) |
| DR-008 models the Poseidon2 permutation as ideal, and DR-011 models SHAKE128 as a random oracle. For the IVC, the state hash is collision resistant, DR-018's (A2) | The transcript, the key and the IVC's state hash | For a public v1 gamma address, comparing one oracle reply to the locally computed duplex value succeeds with probability one on deployment and exactly 1/q² for an independent uniform entry (`HistoryExtraction.gamma_public_comparison`). The ideal gamma retry bound therefore needs a transfer specific to protocol success. Lean's Fiat–Shamir theorems hold for every hash (`LaneHash`). A collision of the state hash is an output of `V1LaneKnowledge`'s extraction, and `V1LaneStateHashBinds` (in `LaneIVCTargets`) makes it a collision of DR-008's sponge on two different inputs or of the accumulator digest on two different accumulators. On the framed A2 wire, one collision evidence string exists for every seed, with both counters and hash-key fields zero (`PrimitiveSecurity.state_hash_profile_limit`). Because `laneAccDigest` is unkeyed across seeds, a non-uniform affine-time TM2 wins even the keyed structured state-hash game with probability one across all 256-bit seeds without a per-seed lookup table (`PrimitiveSecurity.keyed_structured_polytime_limit`, `PrimitiveSecurity.keyed_hash_polytime_limit`, `PrimitiveSecurity.keyed_structured_branch_split`). For the checked kind-14 reporter’s canonical collision encoding, 1,554,732 control units and a time allowance of `n + 2` suffice for success one in the primitive game (`ClearFile.accumulator_report_limit`). These counting proofs neither compute colliding inputs nor show they arise in an accepted history. `PrimitiveSecurity.keyed_break_zero_on_state_branch` proves that this bypass has probability zero on the seed-keyed state branch, and `PrimitiveSecurity.compact_split_keyed_history` assumes a budgeted keyed-state bound. For each admitted attacker, a single admitted extractor must bound its probability of missing a report and its probability of returning a valid, reached accumulator collision from that attacker’s accepted statement. For the checked kind-14 extractor, `ClearFile.seeded_reached_accumulator` charges only reached collisions at iteration two or later, and `ClearFile.reached_accumulator_fold` recovers its checked fold openings. `ClearFile.seeded_prefix_descent` follows each accepted shorter file and charges the frequency at which a reached collision emits a rejected child. Quantitative bounds on that rejection frequency, replay loss and the deployed primitive advantages remain open. [A2 resource limit](formal/ProtogaLattice/Claims/Security/Primitives.lean) |
| The statement digest `pgl/pp` binds the key and the CCS | Strong Fiat–Shamir (DR-007 item 1): the challenges depend on the relation through `pp` | Proved up to a collision of DR-008's sponge, for setups of any shapes whose CCS words lie below `q`: the CCS's encoding is injective and begins with its shape, so two seeded setups with the same digest are the same seed, `κ`, `m`, shape and CCS, or the sponge collides (`PPBindsSetup`). For the golden circuit the word bound is a compiled `#guard`, not a theorem: the kernel does not reduce the circuit's generator. The IVC's verifier derives `pp` itself from `F'`'s decider key (`LaneIVC.pp`; DR-011, accepted), as Rust's seeded setup does (`LaneSetup::new`). The `lane_fs/` vectors and the `lane_run/` runs use explicit keys and carry fixed bytes for `pp`. The golden run of `lane_golden/` derives its key and `pp` from a seed, as `F'`'s package does. Since DR-014 the CCS's words end with its state width, so `pp` binds the public columns too |

The [submitted-proof checks](#submitted-proofs) cover the direct W23 and folded ordered
verifiers. The [archived W24 extraction theorem](paper/decisions/DR-056-local-proof-replay.md#archived-proofs)
applies only to its pinned model. The joint soundness results still require their
[stated assumptions](formal/STATUS.md).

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
  `formal/scripts/check_paper2.sh` against pinned `formal-math` `487d5598`, in the [scheduled comparator](.github/workflows/lean-comparator.yml).
  `formal/scripts/check_formal_math_tm2.sh` separately checks its word-RAM-to-Mathlib-TM2
  simulation theorems. At `δ = 2⁻¹⁰⁰` and dimension 1,088, that reduction's SIVP approximation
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
  (computed, DR-033). v1 keeps κ = 17.
- **Poseidon2's parameters** (`poseidon2_params.py`): the round numbers for `x^7` from the
  reference's security rules, reproduced on published instances, ePrint 2026/1905's bound, which
  needs 19 partial rounds where the rule gives 22, DR-026's constants for `q` from the reference's Grain LFSR, and the
  reference's conditions on SuperNeo's diagonal, which `vectors/poseidon2/v1.json` pins with
  the constants. It also checks that DR-007's printed parameter words are the
  ones the transcript checks use.
- **Recursion costs** (`recursion_costs.py`, `merged_costs.py`), estimates by construction, of
  DR-030's step on the lane cube.
- **DR-030's cost model** (`hybrid_costs.py`), for the hybrid encoding. It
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


The [paper workflow](.github/workflows/paper.yml) lists the calculations checked in CI.

## 6. Rust

The [source checks](#generated-rust-and-native-registrations) cover the generated joint step under explicit host contracts. Differential tests compare Rust outputs and rejection
reasons against [test vectors](vectors/README.md). Three boundaries matter when interpreting a pass.

- **Independent checks.** The [step checker](vectors/lane_fs_check.py) checks that individual
  failure cases isolate each rejection reason. The [IVC checker](vectors/ivc_check.py) repeats
  verification in Python. The [compression checker](vectors/compressed_check.py) treats Akita
  opening bytes as opaque and omits transcript-dependent checks. The [local Lean verifier](tools/joint/README.md#checking-submitted-files) and Rust check complete proofs.
- **Assembly.** [Algorithm 5](SPEC.md#algorithm-5-ivc-verifier) states the layout, cell and span
  conditions for `V1LaneAssembly` and `v1LaneAlone_eq_padCols`. The [package checker](vectors/lane_package_check.py)
  runs the witness program, checks the rows and recomputes `pp`. The [Rust tests](crates/protogalattice/src/tests/lane_ivc.rs)
  compare the golden assembly and assignment. Tests and [fuzzing](fuzz/README.md) cannot establish
  equivalence for every application.
- **Memory.** The [joint memory checker](vectors/joint_memory_check.py) independently recomputes
  65 committed counter boundaries and four ordered histories. Interpreting an application trace still requires the
  [registration and opening conditions](#joint-application-and-memory-steps-dr-038) below.

Constant-time behaviour rests on code review, manual inspection of release assembly, ARM's data-independent timing (DIT) enabled by `lane::prove_lane` and `lane::decide_lane` where supported, the CPU backend's blinded commitment, and the dudect test in `crates/protogalattice/src/tests/ct_timing.rs`.
It does not cover compression, which copies the witnesses into plain buffers for Akita's commitment and opening. Those are not constant time, and the buffers are not wiped.
Field conditional selections rely on `core::hint::select_unpredictable`, which Rust provides as a best-effort hint rather than a constant-time guarantee; compiler or build-profile changes can reintroduce data-dependent branches.
Release assembly inspection is manual and not enforced in CI, and the `ct-timing` job runs only nightly on a shared runner.
Full dudect runs have not been verified on a quiet machine, and `Secret::<Scaled>::add` shows an intermittent timing difference on aarch64 (`crates/DESIGN.md`, open question 8).
The CPU is the default. Enabling `metal` or `cuda` assumes a trusted local GPU and driver.
The GPU receives both masked operands and their masks. CUDA folding also places unmasked
witnesses in device memory. The folding backend clears them before release. Compression
does not wipe its copy of `W` on the GPU or the host. CI compiles the CUDA backend.
Its hardware tests require an NVIDIA GPU. GPU timings and the Akita
prover's digit-dependent range histograms fall outside the CPU timing checks above.

## 7. Adapted code

Lean code adapted from SuperNeo, ironwood-formal-verification, CompPoly and Plonky3 is rebuilt
and kernel-checked like any other Lean code in this project, so it adds no trust, only attribution.
Adapted Rust, Python and shell code, from SuperNeo, Plonky3 and Plonky3-lean, is tested like this
project's own: by the vectors, the Poseidon2 known-answer vectors and CI. Nothing proves it. `NOTICE`
lists each adapted file with its source and that source's license.

## Compact lane binding

Compact v2 authenticates the running equation through c₀ as defined in DR-035. The caller selects the trusted protocol, circuit package and public parameters. A decoded proof provides none of that authority. The verifier reconstructs the compact digest and public state hash under the selected domains. Under the field and non-square hypotheses, `CompactLane.decide_lift_project` preserves the decider on the canonical lift for each witness and bound. The compressed-history result `CompactLane.Compression.knowledgeSound_real` assumes the compact folding scheme's Assumption 1, admissibility and closure, the instantiation's circuit and norm hypotheses, the compression premises and the Akita history bound. Its conclusion accounts for collisions and broken extractions. The shared application registration carries both its v1 fit witness and the compact fit check. The compact checkpoint bounds for DR-037 remain in the historical replay in [DR-056](paper/decisions/DR-056-local-proof-replay.md).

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
[RootsMatch](https://github.com/LFDT-Nightstream/Starstream/blob/21c5004e847970f729d5f6a7e5ed2aeddb4bf2c9/starstream-interleaving-prover/refinement/TraceRefinement/Bridge/TraceCommitments.lean#L41-L51),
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
