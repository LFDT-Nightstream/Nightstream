# Akita opening verification

## Joint terminal recovery

For a three-lane create with DR-038 joint memory, start with
[`joint_ledger_fold_ten` and `joint_ledger_direct_ten`](../ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean).
The terminal verifier accepts a single typed packet. The extractor
recovers earlier transitions in private. [DR-043](../../paper/decisions/DR-043-joint-terminal-recovery.md)
gives the experiment and call counts. The [single-fold knowledge assumption](../../TRUST.md#joint-terminal-recovery)
for the fixed recursive challenge remains open.

1. Compare [Registry](W22Dispatch.lean), [the direct verifier](W22Verifier.lean)
   and [the folded verifier](K30JointPublic.lean). The direct shape is
   W22 with [21, 20] groups. [The folded schedule](K30JointSchedule.lean)
   covers every other legal triple with the V29/W28 row.
2. Read [the adaptive prover](K30Choice.lean) and [selected proof](W22Selection.lean).
   [Receipt](W22SelectedReceipt.lean) refers to the original proof.
   Check [registration and ROM](W22Ledger.lean) and [trace lengths and original outputs](W22LedgerExecution.lean).
3. Inspect the [reached request](W22FoldSampler.lean), [NIFS game](W22FoldGame.lean)
   and [selection with fresh draws](W22FoldKnowledge.lean). Read
   [the recovery algorithm](W22FoldRun.lean), [checked reports](W22FoldEvidence.lean)
   and [failure cases](W22FoldReduction.lean) before the [bound](W22FoldBound.lean).
4. Check [Akita costs](W22LedgerCost.lean), [successful walk lengths](W22FoldWork.lean)
   and [ledger tests](../tests/Compression/JointLedger.lean). The
   [direct ledger theorem](W22LedgerDirect.lean) needs no fold assumption.

The [raw-response ledger theorem](W22LedgerBound.lean) and
[unrestricted length selection](W22Automatic.lean) use separate
[projection](W22SelectedProjection.lean) and fixed-challenge hypotheses.

## Three consecutive change spends

Start with [the submitted bytes](../tests/Compression/ChangeBytes.lean),
[the typed statement](../tests/Compression/JointChange.lean) and
[the trust boundary](../../TRUST.md#three-registered-change-spends).
[The serialized theorem](K30ChangeSubmittedTen.lean) adds the digest
loss to the typed bound. Check [the order of challenges](K30ChangeVisible.lean),
[the oracle simulation](K30ChangeSubmittedTransfer.lean) and
[the receipt](K30ChangeSubmittedRecovery.lean) for the original submission.
[The parser test](../scripts/change_wire.lean) replays the registered fixture
and rejects changes to framing, counters and evidence.

[Registration](K30ChangeLive.lean) supplies two checked circuits for four
roles. [Selection](K30ChangeSelection.lean) chooses local extractors in
reverse order. [Delivery](K30ChangeDelivery.lean) checks all twelve recovered
invocations against the ledger. [The sum](K30ChangeBound.lean) counts eight
predecessor positions even if a failure stops a walk earlier.

[The cost theorem](K30ChangeResources.lean) retains the 2⁶⁴ retry limit.
For Q = 2²¹, put R = 9,458,154,024,277,941,157,887. Expected executions are
at most 1 + R, including the original. The expected oracle slot bound is
2049 Q + (2049 (Q + 2048) + 2) R. A run can store just the queried entries
and replay the selected prefixes. Matrix scans, field and ring operations,
row checks and public boundary hashes use the finite registered dimensions.
These are large upper bounds. They give no practical extraction time.
Efficiency also requires efficient local extraction programs.

## Recursive Nightstream

This section concerns the earlier 42-word carry registration.

[DR-040](../../paper/decisions/DR-040-terminal-recursive-recovery.md)
uses one terminal packet per run. The outer Akita proof uses a classical
random oracle. Read the [additional inner-fold assumptions](../../TRUST.md#recursive-nightstream)
before using the ten-bit corollaries.

1. [Public.verify](K30Public.lean) reads the three public claims, three
   headers and three fixed arrays of messages. [Public.pre_exists_iff](K30Presentation.lean)
   characterizes the representable endpoints. [Public.Recovered](K30Delivery.lean)
   states what the extractor must recover from the original submission.
2. [terminal_akita and ivc_reduction](../ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
   need a joint query cap. The first concerns just the terminal packets.
   The second charges the private backward walk to explicit events.
3. [Raw.direct_gap_iff](K30RawDirect.lean) identifies the cases that
   need no extra tool. [Stage.queryGap](K30Cut.lean) states the remaining
   knowledge requirement. [Primitive.check_iff](K30Primitive.lean)
   specifies the raw response test. [Line.hit_rate](K30Sparse.lean)
   gives the density of bad challenges under uniform interactive draws.
4. [ivc_ten](../ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
   fixes the fold seed. [seeded_ivc_ten](../ProtogaLattice/Claims/Compression/Nightstream/SeededCreate.lean)
   chooses a program schedule that works across fresh public seeds.
   Both retain the [Akita request bounds](K30TerminalBounds.lean) and
   [the count of private solver calls](K30RecursiveWork.lean).

Run these checks in `formal/`.

```sh
lake build --wfail K30 +tests.Compression.RecursiveCreate +tests.Compression.SeededCreate
lake build --wfail +tests.Compression.TerminalFormat +tests.Compression.RecursiveFoldTargets
lake env lean tests/Meta/PremiseCensus.lean
```

## Registered Nightstream histories

The [three batch claims](../ProtogaLattice/Claims/Compression/Nightstream.lean)
refer to a separate verifier.
[DR-044](../../paper/decisions/DR-044-registered-history.md) keeps the
ProtogaLattice terminal check and adds ordered key30 Akita packets for
the prior assignments. This changes the proof format. The W24 work
below is the separate direct route.

1. [Deployment](K30Deployment.lean) fixes the trusted application,
   lengths and memory geometry. [Typed](K30Typed.lean) gives the word
   format and the exact accepted and recovered fields. The reader is
   static and must be efficient for the implementation argument.
   [Finite submissions](K30Submission.lean) use 2,049 words per packet
   and give the same acceptance decision as the stream interface.
2. [The six rows](K30ScheduleAll.lean) and [matrix views](K30SetupAll.lean)
   share one supply. [Expansion](K30Pages.lean) relates successful prefix
   derivations. [Uniform](K30Uniform.lean) reduces a kernel report to
   ordinary uniform-matrix solvers.
3. [The opening certificate](K30Certificate.lean) and
   [original roots](K30Issued.lean) yield [fresh assignments](K30Fresh.lean).
   [Recursive recovery](RecursiveFoldMemory.lean) and [the application
   check](K30Program.lean) give all three execution histories.
4. [The joint experiment](K30Ten.lean) gives the loss before and after
   the [three assumptions](../../TRUST.md#registered-nightstream-histories).
   [The fixed-supply result](K30Fixed.lean) keeps the private tape random
   and charges the joint kernel report at the chosen supply.
   [Resource bounds](K30MixedResources.lean) and the
   [efficiency argument](../../paper/decisions/DR-044-registered-history.md#basic-efficiency)
   explain which work is counted. [The tests](../tests/Compression/Nightstream.lean)
   restate the probability and work targets separately from their proofs.

Run `lake build --wfail K30 +tests.Compression.Nightstream` in `formal/`
for these claims. Run `bash scripts/check_fresh_akita.sh` to recheck
the external key30 schedules and the W24 certificate.

## W24 Akita opening verification

For W24, Lean replays the bytes consumed by the local [Akita verifier model](NightstreamFPrime/Spec/Compression/Akita/Replay/VerifierRun.lean). Acceptance with the W24 layout implies complete decoding, successful expansion of the terminal setup from its seed, six successful fold checks, and the terminal equations and norm bound. All checks use the same decoded messages. The single root group uses coefficient one. Its extractor starts at the first fold challenge and adds no batching draw for that root. The later fold still batches the setup-prefix and witness claims. Its decoded table evaluates to PGL’s claimed scalar at the 24 coordinates supplied to Akita. On the Studio create, the Lean decoder reproduced all 82,268 bytes of the kind-16 argument. Its 471-byte witness commitment, claimed scalar and 74,072-byte Akita opening matched the native verifier’s inputs. The Rust ledger accepted the transaction. The sealed Lean replay derived its setup from the seed and consumed the entire opening.

The checkpoint before the first fresh challenge covers the 75 draws for the two batches and the scalar sum-check. Under the typed W24 suffix, the public transcript checks and the same public commitment at both checkpoints, rewinding gives a satisfying table or a binding break. There are 267 retry loops in the W24 suffix and 268 in the full create. With query bound `Q`, positive retry budget `b`, and sum of W24 stage errors `ε`, the full create’s accepted-miss probability is at most `(Q + 1) × (75 × 32 / |Fq²| + ε) + (Q + 1) × 268 / b`. A separate binding assumption bounds the probability of a returned break. Reindexing a classical random oracle by address and coordinate preserves the prover’s answer distribution and query count.

For [Small](W24CreatePlayback.lean) and [Medium](W24MediumRecord.lean), `fixedOracle_agrees` gives one challenge function per registration for all decoded submissions. The ideal byte experiment addresses the Akita stages by the page prefix, work nonce and [native pre-squeeze inputs](W24DuplexRequests.lean). Those additional inputs come from concrete replay and add no wire bytes. The [ledger pins](W24CreateLedgers.lean) and [registered plan](W24RegisteredSchedule.lean) are checked against the live fixtures. The probability theorem still uses independent ideal values at distinct addresses.

A native soundness claim still requires a refinement from Rust acceptance to the modeled transcript, including its Fiat–Shamir queries. The modeled replay relates the successive fold statements on one path. Its 493 grinding stages have the work targets charged by the extractor. Given a successful decode of an accepted W24 opening, each of the 493 stages accounts for one sponge query in the modeled verifier. The verifier makes at most two digest queries on every input. For two successful replays of the same public statement, matching proof pages through a grinding stage give the same modeled sponge state and nonce-bearing event list. In the ideal-sponge model, two accepted openings with the same proof pages through a stage query the same address there even when the reply at that address changes. This uses a fixed digest oracle and unchanged replies at other sponge addresses.

The Lean kernel proves that the pinned W24 seed produces the 32 coefficients in the registry Rust includes. The certificate covers all 256 SHAKE pages, rejection sampling, both inner rows for each of the 32 blocks, the outer row, and both binary reductions. The first 524,288 of the 1,048,576 field words supply the commitment matrices. The generators propose intermediate values. Lean checks them against the pinned definitions. [W24Certificate.coefficients and W24Certificate.registered](certificate/outer/PinnedW24.lean) · [SeedCommit.payload_eq](Fresh24SetupCommit.lean)

Akita at `d50f700` absorbs the final bounded payload’s length and padded data separately. The pinned Lean replay combines them. On the W24 schedule this message follows the last challenge. For a script generated from the W24 layout, Lean compares two replays with the same proof, messages and oracle. They reach the same state at each of the 493 work sites from any common initial state. Starting from the public channel state, the replays return the same verdict when given the same final checks. [Framing.fork_prefix, Framing.result and Framing.verdict_eq](Fresh24Framing.lean)

The structured Charon body of Akita’s `verify_on_state` closure has 24 sites that return the result of grinding. Lean checks every normal path to those returns. Each calls instance binding, root verification, suffix verification and grinding completion in order. On some paths, outer-statement binding occurs between instance binding and root verification. The projected graph treats calls as opaque. [Control-flow proof and source snapshot](native/README.md)

For a well-shaped W24 statement, the projected reader and field-draw interpreter now imply sealed Lean verifier acceptance when they consume the whole proof and finish successfully. The proof preserves every ordered message and duplex squeeze address, including its prior history and requested length. [Theorem and remaining native obligations](native/README.md#from-projected-reads-and-draws-to-sealed-replay)

Applying the extractor to Rust also requires proving that every accepted native execution presents the modeled transcript and makes the modeled Fiat–Shamir queries, including under rewinding. Transferring the classical random-oracle bound to deployed Poseidon2 and Keccak requires a cryptographic assumption and an account of its loss.

## Conditional W24 security

### Milestone 1

The [five public claims](../ProtogaLattice/Claims/Compression/AkitaCreate.lean)
and [their independent statements](../tests/Compression/AkitaCreate.lean)
cover the classical random oracle model for this schedule. The event is
**acceptance and failure to extract a valid witness for that very submission**.
False acceptance implies this event. Each line applies separately.

| Claim | Inputs and bound |
|---|---|
| `standalone_ten` | Uniform independent setup pages. With at most 2²¹ challenge queries and success at most 2⁻¹⁸ for each ordinary MSIS solver, the failure bound is 61/2¹⁸ + 2⁻²⁹¹⁷, including setup abort. |
| `pinned_opening_ten` | One coefficient vector and a joint MSIS success bound of 39/2¹⁸ on its 39 views give 61/2¹⁸. |
| `application_small_ten` | A checked Small WASM package and interleaving package. One Akita opening covers the coordinator, UTXO and interleaving. |
| `application_medium_ten` | The Medium WASM package replaces the Small package. Each WASM run consists of two pieces with a common midpoint. |
| `registered_knowledge` | [One checked expansion](W24RegisteredKnowledge.lean) supports the pinned opening and both application statements. [W24Certificate.knowledge](certificate/outer/PinnedW24.lean) discharges the registry check. |

Each application uses its own joint MSIS bound of 39/2¹⁸ and
[two Poseidon2 bounds](../../TRUST.md#registered-w24-create) of 2⁻¹³ each.
They concern the reductions for the given producer. For the 65,535-charge
single-submission ledger the resulting bound is **125/2¹⁸ + 2⁻²⁰⁰ < 2⁻¹⁰**.
The proof does not divide by the probability of acceptance. The result
covers a single submitted proof in each profile.

[Akita Theorem 10.46](https://eprint.iacr.asia/2026/1983.pdf#page=102)
specializes here to one root claim. [The opening verifier](W24OpeningEngine.lean)
uses six tiers, the terminal verifier and the points fixed before the first
root fold. [Extraction](W24OpeningWitness.lean) returns a certified opening
of that exact commitment and evaluation. For
[Theorem 10.45](https://eprint.iacr.asia/2026/1983.pdf#page=100), the
[application checkpoint](W24OpeningApplication.lean) preserves the
same decommitment. The [Small](W24OriginalSmall.lean) and
[Medium](W24OriginalMedium.lean) events tie the opening, all runs and the
transaction to the original checked packet. The bounds explicitly charge
finite retries, a request timeout and finite sampling. These charges
make them looser than the idealized error in equation (210).

[Package.Checked](W24CircuitEvidenceRegistration.lean) requires authenticated
compiler inputs, allowed cell references, the uncovered lane, and matching
initial root and assembled public key. The [memory dimensions](W24CircuitEvidenceSizing.lean)
are proved for all three templates. The ledger must bind the authenticated
circuits to the intended programs. [Native support](W24ReadingSupport.lean)
proves that any accepting native reading can also occur in the ideal game.
This implication supplies no success probability for fixed Keccak, SHA3 or
Poseidon2. [The transcript proof](W24AddressBinding.lean) uses typed
full-prefix addresses, with the work nonce, pre-squeeze state and live
digest tags. The digest oracle is independent and indexed by full bytes.

### Why the reduction can be implemented efficiently

[The opening bounds](W24OpeningTheorem.lean) and [the application
bounds](W24CreateReplayCost.lean) count prover invocations and oracle
requests. They use a finite retry budget of 2⁴⁷. For a full create,
Q ≤ 66,103, expected invocations are at most 29,944,620,804,767,176
and expected challenge slot requests are at most 257,540,537,853,269,187,985,736.
These are conservative upper bounds. They give no prediction of wall time.

With the W24 schedule fixed and an efficiently replayable classical prover,
the remaining work per invocation is polynomial in the explicit input,
circuit, prover trace and query sizes.

1. Keep the original statement and tape. [The checkpoint driver](W24DriverExtract.lean)
   replays private copies. Table updates can use a parent map and a local
   map keyed by the address and coordinate. Only touched entries need storage.
2. [Sample auxiliary replies on demand](W24AuxiliarySampling.lean). Reuse
   them across replays, including repeated malformed byte requests. The
   [coupling](W24ApplicationResources.lean) preserves the joint distribution
   of the original transcript and the extractor output. The
   [finite sampler](W24SamplerCostLaw.lean) reads only the requested prefix
   of its random tape. No implementation needs to enumerate the possible
   functions in a Lean expectation.
3. Run the finite verifier and local certificate checks on the supplied
   vectors. Each level uses field and ring arithmetic, polynomial evaluation,
   matrix products and norm comparisons at the declared dimensions.
   A disagreement produces a [kernel for the indicated view](W24ReportView.lean)
   by direct computation. The reduction never solves a search over all short
   lattice vectors.

The [trust statement](../../TRUST.md#registered-w24-create) records the
computational and registration assumptions. Concrete operation costs,
preprocessing, retained advice and work versus success belong to Milestone 2.

### Other audited interfaces

[The public claims](../ProtogaLattice/Claims/Compression/AkitaSmall.lean)
state the hypotheses. [The audited targets](../tests/Compression/AkitaSmall.lean)
separate the fresh-setup, fixed-setup and linked experiments.

- [`FamilyTen` and `MediumTen`](../tests/Compression/AkitaCreate.lean) bound
  false acceptance on the original Small and linked Medium submissions.
  Both use a joint fixed MSIS bound, two Poseidon2 bounds, and independent
  ideal challenge and digest tables. [The Medium proof](W24MediumCertified.lean)
  covers five pieces with one Akita opening. See [the exact assumptions](../../TRUST.md#linked-medium-create)
  and [the native regression](../scripts/W24_PROFILE.md#linked-medium-create).
- [`SubmittedTen`](../tests/Compression/AkitaCreate.lean) starts from the
  entire Small Starstream submission. [The route into the verifier](W24CreateRoute.lean)
  checks the ledger, run claims and transaction before forwarding the
  original kind-17 bytes. [The experiment](W24CreateExperiment.lean)
  preserves the prover's choices, charges and oracle queries.
- [`CreateSmallTen`, `CreateLinkedTen`, and `CreateHistoryTen`](../tests/Compression/AkitaCreate.lean)
  start with the ledger's create statement. The [application check](W24CreateVerifier.lean)
  reads the two communication roots and compares the recomputed commitment
  with interleaving IO. [Recovery](W24CreateOpening.lean) uses witnesses
  from the same Akita openings. See [the ledger and oracle assumptions](../../TRUST.md#starstream-create).
- `CompactTen` takes a typed opening at a uniform setup. `SealedTen` runs
  the sealed verifier with matching pages at the chosen setup.
- [`ByteShortTen`](W24ByteShort.lean), [`ByteLinkedTen`](W24ByteLinked.lean)
  and [`ByteHistoryTen`](W24ByteHistorySmall.lean) allow arbitrary byte
  strings on a shared ideal digest oracle. [The recognition proof](W24ByteEncoding.lean)
  separates the two terminal encodings from other inputs. [The simulation](W24ByteProducer.lean)
  preserves the output distribution and the original ledger. See the
  [assumptions and counts](../../TRUST.md#arbitrary-digest-inputs).
- [`ShortTen`](W24ShortSecurity.lean) takes the original Small kind-17
  proof and a registered entry. [The verifier](W24ShortVerifier.lean)
  queries independent challenge and terminal digest tables. The
  [recording argument](W24ShortReads.lean) accounts for collisions and
  guesses when recovering the two hidden inputs from past queries.
- [`EnvelopeTen`](W24EnvelopeSecurity.lean) uses an entry and bytes only.
  The [DR-041 experiment](../../paper/decisions/DR-041-w24-terminal-inputs.md)
  appends 4,672 bytes to the Small proof. [The verifier](W24ReplayPass.lean)
  builds the pages using 75 application queries and 493 Akita queries.
  [The reduction](W24EnvelopeReduction.lean) preserves the original packet.
- [`IdealTen`](W24OracleSecurity.lean) fixes the certified setup. A single
  adaptive prover submits the Small proof and its pages. The verifier uses
  independent field and byte replies indexed by the page prefix. Lean
  checks the [squeeze offsets](W24OffsetsReplay.lean), [original query
  trace](W24OracleProgram.lean) and [stopped costs](W24OracleCosts.lean).
- [`HistoryTen`](W24HistorySecurity.lean) covers a [bundle of up to 64 proofs](W24HistoryBundle.lean)
  with one chosen registration, one prover ledger and shared ideal oracles.
  [Recovery](W24HistoryRecovery.lean) opens the original commitments and
  checks all three [memory histories](W24HistoryMemory.lean).
  [`SmallHistoryTen`](W24HistorySmall.lean) specializes the bound to the
  measured circuits. Their [segment caps](W24HistoryLength.lean) admit
  one to eight packets.
  [DR-042](../../paper/decisions/DR-042-w24-history.md) and the
  [trust boundary](../../TRUST.md#registered-w24-histories) describe the variant,
  primitive bounds and reduction costs.
- [`LinkedPacketTen`](W24LinkedSecurity.lean) takes the original five-piece
  kind-17 proof. [Recovery](W24LinkedRecovery.lean) opens its commitment
  and produces witnesses for both WASM pairs and interleaving. The prover
  and verifier share both ideal tables, as in the Small experiment.
- [`LinkedTen`](W24PieceSecurity.lean) proves the typed five-piece bound
  at one setup. The [Medium profile](W24PieceProfileFixture.lean) uses
  505 of 512 chunks in the same W24 table.
- [Setup keys](W24SetupKeys.lean) recover six slices of the same expansion.
  The 32,768-word root prefix supplies the compression maps. The offloaded
  matrices use the full key. `rootPrefix_is_insufficient` checks this distinction.
- [Replay](W24SealedSubmission.lean) derives the typed suffix from the
  accepted opening, replayed fields and corresponding pages. The [work
  schedule](W24ReplayWorkTiers.lean) covers all 493 suffix challenges.
- [Recovery](W24SealedRecovery.lean) refers to the original commitment and all
  three executions. [The cost bound](W24SealedSecurity.lean) counts the stopped
  solver and reporter operations. [The trust boundary](../../TRUST.md#w24-direct-assignment-compression)
  explains the remaining native and computational assumptions.

## Building and checking W24

[Reproduce the Small and Medium registrations](../scripts/W24_PROFILE.md)
from portable circuit templates and the memory packages. Registration
uses this checkout and its locked Rust dependencies. Capturing the original
templates is a separate offline operation.

Run `lake build --wfail` in `formal/`. The default build includes `AkitaProofs`, `W24` and `W24Wire`. The proofs use Nightstream’s Mathlib revision and the project’s qualified axiom and compiled-body audit. No other repository is required for W24.

Run `bash scripts/check_fresh_akita.sh` in the same directory to regenerate the stored control-flow and suffix projections, read the schedule and prefix registry from the Rust artifacts, check the wire and terminal lemmas, and verify the [setup certificate](certificate/README.md). Nightly and manual CI run this longer check.

The [source inventory](../../NOTICE) identifies the code brought over from SuperNeo #296 at `68b0b0d`. The local import graph keeps the original declaration names. It uses [bounded traversals](PglScheduleChecks.lean) for the W20 and W24 schedule checks. Lean proves that the intervals cover the original ranges and the traversal implies the original end-marker test.

[Three-run bound](../ProtogaLattice/Proofs/Compression/Fresh/Direct/Rows.lean) · [W24 extractor](Extraction.lean) · [Public scalar opening](RootReplay.lean) · [Direct argument decoder](DirectProofBytes.lean) · [W24 query theorems](Fresh24Queries.lean) · [Sealed byte replay](Fresh24Checkpoints.lean) · [Early witness checkpoint](CreateExtraction.lean) · [Projection and setup checks](../scripts/check_fresh_akita.sh)

[Six-lane bound](../ProtogaLattice/Proofs/Compression/Fresh/Direct/RunFrame.lean) · [W24 extractor](Extraction.lean) · [Public scalar opening](RootReplay.lean) · [Direct argument decoder](DirectProofBytes.lean) · [W24 query theorems](Fresh24Queries.lean) · [Sealed byte replay](Fresh24Checkpoints.lean) · [Early witness checkpoint](CreateExtraction.lean) · [Pinned proof check](../scripts/check_fresh_akita.sh)
