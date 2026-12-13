# W24 Akita opening verification

For W24, Lean replays the bytes consumed by the local [Akita verifier model](NightstreamFPrime/Spec/Compression/Akita/Replay/VerifierRun.lean). Acceptance with the W24 layout implies complete decoding, successful expansion of the terminal setup from its seed, six successful fold checks, and the terminal equations and norm bound. All checks use the same decoded messages. The single root group uses coefficient one. Its extractor starts at the first fold challenge and adds no batching draw for that root. The later fold still batches the setup-prefix and witness claims. Its decoded table evaluates to PGL’s claimed scalar at the 24 coordinates supplied to Akita. On the Studio create, the Lean decoder reproduced all 82,268 bytes of the kind-16 argument. Its 471-byte witness commitment, claimed scalar and 74,072-byte Akita opening matched the native verifier’s inputs. The Rust ledger accepted the transaction. The sealed Lean replay derived its setup from the seed and consumed the entire opening.

The checkpoint before the first fresh challenge covers the 75 draws for the two batches and the scalar sum-check. Under the typed W24 suffix, the public transcript checks and the same public commitment at both checkpoints, rewinding gives a satisfying table or a binding break. There are 267 retry loops in the W24 suffix and 268 in the full create. With query bound `Q`, positive retry budget `b`, and sum of W24 stage errors `ε`, the full create’s accepted-miss probability is at most `(Q + 1) × (75 × 32 / |Fq²| + ε) + (Q + 1) × 268 / b`. A separate binding assumption bounds the probability of a returned break. Reindexing a classical random oracle by address and coordinate preserves the prover’s answer distribution and query count.

For [Small](W24CreatePlayback.lean) and [Medium](W24MediumRecord.lean), `fixedOracle_agrees` gives one challenge function per registration for all decoded submissions. The ideal byte experiment addresses the Akita stages by the page prefix and [native pre-squeeze inputs](W24DuplexRequests.lean). Those additional inputs come from concrete replay and add no wire bytes. The [ledger pins](W24CreateLedgers.lean) and [registered plan](W24RegisteredSchedule.lean) are checked against the live fixtures. The probability theorem still uses independent ideal values at distinct addresses.

A native soundness claim still requires a refinement from Rust acceptance to the modeled transcript, including its Fiat–Shamir queries. The modeled replay relates the successive fold statements on one path. Its 493 grinding stages have the work targets charged by the extractor. Given a successful decode of an accepted W24 opening, each of the 493 stages accounts for one sponge query in the modeled verifier. The verifier makes at most two digest queries on every input. For two successful replays of the same public statement, matching proof pages through a grinding stage give the same modeled sponge state and nonce-bearing event list. In the ideal-sponge model, two accepted openings with the same proof pages through a stage query the same address there even when the reply at that address changes. This uses a fixed digest oracle and unchanged replies at other sponge addresses.

The Lean kernel proves that the pinned W24 seed produces the 32 coefficients in the registry Rust includes. The certificate covers all 256 SHAKE pages, rejection sampling, both inner rows for each of the 32 blocks, the outer row, and both binary reductions. The first 524,288 of the 1,048,576 field words supply the commitment matrices. The generators propose intermediate values. Lean checks them against the pinned definitions. [W24Certificate.coefficients and W24Certificate.registered](certificate/outer/PinnedW24.lean) · [SeedCommit.payload_eq](Fresh24SetupCommit.lean)

Akita at `d50f700` absorbs the final bounded payload’s length and padded data separately. The pinned Lean replay combines them. On the W24 schedule this message follows the last challenge. For a script generated from the W24 layout, Lean compares two replays with the same proof, messages and oracle. They reach the same state at each of the 493 work sites from any common initial state. Starting from the public channel state, the replays return the same verdict when given the same final checks. [Framing.fork_prefix, Framing.result and Framing.verdict_eq](Fresh24Framing.lean)

The structured Charon body of Akita’s `verify_on_state` closure has 24 sites that return the result of grinding. Lean checks every normal path to those returns. Each calls instance binding, root verification, suffix verification and grinding completion in order. On some paths, outer-statement binding occurs between instance binding and root verification. The projected graph treats calls as opaque. [Control-flow proof and source snapshot](native/README.md)

For a well-shaped W24 statement, the projected reader and field-draw interpreter now imply sealed Lean verifier acceptance when they consume the whole proof and finish successfully. The proof preserves every ordered message and duplex squeeze address, including its prior history and requested length. [Theorem and remaining native obligations](native/README.md#from-projected-reads-and-draws-to-sealed-replay)

Applying the extractor to Rust also requires proving that every accepted native execution presents the modeled transcript and makes the modeled Fiat–Shamir queries, including under rewinding. Transferring the classical random-oracle bound to deployed Poseidon2 and Keccak requires a cryptographic assumption and an account of its loss.

## Conditional W24 security

Start with [RegisteredTen](W24RegisteredCreate.lean) and the
[setup certificate](certificate/outer/PinnedW24.lean). They cover both
[registered ledgers](W24CreateLedgers.lean) at one setup. Each profile
requires [authenticated circuit data](W24DeployedPrograms.lean) and
[three explicit game bounds](../../TRUST.md#registered-w24-create).
[ReplayCost](W24CreateReplayCost.lean) counts executions, requests and the
stopped reporter cost separately. The [fixed verifier identity](W24NativeExperiment.lean)
preserves the adaptive producer's submission and uses the matrix equations.
The security bound uses ideal tables.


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
  The [DR-037 experiment](../../paper/decisions/DR-037-w24-terminal-inputs.md)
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
  [DR-038](../../paper/decisions/DR-038-w24-history.md) and the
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
