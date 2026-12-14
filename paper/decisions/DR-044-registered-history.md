# DR-044. Authenticate prior steps with additional Akita openings

**Batch experiment, 2026-12-13.** [DR-040](DR-040-terminal-recursive-recovery.md)
uses a separate terminal verifier for recursive IVC. The result below applies
only to the batch verifier.

The registered three-run protocol
keeps ProtogaLattice's augmented step F′, the Ajtai assignments, the running
accumulator and the terminal proof. Each lane also sends Akita openings for
the earlier fresh assignments. Each extra packet covers at most 32 ordered
assignments. This makes the proof larger as the history grows. It lets the
extractor recover the history without rewinding a hash evaluated inside F′.

The [Lean claims](../../formal/ProtogaLattice/Claims/Compression/Nightstream.lean)
apply to this new typed verifier in the classical random oracle model. The
choice of verifier is part of registration. An existing kind-15 proof
omits the extra packets. The Rust byte verifier and the direct W24 protocols
in [DR-034](DR-034-direct-fresh-compression.md) and
[DR-042](DR-042-w24-history.md) keep their existing formats and guarantees.
DR-044 allocates no Rust wire tag.

## Experiment

1. Register a [deployment](../../formal/akita296/K30Deployment.lean)
   and a fixed [reader](../../formal/akita296/K30Typed.lean) before the draws.
   A deployment fixes the trusted create transaction, compiler output,
   Ajtai seed, three initial states, memory plans, run lengths and segment
   counts. Each lane takes 1 to 64 steps. The number of steps times the
   number of application steps per slot must equal the segment count
   times the plan's segment length. The registered cap still applies.
2. Draw one shared Akita setup of 2²⁴ independent uniform base-field
   coefficients and an independent uniform element of an arbitrary
   nonempty finite prover tape space. One classical adaptive producer sees
   the setup and may make at most 2²¹ queries in total on every execution.
   Its final claims and all three proof streams can depend on the replies.
   There is no independence assumption between lanes, packets or claims.
3. The [oracle key](../../formal/akita296/K30Families.lean) is a lane, a
   packet in that lane, and an [ordered message prefix](../../formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Extract/Transcript.lean).
   The prefix includes the first word. Its length distinguishes the stages.
   Repeating an address returns the same reply. Different addresses have
   independent replies. Each complete reply contains 2,048 challenge slots
   and a work slot. The response-search nonce is read from the word.
   Replay changes selected subtrees on private copies and preserves the
   original execution.
4. Read the three claims from the first word of the coordinator's terminal
   packet. Reject a missing or invalid claim. For each lane, recompute the
   initial digest from the registered state and start words, and the final
   digest from the submitted final state and carry. Require the terminal
   proof to name those endpoints. Check the transaction against the three
   runs together. [Typed.boundary](../../formal/akita296/K30Typed.lean)
   derives those equalities and the ledger commitment from acceptance.
5. Check every packet and every ordered link. The extractor uses the same
   producer and original oracle replies, with independent private tapes for
   the forks. Measure acceptance and failed recovery **jointly**, averaging
   over setup, prover tape, public oracle and private replay randomness.

A [typed word](../../formal/akita296/K30Typed.lean) contains the optional
claim fields, packet headers, the registered Akita data and a finite
inner-message body. [Typed.accepted_iff](../../formal/akita296/K30Submission.lean)
proves exactly the same acceptance predicate on an array of 2,049 words
per packet, consisting of the initial word and up to 2,048 further words
with padding. The verifier cannot observe any later word in the producer
stream. Capturing a submitted array after padding recovers the entire
array. The word count is separate from the slot count of an oracle reply.

The per-packet reader selects the inner messages and
nonce from that body. Registration must fix an efficient representation
for these projections. The bound holds for every such choice. A reader
that rejects all submissions would be useless. The [tests](../../formal/tests/Compression/Nightstream.lean)
check that valid claim fields can be represented, including the count and
width conditions. They establish no honest-prover acceptance guarantee.

## Which assignments must open

The terminal packet uses the full run length and verifies the running and
fresh claims selected by the existing final verifier. For the preceding
steps, [packing](../../formal/akita296/RecursiveFoldPacking.lean) numbers
each assignment exactly once. Slot j belongs to packet ⌊j/32⌋ at position
j mod 32. Its one-step wrapper selects just the fresh claim, with the
initial accumulator and zero endpoint placeholders. Its **assignment**
keeps the original step number, inputs, witness and recursive computation.
[Checked](../../formal/akita296/RecursiveFoldV1.lean) requires the outgoing
state digest to equal the incoming digest of the next slot, ending at the
terminal fresh claim.

For one lane with t steps this takes 1 + ⌈(t − 1)/32⌉ packets. At the
64-step limit the two earlier packets contain 32 and 31 assignments.
The [size and memory constraints](../../formal/akita296/K30Auxiliary.lean)
can impose a shorter limit. In particular a registered WASM lane consumes
at most 30 application steps. The number 64 is a global cap, with no claim
that every package admits that length.

| Registration | Coordinator, UTXO, interleaving steps | Packets |
| --- | --- | --- |
| Small | 1, 1, 1 | 3 |
| Medium | 2, 2, 1 | 5 |

[Profiles.small_profile and Profiles.medium_profile](../../formal/akita296/K30Profiles.lean)
construct the registrations from the corresponding [checked compiler
packages](../../formal/akita296/W24CircuitEvidenceRegistration.lean).
They preserve the existing starts, transaction and column widths 22, 22,
21. These counts refer to the DR-044 protocol. The direct W24 verifier
can pack all pieces into one opening.

## Why recovery works

* [Admitted.selected](../../formal/akita296/K30Admission.lean) chooses
  the row from public dimensions. The three root groups are the registered
  key, W and V. The verifier checks the public sum-check equations and
  asks for their three evaluations. [Split.accepts_iff](../../formal/akita296/K30Split.lean)
  reconstructs the verifier relation when these openings hold.
* The checkpoint argument fixes the key and W before the early challenges.
  V depends on the lookup draw and is checked at the inner checkpoint.
  [Packet.certified](../../formal/akita296/K30Certificate.lean) recovers
  the assignments or supplies a short nonzero kernel at a registered
  matrix. [Format.issued](../../formal/akita296/K30Issued.lean) binds the
  recovered key and W to the **original** root commitments. V is auxiliary
  to this check. [Mixed.replay](../../formal/akita296/K30MixedResources.lean)
  projects a private replay of one packet out of the same joint computation
  while holding the other oracle domains fixed.
* [Fresh soundness](../../formal/akita296/RecursiveFoldLane.lean) reads
  an F′ transition from each opened assignment. If all consecutive hash
  inputs agree, the trace starts at the registered initial state, advances
  one iteration at a time and reaches the terminal endpoint. A differing
  input with the same digest yields a concrete pair.
* [The memory reduction](../../formal/akita296/RecursiveFoldPrimitive.lean)
  combines recursive state, memory state and chain collisions. A bad
  memory round produces a segment target. In their absence each lane has
  an aligned execution with its memory attestation and endpoints.
  [Typed.histories](../../formal/akita296/K30Typed.lean) exposes the
  openings, run lengths, final states, carries and transaction from the
  receipt for the original submission. A false accepted claim therefore
  implies failed recovery.

The additional packets remove the need for a separate knowledge
assumption on the internal noninteractive folds. The proof uses the
augmented transition checks and the actual opened witnesses. The MSIS
events charged here come from the Akita opening reductions.

## Registration checks

[Key30](../../formal/akita296/K30ScheduleAll.lean) has six rows. The first
column counts the base-two logarithms of W and V table sizes. Each row
has 54 matrix occurrences. The setup prefix can be shared across rows.

| W, V | First trace level | Suffix stages | Retry loops in suffix | Suffix tree size |
| --- | --- | ---: | ---: | ---: |
| 26, 27 | 4 | 587 | 1,802 | 1,007,717,588,140,032 |
| 27, 28 | 4 | 587 | 1,678 | 724,616,620,277,760 |
| 28, 29 | 3 | 570 | 1,593 | 1,059,112,599,552,000 |
| 29, 29 | 3 | 570 | 1,603 | 1,127,498,746,429,440 |
| 29, 30 | 3 | 611 | 2,540 | 3,758,027,792,449,536 |
| 30, 30 | 2 | 635 | 2,570 | 2,259,141,348,556,800 |

Only the last row satisfies the older schedule predicate that expects
trace checks from level 2. The [level readers](../../formal/akita296/K30Readers.lean)
and the six opening proofs use the actual packing and trace sequence.
[The 28, 29 row](../../formal/akita296/K30ScheduleV29W28.lean) checks
that its registered witness radius 27,380,416,308 covers the derived
bound. [The build checks](../../formal/scripts/check_fresh_akita.sh)
reread all six rows from the four key30 schedule files and compare
their parameters, group shapes, levels and terminal data. This comparison
uses Lean evaluation and the source files. The mathematical bounds are
proved separately in the kernel.

[Expansion.matrices](../../formal/akita296/K30Pages.lean) assumes successful
derivation of the full v30 page vector. Under that premise the shorter
derivations succeed and agree at every matrix occurrence. The coefficient
immediately after the natural v30 extent is the first word of page 3840.
The uniform-setup experiment samples the whole padded stream. The
[fixed-supply corollary](../../formal/akita296/K30Fixed.lean) makes
its own hardness assumption. It keeps the prover tape random and
averages the primitive budgets over it. In both experiments the query
limit and expected resource ceilings hold for each tape separately.

## Reduction and numerical bound

Write F for acceptance of a false execution and J for acceptance without
the extracted receipt. [Registry](../../formal/akita296/K30Outcome.lean)
defines both events on the same submitted words. The receipt requires the
original key and assignment openings, all three histories and their
agreement with the transaction.

For a packet, [the prefix](../../formal/akita296/K30Format.lean) uses at
most 922 draws with error at most 2⁻¹²⁰ each. The
[suffix](../../formal/akita296/K30SetupAll.lean) has error at most 2⁻¹¹⁰.
[The combined calculation](../../formal/akita296/K30CostBounds.lean) gives
at most 2⁻¹⁰⁸ before multiplying by the query count. With Q ≤ 2²¹,
at most 4,096 retry loops and 2⁶⁴ tries per loop, the
[probability of acceptance without an extractor output](../../formal/akita296/K30PacketBound.lean)
is at most

    (Q + 1) · (2⁻¹⁰⁸ + 4096 / 2⁶⁴) ≤ 2⁻²⁰.

There are at most nine packets. [The joint reduction](../../formal/akita296/K30Ten.lean)
uses the union bound for the misses and charges three games for the
whole submission. No multiplication by an independent success probability
for a lane or by a per-step execution tree is used.

    Pr[F] ≤ Pr[J] ≤ 9 / 2²⁰ + Σᵢ AdvMSISᵢ + Pr[collision] + Pr[target].

The [trust statement](../../TRUST.md#registered-nightstream-histories)
defines each hypothesis. With each of the last three terms at most 2⁻¹²,
the sum is at most **777 / 2²⁰ < 2⁻¹⁰**. The result concerns one submission
in this experiment. It gives no bound on failure conditioned on acceptance
or on the cost of gaining a particular success probability.

## Basic efficiency

Let K = 4 · 3,758,027,792,449,536 and P(Q) = K + (Q + 1) · (K − 1).
The [resource theorem](../../formal/akita296/K30MixedResources.lean)
bounds expected full producer invocations by 1 + 9P(Q) and expected slot
requests by

    2049Q + 9 · [2049(Q + 2048) + 2 + 2049Q] · P(Q).

The extra 2049Q per replay covers requests to the other domains. At
Q = 2²¹ the ceilings are 283,721,868,613,681,693,065,208 invocations
and 2,439,532,906,878,201,796,945,323,541,641,198 slot requests. These
very loose upper bounds give no practical running-time estimate.
[Deployment.Resources](../../formal/akita296/K30Final.lean) retains the
bounds for each setup and tape separately.

For the fixed registration, assume efficient deterministic readers and
an efficiently restartable classical producer given its tape. A replay
can keep a parent map of sampled replies and a private map of changes
indexed by domain, prefix and coordinate. [Packet.request_output](../../formal/akita296/K30PacketRequests.lean)
proves that the lazy probe returns the same original path and extractor
output. [Deployment.draws](../../formal/akita296/K30Final.lean) covers
the scalar, vector, base-field and grouped lookup projections. The
[fold slots](../../formal/akita296/K30Decoder.lean) have their own decoding
and probability bounds. Use the registered projections for each draw shape.
There is no need to iterate over oracle functions, tapes or setup vectors.

The remaining work uses passes over the explicit verifier tables,
polynomial evaluations, ring and matrix arithmetic, norm comparisons and
ordered scans of the recovered witnesses. The reporter takes the first
certified discrepancy and selects its registered view. It can reuse the
same recovered data across the three games. [Program.limits](../../formal/akita296/K30Auxiliary.lean)
gives at most 68 segment targets, 133 collision candidates and 116,873
ordered memory-chain pair comparisons. These operations admit polynomial
work in the explicit registered dimensions, trace, query budget and input
sizes per invocation. The Lean bounds count calls and requests. A machine
cost model, retained advice, preprocessing and a work-versus-success
curve are outside Milestone 1.

## Reproduce

From `formal/`, run the following with the repository's pinned Lean toolchain.

```sh
lake build --wfail
lake env lean tests/Meta/PremiseCensus.lean
python3 scripts/status.py --self-test
python3 scripts/status.py --check
python3 scripts/doc_names.py
bash scripts/check.sh
bash scripts/check_fresh_akita.sh
```

Start with [SubmittedHistoryTen](../../formal/tests/Compression/Nightstream.lean).
It states the joint bound directly for finite packet acceptance and
recovery of the original openings, step counts, executions, final states
and memory carries. The same file checks `FiniteVerification`,
`FamilyReduction`, `EndToEndTen` and `FixedSupplyTen`. The
[premise census](../../formal/artifacts/claims-premises.tsv) expands the
registration fields. [STATUS.md](../../formal/STATUS.md) records each
target's fingerprint, axioms and assumption keys.
