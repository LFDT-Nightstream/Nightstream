# DR-043. One terminal proof for three joint-memory lanes

**Research decision, 2026-12-14.** Keep the ProtogaLattice augmented step
F′, Ajtai commitments and Akita compression. For a registered create, accept
one terminal packet. Use the [joint memory relation](DR-038-incremental-memory.md)
in the coordinator, UTXO and interleaving lanes. Each lane may run for
1–64 steps. Only the extractor walks back through earlier steps.

The [public Lean claims](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
give a conditional joint failure bound below 2⁻¹⁰ in the classical random
oracle model for Akita. For a fixed ledger, use
[`joint_ledger_fold_ten`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
when any lane has a predecessor. Its central [open assumption](../../TRUST.md#joint-terminal-recovery)
is knowledge soundness of a single fold with the fixed Poseidon2
computation in F′. Deriving that property from primitive assumptions
remains open.

## What changes at the verifier

[DR-044](DR-044-registered-history.md) authenticates earlier assignments
in batches. [DR-040](DR-040-terminal-recursive-recovery.md) recovers the
earlier 42-word histories from three terminal packets. DR-043 uses one
packet for all three lanes and keeps working memory in the same step as
the application. The public proof contains no sequence of previous
assignments, packets or openings. The proof types bound message slots at
a fixed body width. They do not give a serialized byte count or an
unbounded-depth IVC theorem.

| Submitted counts | Typed terminal verifier | Compression schedule |
|---|---|---|
| (1, 1, 1) | [W22.Public.verify](../../formal/akita296/W22Verifier.lean) | Direct kind-17 profile, 508 slots and 507 challenge stages |
| Any other legal triple | [K30.Joint.Public.verify](../../formal/akita296/K30JointPublic.lean) | Folded kind-15 profile, 2,049 slots and 707 active stages |

[Automatic.all_one, legal and unique_tag](../../formal/akita296/K30RunCounts.lean)
determine the mode from the counts. In folded mode, a lane with one
step has no predecessor to extract. [Deployment.folded_row and folded_timing](../../formal/akita296/K30JointSchedule.lean)
select the registered V29/W28 row even for mixed counts. The auxiliary
commitment V arrives at slot 82 after K and W at slot zero. The recovery
claim opens K and W. In direct mode [W22.Public.Receipt](../../formal/akita296/W22Recovery.lean)
opens W at slot zero.

## Registration and execution

Fix [Automatic.Registry](../../formal/akita296/W22Dispatch.lean) before
sampling. Its `programs` field equates the entire dependent run
specification across direct and folded modes for every 32-byte seed.
The [W22 shape](../../formal/akita296/W22Descriptor.lean) requires three
lanes, group widths [21, 20] and 22 witness variables. The registration
also supplies the profile, packing, layout and circuit evidence. Matching
these three dimensions alone is insufficient.

For each lane, [RunSpec](../../formal/ProtogaLattice/Proofs/Compression/History/JointRun.lean)
fixes the code, step relation, bounds, start state and starting memory.
It builds the read-only image from trusted memory. The prover supplies
the final state and RAM. [Deployment.ofRegistry_spec](../../formal/akita296/K30JointRegistration.lean)
connects a matching compiled registration to the corresponding folded lane.
The [direct](../../formal/akita296/W22Address.lean) and
[folded](../../formal/akita296/K30JointHash.lean) address-binding lemmas
turn unequal outputs behind a common accepted address into state or
boundary collision evidence. The public transaction check binds the
three endpoints to the registered create.

[Automatic.Receipt](../../formal/akita296/W22SelectedReceipt.lean)
refers to the packet returned by the original execution. In addition to
the opening check it requires [direct](../../formal/akita296/W22Recovery.lean)
or [folded](../../formal/akita296/K30JointRecovery.lean) witnesses. Their
projected traces must satisfy the unified application and memory relation
for exactly the claimed lengths, starts and ends. Recovery is existential
with respect to which valid trace the prover used. The theorem fixes the
statement and original commitments, without assuming uniqueness of the
private execution.

## Ledger checks

The live adapter pins a schedule independently of the submission. Its
[count check](../../crates/pgl-starstream/src/live/mod.rs) requires
complete batches, at most the configured number of segments and at most
the lane capacity. For each v1 lane, [completeBatches](../../formal/ProtogaLattice/Implementation/Compression/Files/LiveSchedule.lean)
checks that its step count lies in 1–64, is a multiple of the segment
length n and is at most n times the configured number of segments.
`count_saturation` shows that saturating this product at any machine
maximum of at least 64 preserves the check.

[Ledger.Registered and Ledger.Admits](../../formal/akita296/W22Ledger.lean)
tie the triple and all supplied schedule fields to the ledger. They check
the five-byte prefix for this triple, sort the create script and ABI method
hashes by their eight limbs and compare the resulting words with the start
of the registered interleaving ROM. `method_word` locates limb j of entry
i at 8i + j. The rest of the image is fixed by registration.

[Ledger.verify](../../formal/akita296/W22LedgerDelivery.lean) still
requires the typed packet to pass. We bound the event that **any**
metadata would allow that packet to pass. The [original packet test](../../formal/tests/Compression/JointLedger.lean)
proves this is equivalent to selecting the registered triple and passing
the original typed verifier. It also shows that an eligible registration
can supply accepted metadata. This says nothing about which typed packets
an honest prover can produce.

[Ledger.Realizes](../../formal/akita296/W22LedgerExecution.lean) uses the
same ledger programs, trusted initial memories, submitted outputs and
exact trace lengths for both proof modes. In particular, a W22 witness
transfers to the original program by equality of the registered run
specifications. The ledger remains responsible for choosing the intended
programs, profiles, transaction and trusted starts.

## Choosing the lengths after oracle queries

The [adaptive prover](../../formal/akita296/K30Choice.lean) knows the public
seed and the shared uniform Akita setup. It may interleave queries across
all 64³ count triples, then submit one answer. Every query path has length
at most 2²¹. The typed random oracle separates length triples and uses the
full Akita message prefix within each triple. It does not supply fresh
random challenges inside the recursive circuit.

1. Run the prover on the original tables. [Automatic.result](../../formal/akita296/W22Selection.lean)
   identifies its answer with the selected local prover's answer. Retries
   freeze all other tables. A retry ending in another domain returns a
   fixed public padding packet there. This substitution cannot change
   the original selected answer.
2. [The averaging argument](../../formal/akita296/K30ChoiceMean.lean)
   bounds nonnegative selected costs by summing over candidate domains
   under the original table distribution. Conditioning on the final
   choice could bias the challenge distribution.
3. [Automatic.direct_matrix and folded_matrix](../../formal/akita296/W22SelectedMSIS.lean)
   count only the selected matrix report. [W22.occurrences](../../formal/akita296/W22Report.lean)
   gives 35 direct occurrences. [K30.Uniform.card](../../formal/akita296/K30Uniform.lean)
   gives 324 indices across the six folded rows. Repeated occurrences keep
   separate indices. The registered single-fold argument charges only
   the folded advantage. Unrestricted length selection charges the sum
   of the two advantages.
4. In the alternative raw-response argument,
   [Automatic.original_view](../../formal/akita296/W22SelectedTools.lean)
   gives the projection program the original observed query log. The
   private retry tapes and unseen table entries stay outside this input.
   [Automatic.same_trial and select](../../formal/akita296/W22SelectedProjection.lean)
   choose one schedule from the deepest positions back to the start.
   Each trial depends only on the choices already made deeper in that lane.
   The schedule is fixed across seeds, tapes and chosen lengths.

## Recovering a registered execution one fold at a time

The [single-fold theorem](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
uses the existing typed ledger verifier. The prover supplies one terminal
packet. The private extraction algorithm proceeds as follows.

1. [Identify the selected packet](../../formal/akita296/W22FoldRun.lean)
   with the original submission. The folded Akita extractor attempts
   to open K and W. Its running and fresh witnesses start a separate
   backward walk for each lane.
2. [Read the augmented step](../../formal/akita296/K30JointWalk.lean).
   The fresh witness supplies the application transition. A valid base
   step ends the walk. Otherwise the input to F′ contains the previous
   fold. The running witness opens its folded output.
3. Pass that [fold claim](../../formal/ProtogaLattice/Spec/IVC/Scheme/Construction2.lean)
   to a local extractor. The claim includes the running and fresh inputs,
   the fold proof, the folded output and its witness. The extractor
   [checks both predecessor witnesses or a claimed MSIS solution](../../formal/akita296/K30WalkCore.lean).
   A missing or invalid answer stops the walk. A checked pair of witnesses
   advances it by one step.
4. [Classify a failed recovery](../../formal/akita296/W22FoldReduction.lean).
   After successful Akita extraction the remaining cases give a
   [checked collision or short kernel](../../formal/akita296/W22FoldEvidence.lean)
   or a specific accepted fold with a failed local extractor. The
   [delivery predicate](../../formal/akita296/W22FoldRun.lean) requires
   the openings and three traces realizing the submitted outputs in the
   original ledger experiment.

### Which fold is sampled

Fix the registered length triple. In a lane of length n, the first
request has index n − 2 when n ≥ 2. The last has index zero. An index
counts the folds already represented by the input accumulator. The
[reached request](../../formal/akita296/K30JointReached.lean) stops the
walk just before answering that index. An unselected triple, a rejected
packet or a walk that ends earlier generates no request there.

A [local program](../../formal/akita296/W22FoldSampler.lean) gets the
public seed and setup, original tape, observed original query log, reached
claim and one independent private draw. It has no input for unseen oracle
entries, retry transcripts or later answers. The program family and the
reader must be efficient. A plan assigns one program to each position.
The [knowledge premise](../../formal/akita296/W22FoldKnowledge.lean) says
that for every choice of programs at higher indices, there is a program
at the current index whose joint probability of an accepted fold and a
missing or invalid answer is at most ε. A checked break counts as a
local success and is charged separately in the final reduction.

[`joint_ledger_fold_game`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
identifies this loss with the seed average of the fraction of bad tapes
and coins in [the existing NIFS game](../../formal/akita296/W22FoldGame.lean).
The same code must work across the seed distribution. The game counts
all tapes in the denominator. It assigns an invalid zero kernel to an
absent answer, so abstaining on an accepted fold costs a failure.

[Request independence](../../formal/akita296/W22FoldSampler.lean)
allows the proof to change the current code and draw without changing
the request. [Selection and resampling](../../formal/akita296/W22FoldKnowledge.lean)
then give one plan for all positions, fixed before the seed, setup, tape
and draws. The union bound does not require independent failure events.

### Three steps and the general bound

For a registration with counts (3, 1, 1), a successful walk in the
first lane requests the fold at index one before any local answer.
Its request at zero can depend on the answer at one.
[The ledger tests](../../formal/tests/Compression/JointLedger.lean)
check both dependencies. The other lanes need only their terminal
witnesses. [Fold.three_ten](../../formal/akita296/W22FoldBound.lean)
gives **2⁻³² + 516/2²⁰** under the same assumptions as the general theorem.
This example requires a matching registration, including complete batches.

Let N be the sum of the three lengths minus three.
[`joint_ledger_fold_reduction`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
bounds the joint failure probability by 2⁻³² for missed Akita answers,
plus folded Akita MSIS advantage, hash collision and fold MSIS report
probabilities, plus Nε. [Fold.ten](../../formal/akita296/W22FoldBound.lean)
uses the [numerical assumptions](../../TRUST.md#joint-terminal-recovery)
to give **2⁻³² + (512 + 2N)/2²⁰ ≤ 2⁻³² + 890/2²⁰ < 2⁻¹⁰**.
[Fold.successful_calls](../../formal/akita296/W22FoldWork.lean) shows
that a recovered n-step lane uses exactly n − 1 predecessor calls.
Early termination can use fewer. This count describes the private walk.
The verifier never runs it.

## Alternative reduction using two raw responses

The following argument uses different assumptions. It also covers an
experiment where the ledger permits the prover to choose the final lengths.

For a reached raw input, let U and V denote the running and fresh Ajtai
commitments and A the registered matrix. Here V denotes the fresh fold
commitment, independent of the later Akita auxiliary commitment.
[Raw.Ready](../../formal/akita296/K30Raw.lean) checks an opening z of
U + cV at the actual challenge c with norm at most 16,256.
[Raw.Good](../../formal/akita296/K30Raw.lean) asks only for two openings
of U + cᵢV at distinct admissible cᵢ, each of norm at most 16,384.
Neither response has to include an accepting earlier execution.

[Stage.queryGap](../../formal/akita296/K30JointCut.lean) counts a reached
ready input for which the program fails to give such a pair. It excludes
the two solved cases of zero fresh commitment and zero running commitment
with nonzero challenge. The assumption bounds each remaining joint event,
including the chance of reaching that position. It does not divide by the
probability of reaching it.

The [interpolation argument](../../formal/akita296/K30Unmix.lean) tests the
result at the actual challenge. An inconsistency can yield a short
[MSIS solution](../../formal/akita296/K30Primitive.lean). A bad interpolated
candidate can also hit an algebraic exceptional set. Its probability for
the actual deterministic Poseidon2 transcript is a separate hypothesis.
[The interactive count](../../formal/akita296/K30Sparse.lean) concerns a
fixed candidate under fresh random challenges. It cannot justify this
adaptive fixed-hash bound. The recursive theorem therefore makes the
extra knowledge and target assumptions visible to reviewers.

### Conditional probability for the raw response argument

[Automatic.false_implies_failure](../../formal/akita296/W22SelectedReceipt.lean)
shows that an accepted false statement cannot have a receipt. For one
registered transaction the experiment averages over the seed, setup,
prover tape, oracle tables and retries. [Automatic.reduction](../../formal/akita296/W22Automatic.lean)
bounds the probability of acceptance together with a missing receipt.

* [The direct missed-answer bound](../../formal/akita296/W22Bound.lean)
  is 2⁻³⁵. [The folded bound](../../formal/akita296/K30JointSkipped.lean)
  is 2⁻³². Allowing 2⁻³² for each of 2¹⁸ choices gives 64/2²⁰.
* Assume at most 256/2²⁰ for the combined Akita MSIS advantage and
  128/2²⁰ each for fold MSIS, bounded collision reports and the fixed
  challenge target. The last three estimates must hold for every
  schedule in the caller's class.
* Assume at most 1/2²⁰ for each residual projection trial. The union over
  three lanes and 63 positions costs at most 189/2²⁰.

[Automatic.ten](../../formal/akita296/W22Automatic.lean) sums these
terms to **893/2²⁰ < 2⁻¹⁰**. This is a joint probability bound. It gives
neither a success probability conditioned on acceptance nor a work factor
for attacking v1. The [fixed-key reduction](../../formal/akita296/K30JointResults.lean)
leaves the key-specific probabilities explicit.

For a fixed eligible ledger, [Ledger.chosen_eq](../../formal/akita296/W22LedgerCost.lean)
forces the tag of every accepted packet. The marginal distribution for
that tag lets us charge just one missed-answer term while still allowing
queries to every tag. [Ledger.ten](../../formal/akita296/W22LedgerBound.lean)
gives at most 829/2²⁰ + 2⁻³², rounded up in the theorem to **830/2²⁰**.
The same schedule of projection programs works for every fixed eligible
ledger, with the probability evaluated separately for each one.

If all three counts are one, [Ledger.direct_ten](../../formal/akita296/W22LedgerDirect.lean)
uses the W22 miss bound, direct Akita MSIS bound and direct collision
bound alone. Their sum is **2⁻³⁵ + 2⁻¹² + 2⁻¹³ < 2⁻¹⁰**. This theorem
has no raw projection, folding MSIS or fixed-challenge target premise.

## Basic efficiency

Set Q = 2²¹. The retry cap is 2⁶⁴. For a fixed seed, setup and tape, let
D = 71,217,709,056 + (Q + 1) × (71,217,709,056 − 1). Let
F = 8,884,488,898,403,497,934,847 and
S = 38,214,503,844,507,126,046,845,350,967,294.
The [proved limits](../../formal/akita296/W22SelectedWork.lean) include
the original calls.

| Experiment | Expected prover executions | Expected local requests |
|---|---:|---:|
| [Direct](../../formal/akita296/W22Bound.lean) | 1 + D | 129Q + (129(Q + 507) + 2)D |
| [Folded](../../formal/akita296/K30JointSkipped.lean) | 1 + F | 2,049Q + S |
| [Adaptive selection](../../formal/akita296/W22SelectedResources.lean) | 2¹⁸(1 + F) | 2¹⁸(2,049Q + S) |

For a fixed ledger, [Ledger.resources](../../formal/akita296/W22LedgerCost.lean)
uses the corresponding direct or folded row of the table. The cost
averages over the full bank of tables with the other domains held fixed
during each local replay. The adaptive prover still has the same global
query limit, even when it returns a packet for another schedule.

The factor 2¹⁸ is a conservative bound on the cost **after selection**.
An implementation runs only the selected extractor. Each restarted
prover still has the global Q-query cap. The request column counts the
local Akita requests. Cross-domain lookups use the other tables from the
same run. The [resource theorem](../../formal/akita296/W22SelectedResources.lean)
also bounds the original observation log by Q and the number of predecessor
visits by 189.

A classical implementation can store only queried prefixes and generate
independent replies on demand. Replays keep the tape, unchanged table
entries and public registration, and draw fresh entries for the prescribed
retry subtree. The remaining work consists of bounded message decoding,
finite field and ring arithmetic, evaluation of the registered rows,
matrix products, interpolation and a backward traversal bounded by the
submitted lengths. It requires efficient implementations of the
registration, reader, restartable prover and allowed local extractors
or projection programs. A single-fold implementation can retain the
current pair of openings and run the next program once. The truncated
walks define the distributions for the proof.
The finite Lean functions alone do not enforce this efficiency. These are
large upper bounds, with no claim that running the extractor is practical.

## Correspondence and review

[HyperNova, Assumption 1](https://www.andrew.cmu.edu/user/bparno/papers/hypernova.pdf#page=20)
assumes noninteractive folding in the plain model. Its
[knowledge definition](https://www.andrew.cmu.edu/user/bparno/papers/hypernova.pdf#page=14)
compares success probabilities. Nightstream explicitly bounds the joint
failure event on the same sampled claim and allows a checked MSIS break.
The local input restrictions and numerical error are additional choices.
The paper supplies no such theorem for this rank-17 Ajtai instance or
the fixed computation inside F′.
[Akita, Theorems 10.45–10.46](https://eprint.iacr.org/2026/1983.pdf#page=100)
motivate the terminal reduction. Its checkpoint and adaptive schedule
arguments motivate the choice of experiment. [W22.scheduleConditions](../../formal/akita296/W22Shapes.lean)
and [the folded schedule check](../../formal/akita296/K30ScheduleV29W28.lean)
each prove `¬schedule.Methods`. The [paper's schedule predicate](../../formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Rows.lean)
allows two initial packing stages. The registered rows use three. The
Lean reductions verify their own row-specific obligations.

[The branch tests](../../formal/tests/Compression/JointCreate.lean)
pin the thresholds, mode selection, transaction and count checks, common
programs and terminal array lengths. [The ledger tests](../../formal/tests/Compression/JointLedger.lean)
also check the create dictionary, partial batches, altered methods,
headers, profiles and the exact execution conclusion.
## Registering the one-step create

For the [captured create](../../vectors/starstream/start.json), the coordinator and
UTXO use the same WASM program with entries 30 and 23. The interleaver's ROM
starts with the sorted method dictionary. [The initial memory](../../formal/akita296/W22AuthorizedLayout.lean)
contains the registered ROM and zero RAM. Every submitted terminal state
and RAM enters [the endpoint digest](../../formal/akita296/W22AuthorizedOutput.lean).

The ledger authenticates two pairs of matrices using the
[registration procedure](../../crates/pgl-starstream/live/README.md).
Each pair contains the logical application rows and the native joint block.
The WASM block has 1,132,258 local rows and the interleaver has 606,748.
[The checker](../../formal/akita296/W22NativeRows.lean) substitutes private
native columns into the reference equations and verifies a polynomial identity
for each equation, including routing and both boundary hashes. Input digest
columns are masked when decoding the private witness. The logical operation
stride of 109 in the interleaver becomes 97 after replacing global timestamps
with local ones. The logical padding bit equals one minus the active bit.

[`Plan.sound`](../../formal/akita296/W22NativeRows.lean) turns successful checks
and a valid native block assignment into the corresponding logical constraints.
This implication suffices for recovery. Honest witness production on a different
layout has its own completeness obligation. All certificate data is independent
of the prover and of the number of past folds.

[The compiler](../../formal/akita296/W22CompiledRegistry.lean) places the
registered native blocks after F′ and derives the direct and folded programs
at every seed. The native extent checks give fresh round counts 21, 21 and 20.
The two WASM lanes share a sum-check. The three table slices occupy 31, 31 and
21 chunks of 2¹⁵ field elements. [The parameter calculation](../../formal/akita296/W22AuthorizedParams.lean)
uses the assembled CCS, placement and public seed. The resulting W22
[typed ledger bound](../../formal/akita296/W22AuthorizedLedger.lean) applies to
one step per lane. It exercises no predecessor calls.

### From transaction bytes to Akita

The [canonical decoder](../../formal/akita296/W22AuthorizedTransaction.lean)
checks one resolved authorized-amount output. The ledger authenticates its
contract identifier, script, storage and starts. Lean requires the exact
registered output bytes and checks the submitted contract, headers, methods
and schedule. [Transaction.checkpoints](../../formal/akita296/W22AuthorizedReplay.lean)
starts with a successful Lean verification of those bytes. It recovers
the registered key, transaction check, prefix equations and opening
checkpoints. The prefix equations include the final weighted evaluation.
[The fixture test](../../formal/scripts/check_w22_prefix.lean) runs a subset
of these checks and the complete opening verifier.

In the classical random oracle experiment, all six folds and the terminal
matrix use [prefixes of one sampled setup](../../formal/akita296/W22NativeSetup.lean).
[The prefix draws](../../formal/akita296/W22PrefixLaw.lean) include vectors of
21 and 20 field elements. The opening uses
[436 work and challenge pairs](../../formal/akita296/W22Offsets.lean).
[The coupling](../../formal/akita296/W22Coupling.lean) proves uniformity
and [the replay lemma](../../formal/akita296/W22CausalState.lean) preserves
the state up to a query when earlier answers agree. The registered session comes from the decoded transaction and the
ledger's parameter words. [Both modes](../../formal/akita296/W22ByteModes.lean)
check the same weighted prefix equations, statement shape and Akita
opening. The native mode uses transcript draws, the sealed setup,
the native duplex and SHA3-256. The ROM replaces those four inputs.
It does not equate the distributions.

### What an oracle query reveals

[The byte experiment](../../formal/akita296/W22ByteExperiment.lean)
takes a producer returning a byte string. It fixes the public
registration before sampling, then gives the producer the seed, shared
setup, a finite tape and adaptive challenge and digest access. The two
query budgets are 2²⁰ each. The verifier adds at most 507 challenge
requests and two digest requests. It uses one joint proof.

[Each challenge address](../../formal/akita296/W22ByteProof.lean)
contains a sequence of typed message pages, indexed by stage. It
represents the public signals, root commitment and messages up to the
request. The prefix has 71 stages. The [prefix](../../formal/akita296/W22ByteHeader.lean)
and [opening](../../formal/akita296/W22ByteSuffix.lean) proofs permit
arbitrary later replies when constructing an earlier request. The
opening point and value first appear at stage 71. The final stripe digest
appears at 413 and the partial digest at 506. The final response is
absent from all challenge requests.

[The verifier](../../formal/akita296/W22ShortVerifier.lean) reconstructs
the two inputs from the submitted response and queries the digest
oracle. [The equality proof](../../formal/akita296/W22LastBlocks.lean)
identifies these inputs with the blocks in the terminal equations. The
compiler uses recorded preimages for the two visible tags. It never
requests the missing blocks from the prover. The [simulation](../../formal/akita296/W22MaskedRecordedLaw.lean)
charges an accepted digest collision or guess at most 2⁻²⁰⁰.

### Counting failures

[The public theorem](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointCreate.lean)
adds 2⁻³⁵ for Akita errors, 2⁻¹² for the assumed total MSIS advantage and
2⁻¹³ for the assumed direct collision probability. The [probability identity](../../formal/akita296/W22SubmittedSubprobability.lean)
splits the mass of each accepted event into recovery and failure. Failure
is real unclean acceptance plus clean simulated acceptance without a
receipt. It is nonnegative and less than 2⁻¹⁰, including all trials in
the denominator. This is a distributional equality for any filter on
the seed, setup and observed result.

[A receipt](../../formal/akita296/W22ByteReceipt.lean) identifies the
original byte string and all three initial and final endpoint pairs,
checks the registered transaction and delivers one step in each lane.
A false execution admits no such receipt. The
[independent type check](../../formal/tests/Compression/AuthorizedBytes.lean)
pins the budgets and the two primitive premises and checks the native
and ROM controls separately.

The direct row of the efficiency table applies. A replay can keep a map of
the prefixes it actually requests and the two types of digest inputs.
A stage has a fixed message type. The [cell law](../../formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Extract/PresentGiven.lean)
gives a left inverse on sendable messages, so implementations can index
those entries by the typed values. The [body codec](../../formal/akita296/W22Body.lean)
provides fixed-width field, vector, named-claim and nonce representations.
The schedule determines the seven sparse positions and all field draws.
The remaining operations are bounded parsing, matrix and polynomial
evaluation, norm checks and table updates. This argument assumes an
efficient restartable producer and implementations of the registered
operations. Lean uses mathematical choices for abstract labels and
finite probability spaces. The theorem counts requests and prover runs,
without certifying per-operation costs or a concrete work factor.

Moving from that model to fixed hashes and a fixed key requires a separate
instantiation argument. The proof contains no new tag, matrix certificate
or earlier witness.

## Three registered change spends

[DR-039](DR-039-starstream-change.md) fixes three transactions and four
roles. Each role has three invocations. The ledger sees their public
boundaries and one kind 15 proof. The first three roles share a WASM
circuit. The fourth checks interleaving. The
[registration](../../formal/akita296/K30ChangeLive.lean) checks both
circuit certificates. The module and layout digests, program mapping and
transaction list come from the registration. The ledger must also establish
authorization and unspentness.

### Reading one proof

[Parsing](../../formal/akita296/K30ChangeSerializedInput.lean) checks the
evidence, reads the key and the kind 15 proof, and decodes the W29 opening.
It retains the original submission. The
[challenge addresses](../../formal/akita296/K30ChangeSubmittedPages.lean)
use indices 0 through 734. The first 165 belong to the joint prefix.
Each address records the messages visible so far. This includes the work
and response nonces. The final response is still hidden at index 734.
Causality means that agreement on replies before an index forces agreement
on the address at that index.

The prover supplies two 32-byte tags. The T tag is visible starting at
641 and the E tag starting at 734. The challenge addresses hide the last
T stripe and E entry. [The verifier](../../formal/akita296/K30ChangeSubmittedChecks.lean)
checks the opening and both tags. It reconstructs the omitted inputs using
the final challenge and the bounded response, with the supplied matrices
for T. The two inputs occupy distinct domains of the digest oracle.
[The independent statement and checks](../../formal/tests/Compression/ChangeBytes.lean)
pin the tag thresholds, nonce fields and both preimages. They check
that all 735 answers refer to those same addresses.

### Recovering the transactions

A producer may ask 2²⁰ challenge queries and 2²⁰ digest queries, in any
order. Verification adds at most 735 challenges and two digests.
[Simulation](../../formal/akita296/K30ChangeSubmittedTransfer.lean)
runs both parts within the typed budget of 2²¹ challenge requests.
The [mass identity](../../formal/akita296/K30ChangeSubmittedMass.lean)
charges accepted trials with a digest collision or a premature guess at
most 2⁻²⁰⁰. On all other accepted trials the simulated experiment preserves
the distribution of the observed submission and replies.

[The typed reduction](../../formal/akita296/K30ChangeBound.lean) uses
the W29 Akita opening to start the four walks. Each walk has two
predecessors. A local program sees the randomness for the selected seed.
It has no access to the private retry tables. The
[local knowledge assumption](../../formal/akita296/K30ChangeGame.lean)
applies to a single reached fold, including its fixed recursive challenge.
It supplies neither earlier histories nor a bound on the entire walk.
The same plan serves all filters on the original accepted result.
[Successful recovery](../../formal/akita296/K30ChangeSubmittedRecovery.lean)
makes exactly eight calls and gives a checked receipt for all twelve
invocations. A failed walk can stop earlier.

Under the [stated assumptions](../../TRUST.md#three-registered-change-spends),
[`change_bytes_ten`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/JointChange.lean)
bounds joint failure by 2⁻²⁰⁰ + 657/2²⁰ < 2⁻¹⁰. The
[W29 resource theorem](../../formal/akita296/K30ChangeResources.lean)
bounds expected prover runs and oracle slots, with at most 2⁶⁴ retries
per checkpoint. A sparse table can store the queried prefixes and digest
inputs and replay the producer with the same tape. The remaining checks
traverse the submitted frames, registered rows, matrix entries and public
openings. This requires efficient sampling, field arithmetic and local
programs. The bounds do not imply practical extraction time or a security
guarantee for the native hash functions.
