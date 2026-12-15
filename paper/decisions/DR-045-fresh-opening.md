# DR-045. Recover one short fresh opening from the observed transcript

**Typed proposal, 2026-12-14.** This record covers P0.1a for an extension
of the [recursive verifier](DR-040-terminal-recursive-recovery.md).
There is no registered circuit, byte format or native implementation for
this rule. [DR-039](DR-039-starstream-change.md) keeps its existing
single-fold knowledge assumption.

## What the extractor returns

Fix one of the four Change lanes. For the terminal experiment also fix
one of its two predecessor positions.
Let A be the lane's seed-derived rank-17 Ajtai matrix and V the fresh
commitment of the submitted or reached claim. The program must return a vector v of
2¹⁹ ring elements with **Av = V and coefficient norm at most one**.
It gets the seed, the ordered query addresses and the claim. It needs
no second execution. The proof places no restriction that V be zero
or that the running commitment be zero.

The [per-position recovery theorems](../../formal/ProtogaLattice/Claims/Compression/Nightstream/FreshOpening.lean)
bound **joint** failure by **41/2²⁶ < 2⁻²⁰** under the query limit
and report bounds below. Rejections and unreached positions contribute
zero. Conditioning on acceptance can increase the risk.

| Lean theorem | When failure counts |
| --- | --- |
| `fresh_fold` | The revised verifier accepts the submitted fold, the folded witness satisfies its running relation, and the reader misses the fresh opening. The producer may choose the fold after observing replies. |
| `fresh_gate` | The local verifier accepts the proposed image, receipt, prior state, certificate and next state, yet recovery misses. The producer supplies no predecessor or terminal witness to this check. |
| `fresh_opening` | The three-step terminal experiment reaches the selected fold and the program misses its actual fresh commitment. One choice of program per lane works for every producer, continuation and position. |
| `fresh_attach` | For a fixed accepted base fold with a known short opening, the extension fails to preserve the fold, produce an accepted update with nonempty pending state or recover the supplied vector. The bound is 5/2²⁸ for m ≤ 196,608 without report assumptions. |
| `fresh_honest` | For a fixed short input, an honest local update fails to pass or to return that exact vector for some accepted prior and mask. This separate probability is at most 5/2²⁸ with m ≤ 196,608 and no report hypotheses. |

The [optional nonce profile](#choosing-the-honest-input-after-earlier-replies)
extends honest attachment to an input chosen after earlier replies.
It also gives an exact two-input recovery bound for an adaptive second
input. Neither result assumes a numerical report cap.

For the single-fold theorem the producer returns a fold claim or
nothing. [`Lane.packet_run`](../../formal/akita296/K30FreshAccepted.lean)
projects a claim to its local presentation while preserving the
original query sequence. [`Local.accepted`](../../formal/akita296/K30FreshLocal.lean)
derives the local verifier checks from
[`FoldClaim.Accepted`](../../formal/ProtogaLattice/Spec/IVC/Scheme/Construction2.lean).
No terminal execution, prior extraction result or honest opening is an
input to this reduction. The reader is the same
[`Lane.read`](../../formal/akita296/K30FreshRead.lean) used in the
terminal experiment.

The public target is one opening per request. A short opening does
not exclude the exceptional algebraic challenges in
[the line argument](../../formal/akita296/K30Line.lean). P0.1b and
the connection to the registered single-fold game remain open.

## Who sees what

Choose the registration and the adaptive producer before sampling. Draw a
uniform seed and a uniform tape from a finite nonempty space, a uniform
20-bit ticket function and an independent uniform mask. A classical
[query tree](../../formal/akita296/K30FreshCoupling.lean) sees answers
to its own requests. Each path makes at most Q requests across both
oracles, where Q + 16 ≤ 2⁴⁰. Each distinct ticket address has one stable
answer. The 16 submitted addresses count even if the producer never
queried them. The producer can choose its claim after the replies.

For the reached-fold game [the Change programs](../../formal/akita296/K30ChangeExperiment.lean)
require the registered power-of-two column count to exceed eight and
require a v1 lane fit for every block and its spans. The
[registration](../../formal/akita296/K30FreshCertificate.lean) fixes a
polynomial commitment scheme (PCS) per seed and lane, a digest
on the extended state, and a decoder. The
[domain](../../formal/akita296/K30FreshDomain.lean) fixes a canonical
address codec, interpolation nodes, sample points, a second commitment
scheme for curves, and the function deriving a challenge from the prior
state, the 16 addresses and the curve root. Both schemes supply
[deterministic algorithms and completeness equations](../../formal/akita296/K30FreshPCS.lean).
The [linear readings](../../formal/akita296/K30FreshReadings.lean)
require injective representations, two evaluation identities and a bound
on agreement between distinct tables. [`v1Readings`](../../formal/akita296/K30FreshQuadratic.lean)
proves these properties for the quadratic-field profile below.
Registration alone gives no security bound on the commitments or challenge.

The [terminal experiment](../../formal/akita296/K30FreshObserved.lean)
takes a terminal witness pair and a continuation as the **producer's
output**. These are inputs to the extraction analysis. The recursive
verifier gets no predecessor proofs or history. `Route.valid` checks
the terminal relations and digest. [`Route.checked`](../../formal/akita296/K30FreshRoute.lean)
advances only through valid continuation answers. `Lane.first_or_collision`
gives the first backward request or a state collision for a valid
three-step terminal. It gives no guarantee that an arbitrary continuation
will reach the earlier position. `Lane.observed` identifies the loss on
the original transcript. `Lane.same_opening` proves that identical
address logs give the same result on the same claim.

## Why enough queries reveal a vector

1. Arrange the 2²⁵ coefficients as 512 rows of width k = 65,536.
   [Encode each row](../../formal/akita296/K30FreshCode.lean) as W of
   degree below k and a quotient T of degree below 2k. At a point x
   verify W³ − W = ZT, where Z vanishes on the k grid nodes. Agreement
   at 3k distinct points forces the identity. At the nodes the values
   are ternary. [`reconstruct_short`](../../formal/akita296/K30FreshLinear.lean)
   also checks the linear image against the actual V.
2. A [receipt](../../formal/akita296/K30FreshProtocol.lean) contains
   16 distinct evaluation points with both row vectors and proofs.
   A ticket pays when its answer is zero. The address binds V, the
   [seed and lane](../../formal/akita296/K30FreshScope.lean), both roots,
   the linear image proof, the point, both sample vectors and both proofs.
   The verifier recomputes the addresses and checks the matrix key.
3. [`Ticket.rare_le`](../../formal/akita296/K30FreshTicket.lean)
   charges at most 2⁻²⁶ for getting 16 paid eligible addresses in a group
   with fewer than 196,608 observed eligible addresses under the query
   limit. This charge covers adaptive choice of the group. Repeated
   queries to the same address count once toward that threshold.
4. [`PCS.decode`](../../formal/akita296/K30FreshBinding.lean)
   and [the reduction](../../formal/akita296/K30FreshReduction.lean)
   recover the rows by interpolation or produce a commitment report.
   The resulting vector comes from the recorded addresses and receipt.
   There is no signing key, opening service or hardware attestation.

The [reader](../../formal/akita296/K30FreshHonestLog.lean) first takes
only direct ticket addresses and the submitted receipt. It interpolates
from at most k distinct points, checks the norm and the Ajtai equation,
and uses the result if both checks pass. Otherwise it uses the full
log analysis above, including the polynomial queries described below.
Both passes interpolate at most 65,536 distinct points.
[`reconstruct_subset`](../../formal/akita296/K30FreshProtocol.lean)
proves that any k distinct samples recover the same vector once the
full set fits the rows. The range argument still uses 3k distinct points.
[`Local.preserves` and `Lane.preserves`](../../formal/akita296/K30FreshRead.lean)
prove that this choice preserves every successful opening, on every run.

The ticket argument uses the idea of recovering data from verified
oracle queries in [Deo and Tremblay Thibault, §§4.1–4.2](https://eprint.iacr.org/2026/1127.pdf#page=17).
The distinction between evaluation and interpolation binding follows
[Külaots et al., Definitions 2–3](https://eprint.iacr.org/2026/326.pdf#page=10).
The report games here also count distinct proofs of the same value.

## Why the recursive check needs a second oracle

A [direct check](../../formal/akita296/K30FreshCertificate.lean)
gets 25/2²⁶ from the ticket argument and the three row commitment reports.
It calls the ticket oracle inside F′. [`direct_requires_oracle`](../../formal/akita296/K30FreshScope.lean)
exhibits the dependence. A fixed arithmetic circuit cannot make that call
in this model.

The [extended relation](../../formal/akita296/K30FreshDeferred.lean)
pairs the running instance with one pending point and value, initially
empty. Each proof adds a receipt and a curve certificate. A degree-16
path goes through the prior point and the 16 new addresses, repeating
the first address when the state is empty. The
[certificate](../../formal/akita296/K30FreshReadings.lean) commits to
one polynomial and opens two linear maps. One checks the 17 values
together. The other checks the value at the derived challenge. The new
state is the point and value at that challenge. [`Domain.fixed`](../../formal/akita296/K30FreshDomain.lean)
makes the update independent of both oracle tables. `Domain.decision`
checks a nonempty final state with one polynomial query. The state size
depends on the registration and stays fixed as the history grows.

The [extra ideal oracle](../../formal/akita296/K30FreshMask.lean)
extends the paid bit on canonical m-bit addresses. For a point z take the
multilinear Boolean basis vector u(z). The oracle returns u(z)ᵀBu(z).
The diagonal of B is the paid-bit table, zero on invalid encodings.
The off-diagonal entries are independent uniform field elements hidden
from the producer. [`evaluate_embed` and `evaluate_along`](../../formal/akita296/K30FreshTensor.lean)
give the bits at Boolean addresses and degree at most 32m along each
path. This model draws on the accumulation idea in
[Chen et al., §§2, 5 and 8](https://eprint.iacr.org/2023/587.pdf#page=42).
Their oracle interface differs. No theorem transfers their result to
these tickets.

## Sampling the proof experiment

The producer can query arbitrary off-grid points. A log of direct
ticket requests alone would miss some of the information it received.
[The original coupling](../../formal/akita296/K30FreshDistribution.lean)
uses a full random matrix. The opening proofs now use
[`Sampling.rare_le`](../../formal/akita296/K30FreshTicketSampling.lean)
with a **finite tape** instead.

Fix the ticket table and a program with at most Q queries. Give
[the sampler](../../formal/akita296/K30FreshSampler.lean) Q independent
uniform field elements. It makes at most Q ticket lookups.
[`Sampling.original` and `Sampling.access`](../../formal/akita296/K30FreshTape.lean)
give the same joint law of output and ordered queries as the full matrix.
The sampler's ticket lookups are exactly the ones the reader reconstructs
from that log, in order. This covers repeated and adaptive requests.

For a submitted fold, [the inspection](../../formal/akita296/K30FreshDecision.lean)
saves the claim and original transcript before it checks the pending
point. It makes no further query on an empty state and one on a
nonempty state. The reader sees only the saved transcript.
`Lane.finiteFold_bound` and `Lane.finiteLoss_eq` show that Q + 1
field elements and at most Q + 1 ticket lookups reproduce the same
joint failure probability. [The independent test](../../formal/tests/Compression/FreshOpening.lean)
checks this equality for every fixed ticket table. Neither the final
query nor the monitor's reference samples supply evidence to the reader.

For each point, elimination on the Boolean basis selects at most one
new ticket address. A second elimination tests the off-diagonal
coefficients of the quadratic form. It suffices to
[search the selected rows](../../formal/akita296/K30FreshMoments.lean)
because the basis expresses all other rows as linear combinations.
If the residual has no off-diagonal coefficient, the
[earlier replies and visible diagonal](../../formal/akita296/K30FreshFrame.lean)
determine the value. Otherwise a translation fixes every earlier
reply and gives [equal mass](../../formal/akita296/K30FreshSlices.lean)
to each possible new value. This step consumes one fresh field element.

Both bases grow by at most one row per query. The
[prefix search](../../formal/akita296/K30FreshSupport.lean) eliminates
rows at each bit and keeps at most the row width. A sparse cache of
ticket replies and stored elimination coefficients suffice. Neither the
Boolean cube nor the mask needs to be materialized. This is an efficiency
argument for the experiment, with no concrete performance estimate.

The sampler holds private state for **one joint run**. Two independent
verifiers cannot use fresh tapes to recover a common reply. A public
implementation of this oracle remains open. The proposed model is
stronger than the classical random oracle model used for registered bytes.

## The five computational assumptions

For the producer under analysis assume **each** event below has
probability at most 2⁻²³ over the same draws. They may overlap.
[`Local.reports`](../../formal/akita296/K30FreshReporter.lean) and
[`Lane.five_reports`](../../formal/akita296/K30FreshProjectedReports.lean)
identify the five public tests, using one run and at most 32m + 1
additional polynomial queries. The monitor keeps the original log as
a prefix. The extractor uses the original log alone.

| Report | Evidence |
| --- | --- |
| `curveConflict` | One curve root passes two different 17-value projections. |
| `agreement` | A root different from the reference commitment passes the single projection at the actual challenge with the reference value. |
| `doubleAnswer` | The same root and point admit two distinct verified entries, even if only the proofs differ. The test also includes entries regenerated from the fitted rows. |
| `rebind` | A verified interpolation set for the main or quotient rows recommits to a different root. |
| `linear` | One main root verifies two distinct Ajtai projections. |

[`Compact.invalid_report`](../../formal/akita296/K30FreshCompact.lean)
gives one of the first two reports when a bad update passes the final
check. The second report is a substantive assumption about the
challenge and commitment together. [`Seal.many`](../../formal/akita296/K30FreshAgreement.lean)
handles a candidate with **known** rows at 2²⁴ distinct points. It
does not bound adaptive agreement for an arbitrary root. No argument
here derives the five bounds from Module-SIS, a PCS interface, or the
size of the field. A security claim for a producer class must justify the
bounds for that class, including any retained information about public
parameters. Quantifying over arbitrary programs with hardcoded evidence
for a fixed registration would require separate justification.

The five tests can share a single run. Let R be the probability that
**any** test fires. For a producer bounded by Q, the
[reporting program](../../formal/akita296/K30FreshSingleRun.lean)
uses Q + 32m + 1 field elements and at most that many ticket lookups.
It samples the reference curve itself. The producer cannot choose
the reference or inspect the field tape.

[`Lane.single_run` and `Lane.jointRate_le`](../../formal/akita296/K30FreshJointRate.lean)
give a joint failure bound of **2⁻²⁶ + R** per lane and position. A run
that triggers several tests contributes once. The five separate caps
imply R ≤ 5/2²³, giving **41/2²⁶**. Proving that aggregate cap directly
would suffice as well. The sampling result supplies no such cap.
For a directly submitted fold, [`Lane.fold_reduction`](../../formal/akita296/K30FreshAccepted.lean)
uses the same monitor on the projected packet. The `fresh_fold` theorem
assumes the aggregate cap for that experiment.
`Lane.finite_reduction` compares the finite inspection and monitor
probabilities directly. These are two experiments with the same
producer. The extra lookups serve different checks.

## Choosing a position after the run

A [single producer](../../formal/akita296/K30FreshBatch.lean) now
returns four optional terminal results on one tape. They share the seed,
ticket table, polynomial oracle and query budget. Each result includes
a continuation. `Batch.lane_run` proves that each projection has the
original ordered log. A miss counts if **any** of the two positions in
any of the four lanes is reached and the same reader fails. An observer
may choose which miss to exhibit after the run.

The [shared monitor](../../formal/akita296/K30FreshBatchMonitor.lean)
records the original log before making eight batches of 32m + 1
reference queries. It pads absent packets with queries at zero and
discards those replies. `Batch.record_at` proves equality with every
individual monitor's record, including its original log. As in the
individual tests, a predicted packet can trigger a report even when
extraction never reaches it. `Batch.draw_bound` allows Q + 8(32m + 1)
field elements and at most that many ticket lookups for the whole run.

Let R be the probability of at least one report in those records.
[`fresh_batch`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/FreshOpening.lean)
gives **Pr[any miss] ≤ R + 2⁻²³**. The ticket term is eight times
2⁻²⁶. No independence or numerical report cap enters this reduction.

| Assumption on the same execution | Lean bound on a miss anywhere |
| --- | --- |
| At each position, the union of its five reports has probability at most 5/2²³. | `Batch.per_position` gives 41/2²³ < 2⁻¹⁷. |
| The union of reports across **all eight** positions has probability at most 5/2²³. | `Batch.bound` gives 6/2²³ < 2⁻²⁰. |

The second assumption is stronger. The first allows the reports for
different positions to occur on disjoint runs. The theorem concerns
the typed opening experiment. It supplies no registration or reduction
for the current compressed byte verifier.

## Size, completeness and registration

The [quadratic-field profile](../../formal/akita296/K30FreshProfile.lean)
takes m = 196,608, injective codecs for each 4,096-bit row root and
16,384-bit point or image proof, and 65,536-bit bounds for the curve
root and each of its two links. [`Address.ticket`](../../formal/akita296/K30FreshAddress.lean)
encodes the whole ticket with canonical padding. The state carries
196,608 quadratic-field elements plus one value when nonempty.

For a fixed short vector, fixed prior and mask, [`Local.honest_cost`](../../formal/akita296/K30FreshLocalProfile.lean)
bounds the joint probability of an accepted prior and a failed local
update by 2⁻²⁸ over the ticket table. [`Local.two_steps`](../../formal/akita296/K30FreshRepeat.lean)
bounds failure of two consecutive updates on **two fixed vectors** under
one ticket table by 2⁻²⁷.

The stronger [honest recovery theorem](../../formal/akita296/K30FreshRoundTrip.lean)
uses the fact that the prover completes its ticket searches first. For a
fixed input v, [`Local.ticket_log`](../../formal/akita296/K30FreshHonestLog.lean)
gives the same direct addresses for all priors and masks. Every one
carries a sample of v. [`Direct.chosen`](../../formal/akita296/K30FreshDirect.lean)
recovers v exactly when all searches succeed and the log is large enough.
The two losses sum to 2⁻²⁸ + 2⁻²⁶ = 5/2²⁸. Outside this one set of
ticket tables the result holds simultaneously for every mask and every
accepted prior. The vector must be fixed before the table is sampled.

[`Lane.attach`](../../formal/akita296/K30FreshAttach.lean) runs this
construction on the supplied opening and adds the receipt, certificate
and pending state to the base fold. Projecting the result recovers the
whole input claim, including its original proof and folded witness.
[`Lane.lift_bound`](../../formal/akita296/K30FreshLift.lean) carries the
same 5/2²⁸ loss through this update. It requires a valid base fold and
the correct short preimage of its fresh commitment. It supplies no
proof of the underlying circuit's registration or reachability.

For two fixed short inputs v and w with the same key and scope,
[`Local.both_read`](../../formal/akita296/K30FreshSharedLog.lean)
handles **one concatenated query log**. Both reads receive the full log.
The second update starts at the first update's nonempty output. If the
inputs are equal or their images differ, the probability that either
local check or either exact reading fails is at most 5/2²⁷
over the ticket table, uniformly in the common mask. If different inputs
have the same image, v − w is a nonzero kernel vector of norm at most two.
The result follows by grouping direct queries by image, removing repeats
and adding the two single-input losses.

## Choosing the honest input after earlier replies

If the next witness depends on a previous packet, the fixed-input
bounds do not apply directly. In the optional profile the prover first
chooses the short vector, then draws one independent uniform 64-bit
nonce for all 16 searches. No other party supplies randomness.

[`Nonce.wrap`](../../formal/akita296/K30FreshNonceLink.lean) pairs
the nonce with the row image proof. The linear verifier checks the proof
component. The ticket address includes **both** components. Changing
the nonce changes the encoded address even if the image and proof are
unchanged. The update and challenge use the resulting addresses.
`Nonce.fixed_check` and `Nonce.fixed_reader` allow one registration
with default nonce zero for every packet. The prover may choose any
nonce in the opening recovery game. Only the following honest
probability bounds rely on uniform sampling.

[`Address.nonceTicket`](../../formal/akita296/K30FreshAddress.lean)
reduces the padding from 3,774 to 3,710 bits and retains the full
16,384-bit image proof. The ticket still occupies 196,608 bits.
[`Parameters.nonceSetup` and `Parameters.nonceSpace`](../../formal/akita296/K30FreshProfile.lean)
use the same size limits with a challenge function on these extended
addresses. The encoding differs from the original profile.

For a prefix of at most Q requests, [the resampling proof](../../formal/akita296/K30FreshNonce.lean)
keeps its observed ticket replies and replaces every other one by
an independent draw. The prefix result stays fixed. The chance that
its observed addresses include the new nonce is at most Q/2⁶⁴.
[`Nonce.adaptive`](../../formal/akita296/K30FreshNonceTape.lean)
includes the ticket lookups needed to reproduce polynomial replies.
If the nonce is new, the next searches use only untouched tickets.
The [reader](../../formal/akita296/K30FreshNonceLog.lean) filters
by the full header, so direct entries under other nonces cannot
change that reading.

* [`fresh_adaptive_attach`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/FreshOpening.lean)
  requires m ≤ 196,608, the matching row registration and
  Q + 2²⁹ + (32m + 1) + 16 ≤ 2⁴⁰. A run counts only if the prefix
  supplies an accepted base fold, a matching short opening and a valid
  prior. The joint probability of those conditions and failure to
  preserve the fold, accept the extension or recover the supplied
  opening is at most 21/2²⁸. The [reader](../../formal/akita296/K30FreshNonceFold.lean)
  gets the entire log. The underlying local estimate in
  [`Nonce.keeps_le`](../../formal/akita296/K30FreshNonceAdaptive.lean)
  is Q/2⁶⁴ + 5/2²⁸.
* For **reading alone**, [`Nonce.readLoss_le`](../../formal/akita296/K30FreshNonceFold.lean)
  needs only the matching row registration for each seed, m ≤ 196,608
  and a prefix bounded by Q. It samples the seed, prefix tape, ticket
  table, mask and independent nonce. The joint probability of supplying
  a matching short opening and then getting no output, a changed base
  fold or a different reading is at most **Q/2⁶⁴ + 5/2²⁸**. Rejected
  submissions count here too. The prior state may be arbitrary.
  `Nonce.missed` bounds the corresponding [accepted-fold loss](../../formal/akita296/K30FreshAccepted.lean)
  on the same draws. Both results use the specified honest attachment
  algorithm after the prefix. A general producer still needs the
  [report assumptions](#the-five-computational-assumptions).
* [`fresh_pair`](../../formal/ProtogaLattice/Claims/Compression/Nightstream/FreshOpening.lean)
  starts from the empty state with a fixed short vector and nonce zero.
  A fixed function of the first packet and its log chooses the second
  short vector before the new nonce. Both updates use one ticket table
  and mask. Both reads use the same concatenated log, even when the
  images coincide. The chance that a local check fails or either
  reading differs from its input is **below 11/2²⁸**. The [proof](../../formal/akita296/K30FreshNonceRate.lean) adds
  two 5/2²⁸ losses, the first update's query bound divided by 2⁶⁴ and
  1/2⁶⁴ for drawing zero. It requires m ≤ 196,608.

These are probabilities over the joint draws including the mask.
They establish honest recovery in the typed experiment. Completeness of
an adaptive compiled application remains open.

## Proving costs and circuit registration

| Honest work for one fixed input | Expected requests at most | Hard cap |
| --- | ---: | ---: |
| [16 ticket searches](../../formal/akita296/K30FreshSearch.lean) | 16,777,216 | 536,870,912 |
| Curve sampling | 6,291,457 | 6,291,457 |
| Total | 23,068,673 | 543,162,369 |

The prover can interpolate from the samples, open the two maps and discard
the samples. The extractor can group observed addresses, find pivots by
[prefix elimination](../../formal/akita296/K30FreshPrefix.lean) and
interpolate over the field. These operations require efficient codecs
and commitment algorithms. The numbers above count ideal requests.
Even writing out all curve query points at 16 bytes per coordinate
would take over 18 TiB per packet. They are internal calls, separate
from the size of the proof. Practical proving remains an open problem.

[`FullHint.cannotRegister`](../../formal/akita296/K30FreshObstruction.lean)
rules out the earlier full sample hint at the v1 witness size under its
positive-step hypotheses. The compact proposal stores only the two
projections' certificate. [`Domain.live_readback`](../../formal/akita296/K30FreshNative.lean)
needs the size profile, a live setup and both block span conditions.
It gives a decoder for the typed transitions with iteration + 1 below
the modulus. This is an existence proof. The circuit must still implement
the new transition and decoder, bind the extended state, satisfy the
layout bounds, and be registered again.

Given a **valid encoded transition** and a short opening of its image,
[`Domain.read_or_msis`](../../formal/akita296/K30FreshAuthenticated.lean)
recovers that transition or produces a nonzero Module-SIS solution of
norm at most two. `Domain.altered` gives the same collision bound for
distinct valid transitions with equal images. Both arguments compare
two openings. An arbitrary image need not encode a valid transition.

## Checks on PR 9

The [independent Lean targets](../../formal/tests/Compression/FreshOpening.lean)
pin the opening equation, report tests, query bounds and honest costs.
They also check equality with the input vector using the actual honest
query sequence, uniformly over the prior state and mask.
They pin the distribution for every fixed ticket table and the single
monitor's five tests, input tape and query limit. `SharedPositions`
also checks that the eight records agree with their per-position
counterparts and tests both aggregate bounds. `AdaptivePair` checks
both updates with the same reader and verifier. `AdaptiveAttachment`
checks the prefix, projection, new pending state and combined budget.
`SuppliedOpening` checks the exact reading and the accepted-fold loss
without assuming acceptance of the base fold or the prior state.
The [generated audit](../../formal/STATUS.md) records their dependencies.

- The single-fold audit expands the verifier equation, folded witness
  relation, norm and image checks. The honest attachment audit checks
  the full projection back to the base claim. The monitor audit uses
  the public reader including its direct pass.
- The first review identified possible reuse across seeds. The ticket
  now includes the seed and lane. `rekey_disjoint` checks separation.
- A sizing review found that carrying every curve sample could not fit.
  The obstruction and compact readback proofs keep that test explicit.
- Independent checks at cee2248 followed the original adaptive log,
  matched the five report events and checked two consecutive local
  updates. A trivial commitment instance tested the types only. It
  supplies no evidence for the five security assumptions.
