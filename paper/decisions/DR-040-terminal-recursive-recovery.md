# DR-040. Recover Nightstream histories from terminal proofs

**Research decision, 2026-12-13.** Use one terminal Akita packet per run.
Keep the v1 augmented step F′, the rank-17 Ajtai commitment and the
ProtogaLattice fold. The extractor recovers preceding witnesses privately.
The verifier never asks the prover to supply earlier headers, assignments or
proof packets. This decision defines a typed security experiment. It assigns
no Rust wire tag.

**What remains open.** The inner fold computes its challenge with Poseidon2
inside F′. Its analysis requires two new hypotheses about recovering short
responses and avoiding particular algebraic targets. Both need independent
cryptographic justification. The outer Akita reduction uses a classical
random oracle. A proof from the usual random oracle and Module-SIS assumptions
alone remains open for recursive runs.

## Why the verifier changed

[DR-039](DR-039-registered-history.md) authenticates every earlier assignment
in batches. A longer history can require more packets. That result still
applies to its batch verifier. It cannot establish security for a verifier
that receives only the terminal proof.

[HyperNova, Construction 2](https://eprint.iacr.asia/2023/573.pdf#page=26)
motivates the split terminal check. Its decider handles a running instance
and the last fresh instance. [Lemma 18](https://eprint.iacr.asia/2023/573.pdf#page=80)
works backwards through the folds. The noninteractive fold is an explicit
[Assumption 1](https://eprint.iacr.asia/2023/573.pdf#page=22).
Nightstream uses the same division between verification and private recovery.
Its three runs have registered positive lengths capped at 64.
The result concerns knowledge soundness in this bounded setting. It leaves
honest-prover completeness and an asymptotic IVC theorem separate.

## What a verifier reads

1. Fix the [deployment](../../formal/akita296/K30Deployment.lean).
   The verifier obtains the transaction, initial states, circuits, geometry
   and lengths from registration. Registration also fixes the fold seed or
   its sampling rule, a message width and three deterministic readers.
2. Read the [canonical proof](../../formal/akita296/K30Public.lean).
   It has one set of three claims and one header per run. A header supplies
   both endpoint digests, the running accumulator and the fresh instance.
   Each run has 2,049 indexed message slots. Each slot holds a typed Akita
   message and a body of the registered byte width.
3. Check the registered lengths and the
   [claim equations](../../formal/ProtogaLattice/Implementation/Compression/Piecewise/Wire.lean).
   Recompute the initial digest from the trusted start and carry. Recompute
   the final digest from the supplied state and 42 carry words. Match both
   to the header. Check the three endpoints against the registered create
   transaction. [Public.reject_malformed](../../formal/akita296/K30Delivery.lean)
   quantifies over all the other fields and all oracle replies.
4. Check exactly one [terminal packet](../../formal/akita296/K30Terminal.lean)
   for each of the coordinator, UTXO and interleaving runs. The one-step
   case uses row v27. Longer runs use v28. The one-step terminal relation
   fixes the initial accumulator and uses its zero witness.

[Public.slot and Public.readback](../../formal/akita296/K30Public.lean)
show that expansion uses the same header and claims in every slot.
[Public.card_le](../../formal/akita296/K30Public.lean) embeds all valid
formats into a common finite layout. The layout depends on the application
state widths and body width. It has no history-length parameter. The
[terminal row proof](../../formal/akita296/K30TerminalShape.lean) justifies
the two alternatives. The 2,049 slots describe a padded mathematical
interface. They give neither a serialized byte count nor a benchmark.

[Public.pre_exists_iff](../../formal/akita296/K30Presentation.lean)
shows that final states fit the public checks exactly when they have
the registered widths and satisfy the transaction check.
[Public.verify_present](../../formal/akita296/K30Presentation.lean)
then leaves three packet checks. This result addresses representability
of the inputs. A complete honest encoder must also pass those checks.

## Which execution the theorem protects

A classical prover sees the setup and uses a finite, uniformly sampled tape.
It may interleave queries across all three runs, up to 2²¹ queries on
every path. A query names the run and a typed transcript prefix.
[Public.compile_queries](../../formal/akita296/K30Public.lean) preserves
the entire adaptive query sequence. The compiler changes only the output
representation. [Public.accepted_iff](../../formal/akita296/K30Public.lean)
relates verification to that output under the original public table.
[Public.address_ne](../../formal/akita296/K30Presentation.lean) proves
that changing the claims or a header changes the typed address at
every stage.

The extractor can replay private copies. A replay changes the designated
oracle domain while retaining the other domains. [Terminal.replay](../../formal/akita296/K30TerminalBounds.lean)
tracks the joint prover and its filtered queries. A replay cannot replace
the original public claims or the key and witness root commitments.

[Public.Recovered](../../formal/akita296/K30Delivery.lean) requires openings
of the original root commitments to the key and the witness table W.
[Format.Issued](../../formal/akita296/K30Issued.lean) excludes the auxiliary
group V, which [Format.track](../../formal/akita296/K30Format.lean) reads
at a later checkpoint. [OriginalRootGroups](../../formal/tests/Compression/RecursiveCreate.lean)
pins the group selection and both table equalities in the audit.
The receipt also requires three execution histories
returned by the extractor. Each has the submitted and registered length,
satisfies the execution relation, and has the submitted endpoints and carry.
All three satisfy the same create transaction. The event of interest is
acceptance **and** failure to recover this receipt. This joint event
includes acceptance of a false statement. It does not give the probability
of failure conditioned on acceptance.

## Reduction

The [terminal knowledge theorem](../../formal/ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
bounds acceptance with a missing opening or terminal witness by
3/2²⁰ plus the sum of the Akita matrix advantages. It needs the query
cap and the registered types. The proof extracts the running and fresh
witnesses at the original statement. It uses the
[application composition](https://eprint.iacr.org/2026/1983.pdf#page=100)
and [Fiat–Shamir extraction](https://eprint.iacr.org/2026/1983.pdf#page=102)
approach of Akita with the Nightstream schedules.
[Terminal.matrix](../../formal/akita296/K30TerminalGame.lean) uses
[Uniform.shared_eq](../../formal/akita296/K30Uniform.lean) for the shared
setup. The sum ranges over the 324 registered matrix positions. It already
covers all three runs.

[Walk.run](../../formal/akita296/K30Walk.lean) starts from the two terminal
witnesses. [Pending.startSplit and Pending.advance](../../formal/ProtogaLattice/Spec/IVC/Scheme/Construction2.lean)
read the predecessor recorded inside the fresh witness. At each fold the
extractor checks a proposed answer against the actual predecessor
[relations](../../formal/akita296/K30WalkCore.lean). The walk stops at a
failed check, a collision, a kernel report or a recovered history.
[Public.recovered_iff](../../formal/akita296/K30Delivery.lean) ties the
receipt to the original proof.

Memory closure remains a separate check on the recovered records, as in
[Nebula's treatment of memory](https://eprint.iacr.org/2024/1605.pdf#page=8).
[IVC.requests and IVC.target](../../formal/akita296/K30IVCReports.lean)
test the actual closing challenge. The [memory density theorem](../../formal/akita296/W24MemoryTarget.lean)
bounds a uniform independent draw at 2⁻¹⁴⁵ for each fixed input. A prover
can choose its records adaptively. The bound on the actual report is an
explicit hypothesis.

## What the inner fold needs

Write A for the seed-derived Ajtai key and U and V for the two input
commitments. For a fold prefix let c be the actual Poseidon2 challenge.
An accepted fold supplies a vector z with

    A z = U + c V,    ‖z‖∞ ≤ 16,256.

[Raw.ready_of_accepted](../../formal/akita296/K30RawSolver.lean)
uses the witness bound after at least one fold. Each candidate point
(x, y) must pass the same linear equation at x, with ‖y‖∞ ≤ 16,384.
[Primitive.check_iff](../../formal/akita296/K30Primitive.lean) verifies
the executable test. It checks the 64 coefficients of the challenge
against the interval from −2 to 2. It never enumerates 5⁶⁴ challenges.

### Obtaining a second response

Two short points with distinct challenges suffice. They need no proof
of a valid transition. The extractor uses the following direct cases
from [Raw.direct_gap_iff](../../formal/akita296/K30RawDirect.lean).

- If U is zero and c is nonzero, use (c, z) and (0, 0).
- If V is zero, use (0, z) and (1, z).

The zero-iteration branch of [F′](../../formal/ProtogaLattice/Spec/FPrime/Transition.lean)
sets its output to the initial accumulator. The positive-iteration
branch checks the previous state hash and the fold. One cannot assume
the running commitment inside an arbitrary first fold is zero before
recovering the preceding step.

A single ternary opening v with A v = V also suffices. For c ≠ 0, use
(c, z) and (0, z − c v). The challenge has operator norm at most 128.
For c = 0, use (0, z) and (1, z + v).
[Raw.good_fromFresh](../../formal/akita296/K30RawDirect.lean) proves the
bound and both equations. The proof gives no algorithm for finding v.

The remaining **knowledge hypothesis** concerns one
[raw input](../../formal/akita296/K30Raw.lean) at a time. A tool sees
the public setup, the prover tape, the query and reply log of the
original prover, the fold prefix and z. It receives neither a history
nor the random oracle table. For each position and each admissible
choice of the later tools, require a tool for which the probability
of a generated, ready input with neither shortcut and no good answer
is at most 2⁻²⁰. This is a joint probability over the original game.
It imposes no minimum success rate conditioned on reaching a position.

[Stage.generate_congr](../../formal/akita296/K30Cut.lean) proves that
generating the input at a position only uses tools for strictly later
positions in the same run. [Walk.replay](../../formal/akita296/K30Walk.lean)
reproduces the first stop while suppressing that tool and all earlier
ones. This permits [selection in descending order](../../formal/akita296/K30Stage.lean).
The selected tools must belong to an efficient class. The Lean type of
a function alone cannot certify that condition.

### Checking the interpolated openings

Challenge differences are units in the v1 ring. Two short points fix a
line. A third point off the line gives a short nonzero kernel vector
after clearing denominators. [Raw.binding and Raw.classify](../../formal/akita296/K30RawSolver.lean)
prove both the disagreement result and the classification of the
actual accepted fold. The [MSIS test](../../formal/akita296/K30Primitive.lean)
checks the common 17 by 2¹⁹ key derived from the fold seed and a norm
bound of 2²⁴. Its winning predicate contains no verifier decision.

On the line, failure to recover valid witnesses implies one of the
[local algebraic tests](../../formal/akita296/K30Line.lean) fires.
These tests cover the two field checks, batching, sum-check, reads,
the two ring tests and the last challenge. The last test evaluates the
line at the trial challenge. It has at most one bad value for a fixed
prefix and fixed openings. [Line.hit_rate](../../formal/akita296/K30Sparse.lean)
proves that for every fixed statement, opening pair and interactive
strategy, the entire bad set has relative size at most

    236 / q² + 3 / 5⁶⁴,    q = 2⁶⁴ − 59.

The prover may choose its prefix and its candidate after seeing hash
outputs. The fixed interactive density gives no probability bound for
that choice. The **Poseidon2 target hypothesis** bounds the event that
the [actual reporter](../../formal/akita296/K30Cut.lean) returns two
valid points whose line hits the test on the actual transcript.
This hypothesis is distinct from collision resistance.

### Relation to the literature

[ProtogaLattice, sections on knowledge and openings](https://eprint.iacr.org/2026/1317.pdf#page=7)
provides the Ajtai setting. [Cyclo, Lemma 4](https://eprint.iacr.asia/2026/359.pdf#page=21)
obtains multiple responses by forking in a random oracle. A replay of
the outer Akita prover cannot change a deterministic computation inside
the checked circuit. [Lee and Seo, Definition 10](https://eprint.iacr.org/2024/232.pdf#page=27)
motivates testing a hash against a polynomial determined by committed
data. Their algebraic group analysis gives no lattice projection or
Poseidon2 bound for this construction.

## Probability budget

Let N be the sum of the three registered lengths minus three.
Thus 0 ≤ N ≤ 189. For every plan and query-bounded prover,
[ivc_reduction](../../formal/ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
bounds the joint failure event by the sum in this table. The right
column lists the additional budgets used by the ten-bit corollaries.

| Contribution | Bound or hypothesis |
| --- | ---: |
| Akita statistical and retry terms, proved | 3/2²⁰ |
| Sum of Akita matrix advantages | 1/2¹² |
| One joint state or memory hash collision report | 1/2¹³ |
| One joint closing memory target report | 1/2¹³ |
| One joint fold MSIS report | 1/2¹³ |
| One joint Poseidon2 fold target report | 1/2¹³ |
| Residual projection misses, summed over positions | N/2²⁰ |

The total is (771 + N)/2²⁰ ≤ 960/2²⁰ < 2⁻¹⁰. The bounds on the four
joint reports must hold for every allowed plan. No independence between
reports or runs is required. [ivc_medium_ten](../../formal/ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
uses lengths (2, 2, 1) and gives 773/2²⁰. For lengths (1, 1, 1),
[ivc_small_ten](../../formal/ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
omits all three inner-fold terms and gives 515/2²⁰.

## Two setup experiments

The [fixed-seed claims](../../formal/ProtogaLattice/Claims/Compression/Nightstream/RecursiveCreate.lean)
fix the fold seed. The Akita setup is still random.
[FixedKeyConstant](../../formal/tests/Compression/SeededCreate.lean)
proves that for each such matrix there exists a constant vector that
passes the fold MSIS test with probability one. The counting argument
gives no efficient way to find it. A generic bound against arbitrary
programs for that one matrix would be unsound. The fixed-seed claim
assumes bounds on the specific reports generated for the chosen prover
and allowed tools.

The [sampled-registration theorem](../../formal/ProtogaLattice/Claims/Compression/Nightstream/SeededCreate.lean)
samples a uniform 32-byte fold seed. It rebuilds the deployment with
that seed. The prover sees the seed. One interpreter and one selected
[schedule of programs](../../formal/akita296/K30SeededProgram.lean)
cover the whole distribution. Each numerical assumption averages over
the seed, including each position's projection loss. Registration must
supply a meaningful efficient interpreter and a prover implemented
across seeds. No result converts the seed-derived key to an independent
uniform matrix, or an average guarantee to a guarantee for one seed.

## Basic efficiency

Let Q = 2²¹, K = 4 · 3,758,027,792,449,536 and P(Q) = K + (Q + 1)(K − 1).
[Terminal.resources](../../formal/akita296/K30TerminalBounds.lean) retains
the 2⁶⁴ retry parameter, the 2,048-stage limit and the per-packet loop
and tree bounds. It gives the following expected upper bounds for
each setup and prover tape.

| Quantity | Expected upper bound |
| --- | ---: |
| Full prover executions, including the original | 1 + 3P(Q) |
| Oracle slot requests | 2,049 Q + 3P(Q) · [2,049(Q + 2,048) + 2 + 2,049 Q] |

The first ceiling exceeds 9 · 10²² executions. It is too loose to
support a practical running-time claim. [Recursive.resources](../../formal/akita296/K30RecursiveWork.lean)
proves that the original log has at most Q entries. The three private
walks together call their solvers at most N times, and their measured
outputs agree with the histories in the receipt.

Registration must supply efficient readers, a restartable classical
prover and efficient projection tools. Store oracle replies by run,
prefix and coordinate, and store changes privately during each replay.
[Packet.request_output](../../formal/akita296/K30PacketRequests.lean)
relates on-demand reads to the full-table specification. The remaining
checks traverse fixed circuit tables and recorded messages, perform
ring and matrix arithmetic, check witnesses and compare digests.
Probability expressions average over complete tables. An implementation
need only store queried entries. No security claim here assigns a
machine cost to those operations, bounds advice or preprocessing,
or derives a work factor.
