# DR-046 · Recovering two responses for Change

Lean registers three typed profiles for four lanes of three spends.
The caller pins the profile before reading the submission. The Rust codec
assigns kind 18 to maskedChangeV1. Its parser checks the envelope syntax.
The typed Lean verifier specifies acceptance.

## Registered profile

[Seal.registered](../../formal/akita296/K30RomSealProfile.lean) dispatches
on the trusted profile and the supplied envelope. The kind15 branch
runs the original serialized verifier, independently of the auxiliary
oracle. The maskedChangeV1 branch requires the certificate envelope.
Seal.separated rejects both mismatches. Seal.certificate_required
implies that both the serialized proof and the certificate verify.

For valid first and second inputs in every lane with fitting spans,
[Seal.solves_batch](../../formal/akita296/K30RomSealComplete.lean)
constructs solutions for the shifted targets. Given a successful parse
and matching terminal running states, Seal.registered_honest proves
acceptance with honest headers exactly when the original verifier
and the certificate check both pass. This includes proportional images
and zero commitments. The honest batch theorem covers the interactive
relation. It does not prove a success rate for generation of the entire
Fiat–Shamir certificate.

## Kind 18, version 1

All integers are little endian. A field word is an unsigned 64-bit integer
below 2⁶⁴ − 59. Extension elements use real then imaginary field words.
Ring coefficients run in increasing degree. Arrays run in index order,
with the last index varying fastest. The proof bytes omit the caller's
registered statements and external evidence.

1. Write ASCII PGL, byte 18, byte 1, the unsigned 32-bit byte length of
   the original proof and those exact kind 15 version 1 bytes.
2. Write four headers in lane order. Each contains a 32-byte digest,
   17 ring elements of 64 coefficients, eight public words, eight
   extension elements for the first round and 64 trits. Encode each
   trit t as the single byte t + 1.
3. Write the certificate values (4 × 64), rounds (29 × 4), parts (6),
   key rounds (25 × 3) and final key value (1) as extension elements.
   Append the unsigned 32-bit root nonce.
4. Write 20,834 field words in [Readers.Message](../../formal/akita296/K30Readers.lean)
   declaration order at v29w29. Flatten each field in index order.
5. Write 569 pages. Each contains three cells followed by an unsigned
   32-bit nonce. Each cell contains eight extension elements followed by
   an unsigned 32-bit energy at most 3,050,574,770. All nonces are below
   4,096. Reject trailing bytes.

[Encoding.envelope_size](../../formal/akita296/K30RomSealEncoding.lean)
computes 8,992 bytes per header and 437,517 bytes in addition to the
original proof. It verifies dimensions. Mapping the abstract cell reader
and work ordering to executable checks remains a separate obligation.

## Honest generation

[Seal.generate_requests](../../formal/akita296/K30RomSealGeneration.lean)
uses the span and validity hypotheses of Inputs to reach three truthful
opening requests in the interactive game with 57 draws and two charges
of 2⁻⁴⁸. This gives the requests to the Akita opening prover.

Stage 57 checks two work bits. The root nonce varies the last key message
without changing its value or any prior message. For a prefix chosen only
from earlier answers, [Ajtai.adaptive_failure](../../formal/akita296/K30RomSealWork.lean)
gives (3/4)⁴⁰⁹⁶ for exhaustion of this work search in the classical ROM.
Stage 58 checks ten work bits. [Pages.first_failure](../../formal/akita296/K30RomSealPages.lean)
and Pages.first_floor give (1023/1024)⁴⁰⁹⁶ > 1/64 for one fixed first
page after the root. Pages.adaptive gives the exact exhaustion law for
any page predicate chosen using only earlier replies.

[Restart.bound](../../formal/akita296/K30RomSealRestart.lean) partitions
the root nonce range into four groups of 1,024. It selects one successful
root per group and searches the 4,096 first-page nonces under each.
The chance of any empty root group or exhaustion across all four first
pages is below 2⁻²². The pre-root generator may read only earlier answers.
Restart.worked proves both work predicates at the returned transcript
addresses. Neither result assumes independent success of the two stages.

[Registered.linked](../../formal/akita296/K30RomSealRoot.lean) proves the
batching link at stage 57 for a successful restart. Each branch uses the
weights derived from its own root reply. Registered.decoded proves that
the first fold passes the work and nonce checks and decodes every block
challenge. Both results concern the transcript the selected certificate
induces. They do not establish the remaining equations of that fold.

[Fit.root_unfit](../../formal/akita296/K30RomSealFit.lean) bounds the
chance of an unencodable root response by 2⁻¹⁰⁶ for one uniform view,
an injective block map and the source digits of the three committed
tables. Fit.selected uses the registered block map. It bounds the joint
event of selecting a branch and getting an unencodable root response
by 2⁻⁹². The generator must depend only on replies before stage 57 and
the tables only on replies before stage 58. This charges all 16,384
candidate addresses even though only one is selected. Fit.root_bound
combines the work, linkage, challenge decoding and encoding checks in
Fit.rootReady. Under those timing hypotheses the failure probability
is below 2⁻²¹. This does not show that the supplied tables match the
prefix claims or that the rest of the opening protocol accepts.

At level 1 the setup group uses 64 blocks, squared challenge norm 23,
source digit bound 1,024 and six response digits of base 8. The positive
coefficient limit is 112,347. Fit.setup_tail_limit proves that the
integer conditions of [response_unfit_le](../../formal/akita296/NightstreamFPrime/Spec/Compression/Akita/FitChance.lean)
force k ≤ 5 here. The upper bound 2N/2ᵏ for 786,432 coefficients is
then at least 49,152. This is a limit of the maximum-digit estimate.
It gives no lower bound on the actual rejection probability.

[SetupFold.bound](../../formal/akita296/K30RomSealOffload.lean) analyzes
an independent sampling experiment for the existing schedule. Fix the
setup before drawing 128 independent uniform challenge views. Require
at least 48 encodable setup responses. With a generator using only ROM
answers before stage 143, the joint probability of passing this screen
and failing the stage 143 link or stage 144 response search is below
2⁻²¹. [SetupFold.screening and SetupFold.rejection](../../formal/akita296/K30RomSealSetup.lean)
bound the pass probability below 2⁻³⁷ if the true fit rate is at most
1/8, and the rejection probability below 1/64 if the rate is at least
1/2. We have no lower bound for the pinned vector's fit rate. The joint
estimate gives no such guarantee conditional on passing. The registered
verifier and Rust codec do not perform this experiment.

[Coefficient.bound](../../formal/akita296/K30RomSealCoefficient.lean)
covers stage 200 of the registered schedule. For a supplied table and
page chosen using only earlier answers, failure to find a nonce with
seven work bits, 75 decoded challenges and an encodable response has
probability below 2⁻⁴⁴. This leaves the table's relation to earlier
claims to prove.

### Revised setup registration

The seven-response-digit proposal raises the setup MSIS bound from
24,117,156 to 192,937,892. Its active-sublattice ADPS16 quantum estimate
is 160.06 bits, below the repository's 177-bit regression threshold.
Length 80 also fails the power-of-two condition of
[LinkPack](../../formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Replay/LinkPack.lean).

[Repack.sizes and Repack.parameters](../../formal/akita296/K30RomSealRepack.lean)
use 128 blocks of length 64, seven **source** digits of base 576 and
six response digits of base 8. The next tier has 76 blocks. The
quotient tables leave 159,552 and 20,608 coefficients free, respectively.
Repack.setup bounds the probability of an unencodable setup response
by 2⁻¹⁵ for each fixed setup. Repack.chance includes the other group
and five work bits. Its per-attempt success is at least 1/33.
Repack.bound gives exhaustion below 2⁻¹⁸⁰ for 4,096 nonces when only
replies before stage 144 determine the search input. No screen is needed.

[Repack.registered](../../formal/akita296/K30RomSealRepackBinding.lean)
checks the reference commitment against the entire setup vector.
Repack.pinned proves that a weak opening of the batch with the registered
payload decodes to that vector unless the reduction reports a kernel.
Repack.original transports solutions of all 54 views to the original
v29w29 schedule on the same vector. The five changed matrices each
have one row. Their columns are prefixes of the destination matrices,
so zero padding preserves the nonzero kernel and its bound.

Run `python3 -B paper/checks/repack_msis.py` after the Lean build to
compare the schedules and evaluate the five changed matrices with the
key30 cost models. Their minimum ADPS16 quantum estimates are 205.64
bits on the active sublattice and 124.55 bits at full width. These are
heuristic estimates. The original MSIS hardness assumption remains.

This registers the setup commitment in Lean. The kind 15 and
maskedChangeV1 Lean verifiers still use their original schedule. The Lean
maskedChangeV2 profile uses [Packet.checked](../../formal/akita296/K30RomSealRepackPacket.lean).
Packet.schedule_times checks the tier boundaries. Packet.split_coords
preserves the order of the evaluation coordinates when the setup changes
from seven position bits to six. Packet.setup_pinned fixes the first
payload to the registered commitment. Seal.revised_honest requires a
successful parse and matching running states. It reduces acceptance to
kind 15 acceptance and the revised certificate check. The V1 extraction
bound and Rust codec do not establish V2 security or interoperability.

### Honest witnesses through the coefficient fold

[Repack.stages_bound](../../formal/akita296/K30RomSealRepackStages.lean)
bounds failure of the conjunction Repack.Stages below 2⁻¹⁹ in the
classical ROM. The root tables and root and coefficient points are
fixed. The starting messages may depend on answers before stage 57,
the setup page inputs on answers before 143, and the setup point and
coefficient page inputs on answers before 200. The theorem allows a
shared oracle across searches.

[Repack.produced_range](../../formal/akita296/K30RomSealRepackRoot.lean)
derives the root quotient table's range from the selected challenge.
[Repack.generated](../../formal/akita296/K30RomSealRepackHonest.lean)
checks all 250 challenges and constructs an honest witness satisfying
the batch equations. Repack.carried derives the next table's range and
zero padding. [Repack.Lift.bound](../../formal/akita296/K30RomSealRepackLift.lean)
bounds the joint event of a suitable table and generation failure below
2⁻⁴³. A successful branch satisfies the coefficient equations and yields
a table with the required digit range.

### Filtered responses and the terminal page

[Norm.response_bound](../../formal/akita296/K30RomSealRepackNorm.lean)
bounds the squared response norm by the block count times the squared
operator bound times the sum of squared source norms. Under Key20.Kept,
Norm.kept128 and Norm.kept64 give operator bounds 13 and 18 respectively.
The following sufficient bounds on the sum of squared source norms
hold for every decoded reply.

| Tier | Norm.trace₃ through Norm.terminal | Norm.encode₃ through Norm.encode₆ |
| --- | ---: | ---: |
| 3 | 178666 | 72 |
| 4 | 663689 | 55419 |
| 5 | 704649 | 1790 |
| 6 | 1345050 | 1790 |
| Terminal | 1492033 | No further decomposition |

Norm.column_encode applies Cauchy–Schwarz to one negacyclic product
coefficient, then to the sum across blocks. The rotations permute the
source coefficients up to sign. This uses squared challenge weights
31 and 75 from the sparse families. Under Key20.Kept, Norm.byColumn₃
through Norm.byColumn₆ give alternative sufficient encoding limits
of 396, 239440, 7741 and 7741 respectively on each column's sum of
squared norms across blocks. The Euclidean check still applies to
the whole response.

[Last.deliver](../../formal/akita296/K30RomSealRepackTerminal.lean)
requires Key20.Kept, a table zero from cell 40960 onward and a successful
search. It proves terminal acceptance on the recorded path. Last.before
keeps the reply-dependent response out of the address through stage 626.
Last.search tests work and the actual response norm on up to 4096 nonces.
For inputs determined by replies before stage 626, Last.exhausted under
Key20.Kept bounds exhaustion by the probability of exceeding the terminal
source threshold plus (7/8)⁴⁰⁹⁶. Last.tail_bound puts the latter below 2⁻⁷⁶⁸.
The source threshold is sufficient. Larger tables can still yield valid responses.

Last.packet proves Packet.checked for the generated certificate when
Last.deliver applies and Last.upstream holds on that same path. The
upstream checks cover the root, offload, all links through the terminal
state, the recorded run and the key. Last.packet_failure bounds the
probability of missing an accepted packet by the sum of three terms
under Key20.Kept and the same causal restriction.

1. The terminal table violates its zero padding or the selected path
   fails an upstream check.
2. The terminal source exceeds the sufficient energy threshold.
3. The terminal work search contributes (7/8)⁴⁰⁹⁶.

### Acceptance on the registered path

[Last.exhaustion_exact](../../formal/akita296/K30RomSealRepackSearch.lean)
replaces the terminal energy cutoff with the actual decoder distribution.
Write r for the fraction of filtered slot vectors whose response passes
the terminal norm check. Work uses a separate coordinate of the reply.
For a page chosen using only replies before stage 626, the exhaustion
probability is the expectation of (1 − r/8)⁴⁰⁹⁶ over the earlier replies.
Last.from_six proves terminal zero padding for the packed sixth trace
witness. Last.state_read and Last.statement_read check the state at 533
and the statement at 626.

[Seal.registered_failure](../../formal/akita296/K30RomSealRepackCarry.lean)
requires a successful base reading, matching states, kind 15 acceptance,
Key20.Kept and a choice of handoff determined before stage 626. The
prover recomputes the targets from the honest headers. Its probability
of failing to produce a registered V2 packet is bounded by the sum of

1. the probability that a selected nonce has a path failing Carry.Rounds,
2. the probability that r is below 1/16, and
3. 2⁻⁴⁶ for exhausting the search on the remaining tables.

Carry.Rounds specifies the two weight draws, registered key, front and
back games, work bits and seven opening game outputs on one path.
Carry.checked derives the links and decoding checks from these facts.
Neither of the first two probabilities has a bound for the honest prover.

### Generating the five opening claims

[Layers.write](../../formal/akita296/K30RomSealRepackLayers.lean)
builds the coefficient and four tensor claims from a coefficient input
table, the evaluation points, scales and fold replies. Layers.live₃
through Layers.live₇ prove zero padding at each handoff. Layers.honest₃
through Layers.honest₆ prove the honest trace equations and response norm
limits under Key20.Kept and the column and total bounds above. Layers.read₂
through Layers.read₆ identify the claims seen in a staged message with
the corresponding honest claims. They require Carry.Frames and the fold
fields produced by Layers.write.

[Seal.assembled_replies](../../formal/akita296/K30RomSealRepackDraws.lean)
checks that the five answers used by the generator are the replies at
stages 200, 272, 357, 438 and 532 on the final recorded path. Draws.fixed
and Draws.unchanged show that writing a reply preserves its address and
earlier fold addresses. Draws.prefix_stable handles the terminal page.
Seal.assembled_failure specializes the registered bound to this generator
when its starting data depends only on answers before stage 626.

### Searching the five fold pages

[Retry.run](../../formal/akita296/K30RomSealRepackRetry.lean) tests up to
4096 nonces per page. It checks the registered work bits and the actual
response encoding, including the norm at the four filtered stages.
Retry.recorded_fit proves that successful searches survive on the final
path for every terminal nonce. Retry.coefficient_ok and Retry.trace₃_ok
through Retry.trace₆_ok establish the local response checks on success.

For a Retry.Causal seed, Retry.exact_failure
averages (1 − p)⁴⁰⁹⁶ over prefixes, where p is the fraction of fitting
views divided by 2 raised to the page's work bits. Retry.joint charges
5/2⁴³ plus the sum of the five probabilities that p falls below 1/137.
This allows dependencies between successive pages. Under Key20.Kept,
Retry.joint_bounded replaces those probabilities by failures of table
suitability or the sufficient column and energy bounds. Neither inequality
establishes a small probability for those input events.

Seal.registered_retry_failure combines the first bound with the terminal
search under the matching kind 15 reading and registration assumptions
of Seal.registered_failure. It retains the probability of unsuccessful
earlier rounds even after all five searches and the terminal search succeed.

### Adaptive messages and input risk

[Adaptive.schedule](../../formal/akita296/K30RomSealRepackAdaptive.lean)
takes the first fold message from Repack.feed and gives each later writer
only keys shorter than its stage. The terminal writer has its own input
before stage 626. Retry.prior proves that the search through a prefix
depends only on the earlier slots and oracle replies. The writer interface
permits arbitrary reads of that prefix and carries no efficiency guarantee.

Adaptive.first_low uses Repack.both_bound and Repack.carried to bound the
first low-rate probability by 2⁻²⁰ under the stated causal root and setup
hypotheses. For the other four pages, Adaptive.admission bounds rejection
by powers of the maximum coefficient and squared norm, each divided by
the first integer outside its sufficient limit. Adaptive.filtered_low
takes the mean of their maximum over the decoded views and applies a
moment bound over the preceding history. The cutoff is 1 − 2ᵇ/137 for b
work bits. Seal.adaptive_failure carries all four moments into the issuance
bound. It does not assume independent signs after filtering.

[Akita §10.2](https://eprint.iacr.asia/2026/1983.pdf#page=72) tests admission
during nonce selection. [Appendix K](https://eprint.iacr.asia/2026/1983.pdf#page=172)
explains the need for input distribution bounds beyond the preceding
round's norm cap. The moments here still require numerical bounds for
the chosen writers and points.

### Tensor pages and filtered response searches

[Tensor.accepted](../../formal/akita296/K30RomSealRepackTensor.lean) generates
the two column evaluations, quadratic sum-check messages and final product
for each of the five tensor reductions. Given the replies, nonces, starting
certificate and coefficient table, the generated pages pass the tensor game
for any verifier placeholder table and give the row read from Tensor.opening.
Tensor.read_first supplies the preceding scalar. Tensor.schedule places the
final products at absolute stages 380, 465, 546, 640 and 734. Tensor.final_fixed
shows that replies at or after each stage cannot affect its product message.

[Filtered.generated_failure](../../formal/akita296/K30RomSealRepackFiltered.lean)
takes a function of the earlier oracle table that supplies the certificate,
coefficient table and earlier replies for one filtered stage. It generates
the tensor final message and searches 4096 nonces. Under Key20.Kept, the
failure probability is at most the probability of exceeding Retry.bounded
plus the corresponding allowance from Filtered.limits.

| Absolute stage | Work bits | Maximum column energy | Maximum total energy | Retry allowance |
| --- | ---: | ---: | ---: | ---: |
| 380 | 5 | 396 | 178666 | 2⁻¹⁸⁷ |
| 465 | 4 | 239440 | 663689 | 2⁻³⁸¹ |
| 546 | 3 | 7741 | 704649 | 2⁻⁷⁸⁹ |
| 640 | 3 | 7741 | 1345050 | 2⁻⁷⁸⁹ |

The allowances cover exhaustion on inputs within those sufficient limits.
An input outside the limits may still produce a fitting response. Neither
the probability of such inputs nor the four moments in Seal.adaptive_failure
have numerical bounds here.

### Remaining generation obligations

Online.generate queries the verifier prefix in order. Online.stable proves
that filling in later replies preserves every earlier query. Online.recorded
proves that the verifier replays the resulting 627 replies. Online.walk
chooses four filtered nonces and the terminal nonce in sequence.
Online.on_path links each successful search to that final transcript.
Online.joint assumes Key20.Kept and charges source violations on the
prefix actually reached by each search, including after earlier retries.
Online.violation bounds each of the four probabilities by the expected
maximum of two powers of normalized source norms. No independence of
selected replies is assumed.

Online.initial renders the prefix before reply 200. Online.beginFold
uses the coefficient nonce search on that prefix. Online.coefficient_hit
shows that whenever the search succeeds and the table satisfies Suitable,
the final transcript contains a response satisfying Lift.keep at reply
200. Online.search_failure combines that search with the next five under
Key20.Kept. The initial input may depend on oracle keys of length below
200. This timing condition suffices for the probability calculation.
It does not check that the supplied earlier messages were generated in order.

A full prover must still generate the supplied coefficient table, root,
setup and other non-tensor messages and remaining work nonces in order.
Online.packet_failure charges the failure of Carry.Rounds separately
from terminal input violations and exhaustion. Repack.stages_bound
uses separate page inputs and points. Its witnesses alone do not imply
Carry.Rounds. A causal choice for the terminal stage may still inspect
replies that were unavailable at an earlier stage. A proof must account
for such dependencies before applying earlier search bounds. It also
needs quantitative rejection bounds for the induced filtered responses.
The independent sign flips used for the initial folds have only been
proved for the unfiltered decoders.

The existing [offTower_complete](../../formal/akita296/NightstreamFPrime/Spec/Compression/Akita/Extract/OffComplete.lean)
uses a different packing and trace schedule and assumes fit and work
conditions. It cannot supply this conclusion directly.

## Verifier and disclosure

[Seal.verifier](../../formal/akita296/K30RomSealPacket.lean) filters the
serialized Change submission using four headers and one additional Akita
certificate. Each header carries a digest, the latest fresh public input,
the first sum-check message and a ring element of 64 boundary trits.
The verifier checks the trit norm and compares the header challenge to
the terminal first round value. A different reached fresh image with the
same challenge counts as a binding failure. The digest alone authenticates
nothing. The recursive circuit stays unchanged. No earlier proof, online
signer or ideal polynomial oracle enters this check. Boundary trits are
public and the proposal makes no zero-knowledge claim.

The second fresh assignment contains an initial commitment that must
be zero. [Origin.recovers](../../formal/akita296/K30RomOriginMask.lean)
zeros columns 21 through 718 of the Ajtai key and subtracts the two
boundary contributions from the target. Restoring the nine leading and
55 trailing trits around the zero span gives an opening for the original
key. The proof works for any solution to the shifted instance with the
checked boundary norm. The converse uses Origin.supports and Origin.original.

## Two zero cases

[Seal.answer and Seal.reduce](../../formal/akita296/K30RomSealLocal.lean)
use the restored fresh vector v at the later fold. Alongside the actual
response (c,z), use (0,z−cv) if c is nonzero and (1,z+v) otherwise.
At the earlier fold the initial commitment vanishes, so (0,0) suffices
as the second response exactly when the actual challenge is nonzero.

If the earlier challenge vanishes, the terminal commitment U must be a
scalar multiple of the latest fresh image V. [Seal.nonzero](../../formal/akita296/K30RomSealBase.lean)
excludes this by checking that some UᵢVⱼ differs from UⱼVᵢ. This uses
no division in the ring. The strict profile can reject genuine proportional
pairs. [Seal.honest and Seal.batch](../../formal/akita296/K30RomSealHonest.lean)
cover the honest header under the valid input and span hypotheses and the
interactive batch relation. They give no bound on honest rejection by the
minor check. The registered maskedChangeV1 profile omits the minor and charges the
earlier zero event separately. The strict variant remains an experiment.

## Joint experiment

[Seal.profile_security](../../formal/akita296/K30RomSealReports.lean)
splits registered acceptance into matched trials with two valid responses
at every reached accepted position and joint failure. With the budgets
below, the registered profile has joint failure below 2⁻¹⁹. The reduction
reports only the earlier transcript prefix for a zero final challenge
or two headers for different fresh images giving the same first round
challenge. The report checks recompute the challenges without a witness.
These are assumptions about the particular reports produced by this
reduction. The ROM query limit alone gives no such bounds for fixed
Poseidon2.

[Seal.joint_split and Seal.p01a](../../formal/akita296/K30RomSealSecurity.lean)
count unclean trials and matched trials missing a valid response pair at
any reached accepted request. This is joint mass over the original experiment,
without conditioning on acceptance. [Seal.probability_eq](../../formal/akita296/K30RomSealAcceptance.lean)
relates that experiment to the projection used by Change.

For the registered setup and finite nonempty tape type, allow at most
2²⁰ requests each for Change challenges, digests and auxiliary Akita
challenges. [Seal.Caps](../../formal/akita296/K30RomSealJoint.lean) assumes
one auxiliary MSIS report cap of 2⁻²³ and a cap of 2⁻²³ per lane for
conflicting images at the same fixed challenge. The latter requires a
separate assumption about the actual challenge computation. The strict
bound is 2⁻²⁰⁰ + 2⁻³¹ + 5/2²³ < 2⁻²⁰. Without the minor, assume each
lane's earlier zero event has mass at most 2⁻²³. Seal.p01a_without_minor
then gives a bound below 2⁻¹⁹.

[Seal.knowledge](../../formal/akita296/K30RomSealRisk.lean) still requires
the P0.1b exceptional-root cap per position, 2⁻²⁰ with the minor or
2⁻²¹ without it. [Seal.ten](../../formal/akita296/K30RomSealChange.lean)
uses the resulting single-fold knowledge bound, terminal Akita matrix
risk at most 2⁻¹² and binding, state and endpoint risks each at most
2⁻¹³ per plan. It gives joint failure at most 2⁻²⁰⁰ + 657/2²⁰ < 2⁻¹⁰.
This conditional result applies only to the modified experiment.

[Regression checks](../../formal/tests/Compression/MaskedOpening.lean)
cover both zero cases, proportional images, the two bounds, profile
separation, invalid certificates, honest upgrade and the four-lane batch.
