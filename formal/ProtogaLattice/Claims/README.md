# Public protocol claims and their assumptions

| Claim family | Where to start |
| --- | --- |
| Fold | [Paper construction](Fold/Paper.lean) and [repaired fold](Fold/Repaired.lean) |
| Augmented step F′ | [General transition](FPrime/Transition.lean) and [v1 specialization](FPrime/V1.lean) |
| Recursive verifier | [Knowledge soundness](IVC/KnowledgeSoundness.lean) and [v1 completeness](IVC/Completeness.lean) |
| History extraction | [Terminal recovery](History/TerminalRecovery.lean), [checkpoint lookup](History/CheckpointLookup.lean) and [replay](History/Replay.lean) |
| Constraint system | [Encoding](CCS/Encoding.lean) and [linearization](CCS/Linearization.lean) |
| Nebula memory | [Memory argument](Nebula/Memory.lean) and [event binding](Nebula/EventBinding.lean) |
| Compiler and costs | [Compiler compatibility](Compiler/Compatibility.lean) and [resource bounds](Cost/Bounds.lean) |
| Compression | [Compressed history](Compression/History.lean) and [terminal cubic](Compression/TerminalCubic.lean) |
| Recursive Nightstream with joint memory | [One packet for three lanes and adaptive lengths](Compression/Nightstream/JointCreate.lean) · [Review guide](../../akita296/README.md#joint-terminal-recovery) · [Assumptions](../../../TRUST.md#joint-terminal-recovery) |
| Three consecutive change spends | [Four lanes and twelve registered invocations](Compression/Nightstream/JointChange.lean) · [Review guide](../../akita296/README.md#three-consecutive-change-spends) · [Assumptions](../../../TRUST.md#three-registered-change-spends) |
| Earlier 42-word carry | [Terminal Akita, Small, Medium and the fixed-seed reduction](Compression/Nightstream/RecursiveCreate.lean) · [Fresh registration seed](Compression/Nightstream/SeededCreate.lean) · [Trust assumptions](../../../TRUST.md#recursive-nightstream) |
| Nightstream batch verifier | [Three-run reduction and both ten-bit results](Compression/Nightstream.lean) · [Proof format](../../../paper/decisions/DR-044-registered-history.md) · [Trust assumptions](../../../TRUST.md#registered-nightstream-histories) |
| W24 Akita Milestone 1 | [Standalone and application theorems](Compression/AkitaCreate.lean) · [Reading guide and basic efficiency](../../akita296/README.md#milestone-1) · [Setup and games](../../../TRUST.md#registered-w24-create) |
| Starstream create | [Transaction recovery at the original W24 opening](Compression/AkitaCreate.lean) · [Ledger obligations](../../../TRUST.md#starstream-create) |
| W24 byte verifiers | [Small, linked and registered histories](Compression/AkitaBytes.lean) · [Digest inputs and trust boundary](../../../TRUST.md#arbitrary-digest-inputs) |
| Small Starstream | [W24 Akita and the kind-17 body](Compression/AkitaSmall.lean) · [Assumptions and cost limits](../../../TRUST.md#w24-direct-assignment-compression) |
| Research protocol | [Affine batch experiment](#affine-batch-experiment) and [joint ten-bit bound](Compression/History/Affine.lean) |
| Security | [Deployed verifier](Security/Deployed/Verifier.lean), [reductions](Security/Reductions/) and [open obligations](Security/Open/) |

## Kind-14 history extraction

Start with `HistoryExtraction.adaptive_ivc_from_submissions` in
[History/Extraction/Submission.lean](History/Extraction/Submission.lean). It takes the attacker's submitted
bytes and assumes a budgeted one-stage opening for each admitted attacker. It also
requires bounds on state-hash collisions, the reached accumulator event and seeded
Module-SIS. Establishing the one-stage opening for deployed v1 remains open.

For the equal-witness branch, read `ClearFile.equal_witness_full_replay` in
[History/ClearFile.lean](History/ClearFile.lean). Two fully checked files must share the key,
public statement and saved witness, with distinct decoded final challenges. Under those
hypotheses the witness opens the original running accumulator exactly when its weighted
row equals its carried target. A full fold opening also requires a satisfying fresh witness.

For the finite retry bound, see
`CheckpointScanComparison.finite_equal_witness_scan_rate`.
For a fixed key and producer under a uniform permutation, it bounds the joint probability
that the original run opens a zero-fresh packet below depth 64 and the scan returns no
binding report. The producer query bound plus the verification allowance must be below q⁵.
The retry counts and sampler slack are parameters. The transfer to deployed Poseidon2
and the full machine cost remain open.

`ClearFile.seeded_prefix_descent` lifts the remaining prefix loss through the reached
stages at a sampled seed. `ClearFile.seeded_verifier_target` identifies the replay and
primitive-report terms in the deployed false-file game. `HistoryExtraction.from_stage_openings`
and `HistoryExtraction.from_selected_chain` state the budgeted composition once the
one-stage contract holds.

For clear-file work, start with [ClearFile.table_work_floor](History/ClearFile/Work.lean).
It compares a target success probability with the covered loss at every relevant lower
price. `ClearFile.half_success_price` supplies a separate output-length floor.
`ClearFile.accepted_on_every_seed` checks a zero-step control. It exercises no pending fold.

`ClearFile.seven_attempt_bound` specializes the retry calculation. When each reached attempt
rejects with probability at most one half, seven attempts exhaust with probability at most
1/128. A k-step false submission must exhaust at least 65 − k batches to return no report.
[The tail proof](../Proofs/History/Checkpoint/Replay/ExhaustionTail.lean) conditions on the
actual earlier retry tapes. Its bound is at most 1/2 for k ≤ 64. Moving this fraction of
false acceptance to the left leaves a factor of two on the primitive rates.
`ClearFile.fixed_retry_obstruction` shows why the premise needs a producer that can
change its answer. See [the trust boundary](../../../TRUST.md) for the remaining costs.

For one deployed proposal per attempt, `ClearFile.reached_site_bound` reduces the
half-rejection condition to [the reached site budget](../Proofs/History/Checkpoint/Replay/SingleProposal.lean).
`ClearFile.repeated_challenge_ceiling` bounds the repetition term by 2⁻¹²⁷ with 128
padding bits and at most q⁵/2 prior queries. Rejection, invalid openings and long traces
need separate estimates on the selected producer.

[ClearFile.uniform_word_transfer](History/ClearFile/Sampling.lean) compares the actual
sampler at a fresh address after fewer than q⁵ queries to uniform replacement words on
the same reference permutation. For producer and attempt caps w ≤ 2¹⁰⁰, `ClearFile.capped_replay_trace`
and `ClearFile.reached_sampling_error` bound 448 times the sampling error by 2⁻¹¹⁹ at
each accepted pending fold through 64 batches.
The bound includes the cost of excluding previously used replies. The comparison leaves
the success of the continuation open. `ClearFile.average_replay_bound` charges difficult
prefixes according to how often replay reaches them. `ClearFile.average_replay_work`
takes a bound on that average loss and producer overflow, plus the machine and hardness
premises at the reporter budgets. `ClearFile.pending_replay_cutoff` shows why the
attempt cap matters. While each batch starts with a pending row, the current search
repeats the previous stage. Once the doubled costs exceed the cap, a pending row with
a nonzero fresh commitment cannot pass the next batch.

`ClearFile.cached_batch` proves that a batch with saved physical replies makes the
same transition as a checked batch with the stage trace length added to its cutoff.
For an accepted original with producer bound S, `ClearFile.cached_history` preserves
the claim through 64 batches and bounds calls by S + 448L with L new calls per probe.
Terminal validity is conditional on reaching a terminal result. With one proposal
per attempt, `ClearFile.cached_history_loss` bounds pending probability by 2/5 plus
the weighted excess for this search.

[ClearFile.cached_false_outcome](History/ClearFile/Cached.lean) follows a false
accepted submission through the same taped run under a producer query bound for
all replies. It gives a pending fold or a
state, accumulator or kernel report. The accumulator report binds the original
accepted bytes. With equal producer and probe caps w, `cached_program_calls` and
`cached_equal_caps` allow at most 449w queries per reporter plus 330 for the state branch.
For a source matching the attacker on the deployed permutation, `cached_seeded_bound`
charges producer overrun and 5/3 times the sum of mean excess and three success rates.
Mean excess counts zero outside capped false submissions and averages over all seeds and tapes.
`cached_work` needs such a source for each admitted attacker, bounds on overrun and
excess, priced implementations with bounded disagreement, and three hardness bounds.
`cached_tape_cap` and `cached_average_price` let the machine price depend on the tapes
fixed before setup. The excess, physical machine costs and hardness remain open.

[ClearFile.conditional_hundred_bit_floor](History/ClearFile/Work.lean) lists the missing
machine and hardness premises for a half-success work comparison. For each fixed pair
of attacker and replay tapes, a reporter must realize its output on every seed.
`ClearFile.lookup_reporters` meets the machine condition alone. At its price,
`ClearFile.lookup_hardness_limit` forces the seeded kernel allowance to be at least one.

[Security.critical_pair_evidence](Security/Reductions/InteractiveFold.lean) and
`Security.critical_pair_fallback` use an arbitrary pair of accepted last challenges at
one prefix of a single public-coin strategy. The first gives a density bound when the
candidate fails. The second needs the acceptance threshold and yields short Module-SIS
evidence on a hit. A deployed retry still needs a proof of its conditional distribution.

[Security.checkpoint_from_transcripts](Security/Reductions/FoldCheckpoint.lean)
uses the same seed, statement, public prefix and pre-opening messages, with two
checked responses at distinct allowed final challenges and the first path in the
public space. It returns predecessor evidence or identifies a bad challenge for
the interpolated candidate. `Security.checkpoint_binding` turns unequal interpolated
candidates for the same seed and statement into a short nonzero kernel.
`Security.checkpoint_failure` covers the field checks, 25 sum-check rounds, stacked
reads and the ring checks. The three size theorems bound sets for a fixed candidate.
The work and error calculations are conditional arithmetic. The adaptive rewinding
argument and the connection to the deployed permutation remain open.

`Security.checkpoint_retry_loss` assumes allowed paths and a fixed-candidate hit
rate at most ε for each candidate. With independent uniform draws from the same
finite source, the chance of an initial certificate and no evidence after at most
n additional draws is at most ε + 1/(n+1). `Security.checkpoint_retry_cost` averages
over the initial draw too and charges at most one extra draw in expectation.
`Security.checkpoint_retry_evidence` checks returned evidence below the fold cap.
The source may fail to produce the first certificate. The joint loss excludes that case.

[Security.checkpoint_table_extraction](Security/Reductions/CheckpointTable.lean)
includes the chance of missing the second response. It fixes the seed and statement
and uses an independent uniform finite oracle. The source selects a visited final
address and supplies a checked transcript on an allowed path. Two successes at
that address with identical other replies must preserve the prefix and messages
through the last challenge. Each stage input excludes its own reply. The proof
requires the stage log, the verifier schedule, at most one final verifier address
and at most Q prover queries. With m retries at the final address and n further
certificate draws, the joint probability of selection and no evidence is bounded by
(Q + 1)·(1/5⁶⁴ + 1/(m+1)) + (236 + 25Q)/q² + 2/5⁶⁴ + 1/(n+1).
`Security.checkpoint_table_evidence` verifies the output under the source
conditions. `Security.checkpoint_table_executions` bounds the expected number of
source evaluations by 2(Q + 2) under the source and query limits. Identifying
selection with actual verifier acceptance and pricing each evaluation remain open.

[Security.adaptive_checkpoint_evidence](Security/Reductions/AdaptiveCheckpoint.lean)
allows the verdict to select the statement after seeing the oracle replies. Each
statement index has its own row in the finite uniform table. A success must pass
the checks on an allowed path. Two successes at one final key with all other
replies fixed must agree through the messages before the opening. Evidence
belongs to the statement in the original verdict.

With at most Q prover queries, at most one verifier row and one final verifier
address, and selection of a visited final address on success,
`Security.adaptive_checkpoint_executions` bounds the expected number of source
evaluations by 3Q + 4. `Security.adaptive_checkpoint_separate` also requires the
verifier schedule, the selected row's query log covering the transcript, and
distinct roles for final and earlier addresses. With m final retries and n retries
of the whole row, the joint loss is at most
(236 + 25Q)/q² + 3/5⁶⁴ + (Q + 1)·(1/(m+1) + 1/(n+1)).

[Security.ideal_checkpoint_acceptance](Security/Reductions/IdealCheckpoint.lean)
instantiates the verdict with v1 checks on a path reconstructed from typed
message keys. The decision tree can choose any key. `Security.ideal_checkpoint_support`
proves that replies outside the tree and verifier's finite support have no effect.
`Security.ideal_checkpoint_original` binds any returned evidence to the original
accepted statement at the fixed seed.

For a finite statement index type, uniform independent table entries and retry
tapes, and at most Q prover queries, `Security.ideal_checkpoint_loss` gives the
same joint bound for acceptance and missing evidence. `Security.ideal_checkpoint_length`
counts 33 verifier queries. `Security.ideal_checkpoint_executions` and
`Security.ideal_checkpoint_queries` bound mean source evaluations by 3Q + 4 and
their query allowance by (3Q + 4)(Q + 33).

[Security.ideal_encoding_requests](Security/Reductions/IdealEncoding.lean)
maps all 33 typed queries to the deployed transcript operations and byte counts
for a decoded fold file. `Security.ideal_encoding_programmed` reproduces the
challenge path under any replacement byte oracle. For two files with fewer than
64 prior folds at the same application, seed and final checkpoint,
`Security.ideal_encoding_shared` identifies the inputs and final key or gives
distinct running accumulators with one digest. For an accepted fold claim,
`Security.ideal_encoding_accepts` requires that the tree on the deployed table
submits the file transcript at its statement index.

[Security.byte_checkpoint_returned](Security/Reductions/ByteCheckpoint.lean)
uses the opening submitted by the prover and derives the round messages under
the byte replies of that execution. `Security.byte_checkpoint_log` gives the
checked run's byte requests after fixing the direct permutation replies.
`Security.byte_checkpoint_located` puts a fixed candidate's bad challenge
before the last request in the checked log of the original run.

[Security.permutation_checkpoint_original](Security/Reductions/PermutationCheckpoint.lean)
binds the recovered openings or binding failure to the original accepted
statement. Fix the application and seed. Each permutation answers both the
duplex reads and direct forward calls. With a guarded mixed bound N < q⁵,
`Security.permutation_checkpoint_pairs` pays for the first replay using m
finite bit samples. `Security.permutation_checkpoint_loss` adds the reached
digest collision probability and a worst fixed-candidate read error plus
1/(n+1) for each reachable statement.

`Security.permutation_checkpoint_stopped_loss` gives a second bound. Only an
invalid candidate triggers the outer search. Let r be the probability that a
fresh trial fails to give a usable pair for that statement. Let b be the
probability of an earlier bad read for the fixed statement and candidate
in a fresh execution. Charge rⁿ + b·(1 + r + … + rⁿ⁻¹) on that branch, with
an empty sum for n = 0. `Security.permutation_checkpoint_identity` multiplies
the mean pair trace length by one plus the expected number of extra trials.
`Security.permutation_checkpoint_range` bounds that expectation between zero
and n.

[Security.permutation_read_fixed](Security/Reductions/PermutationFront.lean)
bounds b for every fixed statement and candidate when N < q⁵ and the guarded
mixed computation satisfies its query budget. The first three field challenges
use six jointly sampled rate vectors. For each of 25 sum-check rounds, the
mixing challenge and both ring tests, the test is fixed across clean accepted
runs sharing the statement and first visit. The proof accounts for previously
used outputs and ring decoding bias. No independent delta error is charged.
`Security.permutation_read_loss` pays the bound per expected extra trial.
`Security.permutation_read_support` gives the alternative allowance summed
over reachable statements.

`Security.permutation_read_threshold` calculates when the read allowance
alone falls below 2⁻¹⁰⁰ or 2⁻¹²⁰. Any original accepted submission under the
same query bound forces N ≥ 25. Hence `Security.permutation_read_component`
rules out a per-trial allowance below 2⁻¹²⁰ in that case. The first replay
charge with seven retries already exceeds one by `Security.permutation_read_seven`.

[Security.permutation_retry_miss](Security/Reductions/PermutationRetry.lean)
bounds the first replay under the same mixed query bound. With s extra bits,
both ratios between the actual draw probability and uniform probability
are at most d = 1 + 2⁻ˢ. Thus the expected search length at a fixed site is
at most d times the uniform mean. The timeout charge uses that comparison
at m+1 draws. The chance of repeating the original decoded challenge costs
one more factor of d. `Security.permutation_retry_loss` retains the outer
timeout, reached digest collision and read charge per expected extra trial.

`Security.permutation_retry_example` checks the formulas at N = 2²⁰,
m = 2¹⁴² and s = 16. The first replay allowance is below 2⁻¹²¹ and the
mean draw bound is below 1,048,593. `Security.permutation_retry_margin`
adds one read allowance and 2⁻¹⁰⁴ and checks that the sum is below 2⁻¹⁰⁰.
The example leaves the actual extra trial count and residual probabilities
unconstrained. `Security.permutation_retry_work` counts primitive calls in
reached pair traces. Physical execution costs, digest and binding hardness,
and transfer to the fixed permutation remain open.

### Returning to the initial query

[Security.permutation_return_pool](Security/Reductions/PermutationReturn.lean)
characterizes the private draws for a clean first pair. Each draw uses a
uniform completion of the original query history and independent first
replay bits. The outer search stops on the first clean pair that selects
the same initial input and history. It skips the search when the original
pair already gives evidence. `Security.permutation_return_original`
certifies the output for the original statement. A digest collision must
involve a file with that statement.

For a guarded mixed bound N < q⁵, `Security.permutation_return_loss`
bounds the joint probability of acceptance and missing evidence by the
first replay allowance, N/(n+1) and one prediction allowance. For each
initial input and history the proof selects the most frequent invalid
statement and opening pair. Repeating an invalid pair costs at most the
probability of that prediction. `Security.permutation_return_prediction`
bounds its bad reads even when earlier forward queries came from the
producer. The extractor does not need to compute a most frequent pair.

`Security.permutation_return_work` bounds the expected total price by
N+1 times the mean price of one pair program, for any nonnegative integer
price on its permutation and bits. `Security.permutation_return_example`
checks N = 2²⁰, m = n = 2¹⁴² and s = 16. Adding 2⁻¹⁰⁴ to the missing
evidence probability still gives less than 2⁻¹⁰⁰. The mean pair trace
charge is below 2⁶². The example leaves physical costs, witness-only
failure and deployment security open.

### Finite private replay

[`Security.permutation_sampling_trace`](Security/Reductions/PermutationSampling.lean)
fixes a consistent forward history and a codec for M outputs with M ≤ 2ʷ.
It equates the mean score on finite tapes, counting aborts as zero, with
the mean over uniform completions weighted by the probability that the
ordered trace survives. Each new input uses a packet of k independent
w-bit proposals. Repeated inputs keep their answers. Survival can depend
on the trace, so conditioning on success can change the distribution.

`Security.permutation_sampling_route` recognizes the selected return key
from the bits, result and ordered log. `Security.permutation_sampling_label`
shows that equal observations give the same invalid candidate label.
For a reached key, `Security.permutation_sampling_original` ties every
output to the original accepted statement, including the two collision
alternatives.

For a guarded mixed bound N < q⁵, `Security.permutation_sampling_loss`
adds at most gᵏ times N times the mean pair-call bound to the joint loss.
Here L = N + 3N + 1 + 2Nm covers the saved prefix and the private program,
and g = 1 − max(q¹⁶ − L, 0)/2¹⁰²⁴. The proof charges the private trials
reached before stopping, including the selected trial. At the preceding
example parameters and k = 4, `Security.permutation_sampling_fee` bounds
this extra term by 2⁻¹⁵⁴. `Security.permutation_sampling_example` retains
the 2⁻¹⁰⁴ margin against 2⁻¹⁰⁰. The cost of replaying a recorded log and
the physical resources needed for the finite tapes remain open.

### Work on finite replay tapes

[`Security.permutation_work_plan`](Security/Reductions/PermutationWork.lean)
bounds the expected price of the metered interpreter for a consistent
prefix and M ≤ 2ʷ. It pays for the query that fails, so no completed
trace is required to charge an interrupted run. The allowance charges a
packet on every query, while the interpreter charges one only on a fresh
private input with fuel. A retry coin is charged before its probe begins.
For a successful draw at a reached key, `Security.permutation_work_prefix`
allows any replacement of the unread inner coins without changing the
return decision or the result of joining the two pairs.

`Security.permutation_work_original` ties each metered output to the
accepted statement. `Security.permutation_work_loss` preserves the joint
failure probability for any prices. With guarded mixed bound N,
`Security.permutation_work_stopped` charges at most N+1 times the
single-program mean allowance. When N < q⁵,
`Security.permutation_work_mean` substitutes the call and retry bounds.
For an integer cap B, `Security.permutation_work_tail` adds the mean
allowance divided by B+1 for accepted runs exceeding B.

At N = 2²⁰, m = n = 2¹⁴², s = 16 and k = 4,
`Security.permutation_work_example` bounds expected pair starts by
2²⁰ + 1, queries by 2⁶², inner probes by 2⁴¹ and charged bits by 2⁷⁴.
Each private packet costs 4,096 bits even on first-proposal success.
Each probe costs 336 bits on original and private runs.
`Security.permutation_work_example_tail` bounds joint acceptance and
either missing evidence or more than 2¹⁷⁸ charged bits by 2⁻¹⁰⁰. This
accounts for a tail event.

### Private cache work (L2)

[`Security.permutation_cache_plan`](Security/Reductions/PermutationCache.lean)
proves the same value, including the log or an abort, for every plan and
tape with M ≤ 2ʷ. One unit counts a visited path level or an allocated
node. A lookup visits at most w+1 levels. Updating both trees costs
4(w+1) units. A packet checks at most k paths and saves at most one
entry. An out-of-range proposal skips the tree. The range comparison
and the conversion between a block and its bit path still need pricing.

Under guarded mixed bound N, `Security.permutation_cache_recovery`
charges at most 4,100N units to load the reached prefix once. Each
private trial reuses the starting trees, so a trial cannot inherit new
entries from another trial. `Security.permutation_cache_original`
binds returned evidence to the original statement. For N < q⁵,
`Security.permutation_cache_mean` bounds the expected units and
`Security.permutation_cache_tail` charges separate tails on the same
sample, counting missing evidence once.

At the preceding parameters, `Security.permutation_cache_example` gives
a mean below 2⁷⁵ units. The probability of acceptance with missing
evidence, more than 2¹⁸⁰ units or more than 2¹⁷⁹ charged bits is below
2⁻¹⁰⁰. These are thresholds for counting failures. A physical cutoff
and tape transition costs remain open. The [three-element cache
tests](../../tests/Meta/CacheNonVacuity.lean) exercise repeated
queries with exhausted fuel and rejection of used and out-of-range
words. A production accepted run and a witness-only bound remain open.

### One random tape for forward recovery (L2)

[`Security.permutation_stream_pair`](Security/Reductions/PermutationStream.lean)
reconstructs the metered pair plan on every supplied retry tape. The
new plan requests a coin before a probe. On a private cache miss with
fuel, it requests one whole packet. Unused coin positions in a returned
log receive zeros. The stopping and joining decisions agree with the
original for every reached key.

For a fixed application, seed, producer and public forward permutation,
`Security.permutation_stream_limit` bounds every branch before it
requests randomness. A retry consumes 320+s bits. A packet consumes
1,024k bits. Both sources share the same remaining budget across all
trials. `Security.permutation_stream_law` compares the distribution on
a single uniform bit vector to the original independent tapes, with
runs exceeding the cap counted as exhaustion. The output distinguishes
exhaustion (`none`), a completed miss (`some none`) and returned
evidence (`some (some e)`). `Security.permutation_stream_original`
binds that evidence to the accepted statement for every tape.

With a uniform public permutation and guarded mixed bound N < q⁵,
`Security.permutation_stream_bound` charges joint acceptance and
either kind of miss. At N = 2²⁰, m = n = 2¹⁴², s = 16 and k = 4,
`Security.permutation_stream_example` stays below 2⁻¹⁰⁰ with 2¹⁷⁸
bits. `Security.permutation_stream_small_cap` shows why this particular
estimate cannot certify the same target at a 2¹⁰⁰-bit cap. Its tail
term exceeds 2⁻²⁸. The [small stream tests](../../tests/Meta/CacheNonVacuity.lean)
check read order, exact exhaustion, early return and rejection one bit
short.

### Same-run predecessor witnesses (L2)

[`Security.permutation_witness_partition`](Security/Reductions/PermutationWitness.lean)
splits acceptance exactly for one application, seed and producer.
`Security.permutation_witness_pair` gives both openings for the original
file. `Security.permutation_witness_digest` ties a checked collision to its
running accumulator. The other report must solve the seeded Module-SIS
instance. `Security.permutation_witness_sizes` gives 253,192 bits for a
tagged accumulator pair and 2³¹ + 8 bits for a tagged kernel. The reader
input also includes the framed key. Only canonical reports produced
from returned evidence satisfy the reader contract.

`Security.permutation_witness_seeded` averages over a uniform 32-byte
seed and uniform prover bits before the forward permutation and replay.
With the guarded bound 2²⁰ for every seed and tape, s = 16 and k = 4,
`Security.permutation_witness_short` bounds joint acceptance and missing
evidence by 3/2000 at m = n = 2³² and cap 2⁸³.
`Security.permutation_witness_long` bounds the same event by 2⁻¹⁰⁰
at m = n = 2¹⁴² and cap 2¹⁷⁸.

`Security.permutation_witness_reports` composes two readers with a
supplied machine for the framed reports. Under bounds ε and δ on the
respective output games at those profiles, at least half acceptance
and a producer bound of 978,961 calls on every seed and prover tape,
`Security.permutation_witness_fixed` gives a joint witness probability
of at least 997/2000 − ε − δ for the short parameters.

`Security.permutation_witness_observed` bounds input length by
256 + b + cap + 2048J bits. These encode the seed, b prover bits,
the replay tape and at most J forward input-output pairs. The observer
can choose queries using both tapes and earlier replies. Trials with
identical observations retain their original weights in the machine
cost. The [width test](../../tests/Meta/CacheNonVacuity.lean) shows
that encoding the entire ideal permutation would require more than
2¹⁰²⁰ bits on some input.

`Security.permutation_witness_guard` charges 69,615 additional calls for
verification and the guard. At the same producer bound and half acceptance,
`Security.permutation_witness_breadth` rules out a small catalogue on at
least 8/33 of seed and prover tape pairs. For each such pair, either some
accepted row has a zero fresh commitment or the set of possible accepted
rows as the permutation varies has more than 2¹²⁷ elements. The catalogue
can depend on both the seed and the prover tape.

### One-step replay from uniform bits · L2 verified

[`Security.permutation_observer_reconstruct`](Security/Reductions/PermutationObserver.lean)
recovers the original row and the exact private replay result from the
observer's input under `Guarded F N`. Its log has at most J = 3N + 1 + 2Nm
pairs. For `ProducerBound F 978961`, `Security.permutation_observer_short_price`
and `Security.permutation_observer_long_price` bound the mean by 2⁴²
forward calls and 2⁵³ log bits under the ideal permutation.

`Security.permutation_observer_length` and `Security.permutation_observer_read`
give the exact length and round trip for the uniform input. It has
256 + b + cap + 1024hJ bits. For a guarded producer,
`Security.permutation_observer_real` ties each successful simulation
to one compatible permutation and its original row.
`Security.permutation_observer_transfer` charges exhaustion of h proposals
for a fresh answer, in addition to the private replay loss.

For the same producer bound and h = 4, `Security.permutation_observer_short`
and `Security.permutation_observer_long` bound ideal acceptance by the sum
of finite witness, kernel and digest probabilities plus 3/2000 and 2⁻¹⁰⁰
respectively. At half ideal acceptance, `Security.permutation_observer_witness`
gives at least 997/2000 − ε − δ finite witness probability for the short
profile. This requires a report machine on uniform input and output game
bounds ε and δ at its two derived profiles. The [decoder tests](../../tests/Meta/CacheNonVacuity.lean)
use three ranks. An accepted production instance, a priced implementation,
hardness estimates and full history transfer remain open.

[`Security.permutation_observer_history_limit`](Security/Reductions/PermutationObserver.lean)
checks the cost of repeating the same probability allowance. For
N < q⁵, 64 times `returnBound` can fit 2⁻¹⁰⁰ only if N ≤ 17,772.
`Security.permutation_observer_guard_limit` rules out the current
N = S + 69,615 allowance in this calculation for all retry counts.
The [proof](../Proofs/History/Checkpoint/Ideal/HistoryAllowance.lean)
uses the read term alone. A joint history analysis could count shared
events once. The result does not establish a history attack.

### Emitting both predecessor witnesses · L2 verified

[`Security.permutation_extractor_machine`](Security/Reductions/PermutationExtractor.lean)
compares two games. In both, a family F sees the sampled 32-byte seed
and its b private bits and chooses the application and adaptive producer.
Its mixed query budget is at most 978,961 on every such input.

1. `Security.permutation_extractor_acceptance` averages acceptance over
   the seed, producer bits and a uniform permutation shared by the
   producer and verifier.
2. `Security.permutation_extractor_game` averages over the seed, producer
   bits, private replay bits and public sampling bits. The extractor
   receives exactly these bits. [`pairWin`](../Proofs/History/Checkpoint/Ideal/PairGame.lean)
   requires a simulated row and canonical output decoding to a running
   witness at its fold count and a fresh witness for that row.
   If `finiteRun` returns `none`, the trial scores zero. If a row exists,
   any output valid for it wins. The projected machine emits empty bits
   when replay supplies no pair. The game never conditions on acceptance.
3. `Security.permutation_extractor_original` gives an accepted row and
   decoded witnesses in a compatible ideal execution when success is
   positive and the producer bound holds. This is an existence result.
   It supplies no accepted production instance.

The hypothesis [`ReplaySize.output`](../Proofs/History/Checkpoint/Ideal/PairProfiles.lean)
requires a machine at budget p for the **joint** output on every trial.
The earlier report machine alone cannot supply this premise. The
[regression tests](../../tests/Meta/CacheNonVacuity.lean) check that its
report erases the pair, that the new frame preserves it and that an empty
output loses. The new frame holds at most 4,294,968,339 bits. The machine
step budget is a mean over all trials, separate from that width.

[`project_pair` and `project_report`](../Proofs/History/Checkpoint/Ideal/JointOutput.lean)
charge each physical reader. At the resulting report cost followed
by the kernel or digest reader, assume uniform-input success bounds ε
for seeded Module-SIS and δ for a digest collision tied to the original
running accumulator. At `pairCost p`, the projected machine then wins
with probability at least ideal acceptance minus ε, δ and the selected
loss of 3/2000 or 2⁻¹⁰⁰. The bound is useful only when positive. The
joint machine, hardness estimates, reached history and fixed-permutation
transfer remain open.

### Sharing reads across 64 submitted rows · L2 verified

[`Security.permutation_history_stage_count`](Security/Reductions/PermutationHistory.lean)
covers one producer with a fixed application and seed and mixed query
budget S. The producer may adapt its queries to earlier replies. It
returns 64 optional submissions before replay. Projection i filters for
fold count i and runs the guarded verifier. The projections need no
assumption that adjacent rows form a chain.

At each eligible stage, a key records the next query and the complete
earlier log. [`CanUse`](../Proofs/History/Checkpoint/Ideal/StageKeys.lean)
asks whether *some* completion of the prefix yields a clean accepted row
using that key. This keeps the charge independent of the current reply.
[`shared_fold`](../Proofs/History/Checkpoint/Ideal/SharedFold.lean)
forces the same fold count across such completions. Distinct projections
therefore pay for disjoint keys. At most S keys come from the common log
and at most one more per projection comes from verification.
`Security.permutation_history_reads` bounds the sum over all predictors,
one per index, by one read allowance at N = S + 69,615 < q⁵.
`Security.permutation_history_shared` also applies to separate producers
given clean row indexing, guarded budgets N, N < q⁵ and mean union size
at most N at every eligible stage.

[`Security.permutation_history_long`](Security/Reductions/PermutationHistory.lean)
and `Security.permutation_history_short` take S = 978,961. Draw one
uniform permutation and one independent uniform private tape. Reuse
both across all 64 replays. A miss occurs if some accepted projection
lacks evidence for its original statement. The read term is shared.
Each row still pays for replay, retries, sampling and tape exhaustion.

| Both retry limits | Tape bits | Joint miss probability |
| --- | --- | --- |
| 2³² | 2⁸³ | < 47/500 |
| 2¹⁴² | 2¹⁸⁴ | < 2⁻¹⁰⁰ |

`Security.permutation_history_account` bounds full acceptance by the
sum of four probabilities. They count recovery of every valid pair,
any successful seeded Module-SIS report, any digest collision report
tied to its row, and any miss. Outcomes on different rows can overlap.
With full acceptance at least 1/2, `Security.permutation_history_pairs`
gives a short-profile lower bound of 203/500 on the sum of the first
three probabilities. To bound pair recovery alone, subtract both report
probabilities. Empty batches have zero misses and zero full acceptance.

The [tests](../../tests/Meta/CacheNonVacuity.lean) compare the shared
calculation with repeating the old bound and check missing and misindexed
rows. The next experiment allows rows chosen using earlier private
replays. Full acceptance for a production batch, physical runtime,
hardness estimates and transfer to Poseidon2 remain open.

### Adaptive kind-14 history · L2 verified

[`Security.permutation_chain_failure`](Security/Reductions/PermutationChain.lean)
starts with one fixed application and seed. A bounded producer queries
the forward permutation and the duplex, then supplies the step count,
endpoints and optional file. [`Accepted` and `Returns`](../Proofs/History/Checkpoint/Ideal/ChainBytes.lean)
use the kind-14 v1 verifier and require the final history to witness a
valid run with the submitted length and endpoints. The verifier uses
its fixed v1 hash even in the experiment with a uniform oracle. Failure
is joint acceptance and absence of such a history.

The [walk](../Proofs/History/Checkpoint/Ideal/ChainWalk.lean) visits fold
counts 63 through 0 on one common permutation, with a separate uniform
private tape per index. Earlier replay outputs choose later pending
files. A stage only advances at its own fold count. At each index, the
prior log supplies cached replies and an additional L forward calls
are available. [Prefix inclusion](../Proofs/History/Checkpoint/Ideal/ChainPrefix.lean)
lets the final pre-update log cover earlier queries. [Resampling](../Proofs/History/Checkpoint/Ideal/ChainRisk.lean)
replaces the current unused tape coordinate, preserving the distribution
of the selected producer. This justifies sharing the read allowance
without conditioning the uniform permutation on a reached row.

For a producer with mixed query bound S and S + 63L ≤ 978,961,
`Security.permutation_chain_short` bounds the ideal probability of
`Lost` by 47/500 and `Security.permutation_chain_long` by 2⁻¹⁰⁰.
The retry, sampling and per-index tape parameters match the batch
profiles above. `Lost` means an accepted projected row lacks evidence
on the full replay at its own tape. The capped update may stop sooner.

| Additional event | Why it matters |
| --- | --- |
| `Disagree` | A pending fold accepted by the fixed scheme does not pass the projected oracle check. Impossible at the pinned permutation by [`pinned_check`](../Proofs/History/Checkpoint/Ideal/ChainVerify.lean). |
| `Timeout` | An accepted row needs more than L additional queries after caching. |
| `Reports` | The path produces a digest collision at an accepted row or ends with a valid state-hash collision or seeded Module-SIS break. |

`Security.permutation_chain_ideal` adds all three probabilities to the
long loss. `Security.permutation_chain_deployed` charges the pinned
timeout, report and lost probabilities directly. To substitute the ideal
loss, `Security.permutation_chain_transfer` requires an explicit bound δ
on the increase in `Lost` at fixed Poseidon2. All other probabilities
in that conclusion remain pinned.

`Security.permutation_chain_budget` charges S + 64L in mixed query cost for
the final state. The last update is outside every pre-update producer.
`Security.permutation_chain_limit` gives L ≤ 15,539 even at S = 0.
The standalone public-plan ceiling exceeds this allowance. It cannot
exclude timeouts. Their actual rate, physical costs for local replay,
hardness bounds and δ remain open. The [test](../../tests/Meta/CacheNonVacuity.lean)
checks an accepted zero-step input, its recovered empty history and
the long bound. Positive-length recovery remains uninstantiated.

### Private replay of the original file (L2)

[The private walk](Security/Reductions/PermutationPrivate.lean) fixes a v1 key
and a producer. Sample one uniform forward permutation and 64 independent
uniform private bit strings. The producer can query that permutation directly
and through the duplex. It submits the step count, both endpoints and optional
kind-14 bytes. Acceptance uses the fixed v1 verifier even in the ideal experiment.
[Failure](../Proofs/History/Checkpoint/Ideal/LocalFile.lean)
means that verifier accepts and the walk fails to return a valid witness list
of exactly the submitted length connecting those endpoints.

At indices 63 down to 0 the extractor observes the current stage and the
matching row transcript. It keeps the public replies, then fills unanswered
queries from that index's private tape. Only a recovered opening advances the
pending fold. [Averaging over compatible permutations](../Proofs/History/Checkpoint/Ideal/Posterior.lean)
preserves the ideal mean. Six 1024-bit attempts per fresh answer limit sampling.
Exhaustion counts against the evidence bound. For retry count m and inner bit
budget b the tape width is b + 6144 × (3N + 1 + 2Nm) with N = 2²⁰.

- `permutation_private_budget` gives S + 64 × 1989 public weighted calls at
  producer budget S. The numerical loss bounds require S ≤ 853654.
- `permutation_private_short` and `permutation_private_long` bound the probability
  that any reached row checks under the sampled permutation and yields no
  evidence. The bounds are 47/500 for (m, b) = (2³², 2⁸³) and 2⁻¹⁰⁰ for
  (2¹⁴², 2¹⁸⁴). Both are joint bounds before conditioning on acceptance.
- `permutation_private_ideal` adds verifier disagreement and reports of digest
  collisions, state collisions or relation breaks. For the pinned permutation
  disagreement is impossible. `permutation_private_transfer` assumes that the
  pinned miss rate is at most the ideal rate plus δ. The report rate and δ,
  setup sampling, preprocessing and local computation still need bounds.

[The reference test](../../tests/Meta/CacheNonVacuity.lean) checks a zero-query
one-step submission for every seed and starting state. It accepts with
probability one and reaches a checked pinned row on every tape. The empty
file test returns the empty history. The positive-length reference case
exhibits an obstruction to this extractor.

### Constant submissions (L3 counterexample)

Fix a key and any producer whose output arguments are the same for every
permutation. The producer may query the permutation. If the fixed v1 verifier
accepts and the submitted length is positive, [permutation_constant_failure](Security/Reductions/PermutationConstant.lean)
holds for every profile, tape and permutation. The proof uses three facts.

1. Two copies of the same opening interpolate to a zero fresh witness.
   [The fresh relation rejects it](../Proofs/History/Checkpoint/Ideal/ConstantOpening.lean),
   even when the commitment is zero. Both comparisons yield the same invalid
   candidate, so the fallback cannot expose a discrepancy.
2. [The walk stays in its initial state](../Proofs/History/Checkpoint/Ideal/ConstantFile.lean).
   It returns no positive-length history and emits no collision or break report.
3. Pinned checks agree, so the missing-evidence event has probability one.
   At S ≤ 853654 the long ideal miss rate is below 2⁻¹⁰⁰ and ideal disagreement
   exceeds 1 − 2⁻¹⁰⁰. Any δ satisfying the transfer premise exceeds 1 − 2⁻¹⁰⁰.

For every seed and start, `permutation_constant_example` supplies a precomputed
one-step submission and a valid encoded history. The producer uses zero
mixed queries. It is free to precompute the file. The [tests](../../tests/Meta/CacheNonVacuity.lean)
check failure, zero reports and rejection of a transfer allowance of 1/2.
They also check that restricting loss to accepted false files excludes this
honest example.

[permutation_false_iff](Security/Reductions/PermutationFalse.lean) concerns
the joint event of accepting a statement with no valid run and missing replay
evidence. For fixed key and 0 ≤ δ ≤ 1 − 2⁻¹⁰⁰, the transfer inequality for
every producer of mixed cost at most 853654 is equivalent to the absence of
any false accepted argument tuple for the key. A hypothetical false tuple
itself gives a zero-query producer. Applying this premise to every application
at a given seed excludes every raw false file at that seed by
`permutation_false_raw`. This is a conditional implication. The theorem
does not rule out a work-bounded reduction averaged over sampled setup.
The positive security claim remains at L2.

## Replay after submission and the price of writing a file

[PermutationSeeded](Security/Reductions/PermutationSeeded.lean) fixes one machine before
sampling a uniform 32-byte seed and independent uniform machine tape. The machine sees
the seed and writes the application, endpoints, step count and optional proof. Both
experiments decode those bits once. They replay a constant submission using fresh private
tapes. The ideal experiment samples a uniform permutation for replay. The pinned experiment
uses the fixed v1 permutation. Both check **false acceptance** with the original v1 verifier,
including absence of a valid run for those endpoints. The ideal experiment never reruns
the machine on its sampled permutation.

Let p be false acceptance over seed and tape. Count a loss only when that same false file
also loses replay evidence. A decoding failure contributes zero. For every replay profile
`permutation_seeded_pinned` gives pinned loss p. For the long profile,
`permutation_seeded_gap` bounds pinned minus ideal loss between (1 − 2⁻¹⁰⁰)p and p.
These are joint probabilities. With the same admissible machines and price on both sides,
the minimum price for gap at least (1 − 2⁻¹⁰⁰)t is at most the price for false acceptance
at least t, which in turn is at most the price for gap at least t
(`permutation_seeded_lower`, `permutation_seeded_upper`). The transfer premise in
`permutation_seeded_transfer` thus demands almost the whole desired bound. This is L2.
It gives no transfer theorem for a producer that changes its answers during replay.

[PermutationPrice](Security/Reductions/PermutationPrice.lean) counts retained advice in
tabulated control, tape bits and expected transitions at input length 256. It leaves
offline preparation time free. A total machine must clear arbitrarily long input.
With one internal state it would follow the same control flow until halting for every
input length. With at least two states, each output push costs one instruction and at
least two table bits. Every false file needs at least 8,205,993,688 bits in the framed
argument encoding. At price w and false acceptance at least t, `permutation_price_output`
gives 12 × 8,205,993,688 × t ≤ max(w − 19, 0)². At t = 1/2 the price is at least
221,911. `permutation_price_replay` only requires coverage above this output constraint.
It still needs one covered source per machine and a combined loss below t.

[PermutationProducer](Security/Reductions/PermutationProducer.lean) fixes one machine and
a query cap before drawing the uniform seed and independent tape. A canonical 1,024-bit
request below the cap appends the forward reply to the input. The same machine restarts
on this longer input with the tape truncated or padded with zeros. Otherwise its output
is final. The meter charges control, initial tape, transitions and one unit plus the
new tape width per reply. The price reserves all slots, even after an early stop.
It excludes offline work, encoding, copying and verifier time. `permutation_producer_half`
retains the 221,911 floor at success 1/2. The stronger `permutation_producer_floor` requires a retry guarantee
and primitive bounds on the derived capped replay for every eligible machine.
For a fixed seed, `permutation_producer_timeout` allows correlated tapes and rerun counts
on a finite uniform space. It assumes a mean count bound and covers producer steps only.

[PermutationResponsive](Security/Reductions/PermutationResponsive.lean) uses a separate
private replay. In `permutation_responsive_loss`, the producer has at most 853,654 queries.
Let p be joint pinned false acceptance.
The original pinned false-file test selects both worlds. Each replay retains the selected
application and can change the other arguments. A changed application yields rejection.
The signed difference in missed evidence plus pinned report mass covers (1 − 2⁻¹⁰⁰)p.
The difference alone covers the mass of false files whose projected output cannot change,
less 2⁻¹⁰⁰p. At zero queries this mass equals p (`permutation_responsive_zero`).
The test `zeroQueryGap` proves the resulting lower bound. These are L2 results. Bounding the
difference and the reports for deployed machines remains open.

The one-query controls `honestResponsive` and `honestInert` are L3 for honest acceptance
and response sensitivity. At the same price below 2¹⁰⁰ (`permutation_responsive_cost`), two machines query the same address and emit the same valid file for
a preselected seed. One ignores the answer. The other can change a decider opening while
retaining the statement. The first execution of the responsive machine accepts and admits
such a change with probability at least 2⁻²⁵⁶ over setup. The changed file decodes (`permutation_responsive_decode`).
No second acceptance or successful extraction follows.

[PermutationDeadline](Security/Reductions/PermutationDeadline.lean) gives a timed test
of the same producer. It stores one initial tape and a finite list of restart widths,
charging one query slot and the tape width per entry. All restarts in a session share
a transition clock. A timeout emits the empty list. The bill also includes finite
control and all reserved transitions. The first call gets a threshold T in the proof.
Later calls have a reserve of time(m) × 2^tape(m) at each possible input length m.
This reserve can be exponential. A fresh session gets its own clock.

For any fixed setup seed, `permutation_deadline_tree` bounds the probability over the
uniform tape of changing any branch by time(256)/(T+1). This covers every alternative
permutation on the same seed and tape. With T = 4 × time(256), `permutation_deadline_half`
takes false acceptance at least 1/2 to a single tape with density above 1/4 over setup
and a bill at most four times the original price. The tape is fixed before the uniform
seed. `permutation_deadline_law` allows an arbitrary independent distribution for an
already timed device. No clock guarantee for that distribution follows from uniform
expected time. The L2 reduction in `deadlineTarget` needs hardness below 2¹⁰² for those
devices to obtain the 2¹⁰⁰ floor at success 1/2. The L3 test `clockControl` checks
honest acceptance at a preselected seed, a changed opening and a zero-fuel timeout.

[PermutationRestoration](Security/Reductions/PermutationRestoration.lean) studies the
first three verifier draws under the actual additive duplex. Start with a clean accepted
file and retain the permutation log before its initial challenge input. Uniform completions
of that log revisit the same input for the original file. Given any realizable fresh
six-capacity profile, `permutation_restoration_joint` gives the independent uniform law
for the 25, 6 and 1 extension-field coordinates. Without fixing a profile, the error for
any [0,1]-valued test is at most (36 + 12N)/(q⁴ − 1) for a log of length at most N
with N + 6 ≤ q¹² (`permutation_restoration_distance`). At N = 2¹⁰⁰ this component
is below 2⁻¹⁵² (`permutation_restoration_cap_at_target`). The average includes completions
where the producer aborts.

For an original fresh profile, `permutation_restoration_gamma` keeps the first five
permutation outputs, alpha and beta. A uniform new gamma gives a clean accepted return
at the retained input with a different challenge with probability equal to the clean
return rate less q⁻². This can be zero. On return the fold statement agrees or there
is a digest collision. This is an L2 statement for each eligible input.

[PermutationGamma](Security/Reductions/PermutationGamma.lean) gives the L2 bound over
adaptive visits. Fix the application, seed and producer. Sample one uniform permutation
and n independent uniform elements of the quadratic field. The forward program records
the first run and caches the six outputs at the selected input. Each trial derives its
edited permutation from that same cache. The search stops at the first clean accepted
return with the same input and prior log. A repeated gamma at that point counts as a miss.

* Under a guarded query bound N < q⁵, `permutation_gamma_joint_miss` bounds original
  acceptance together with a miss by (N² + N)/(q⁴ − 1) + N(1/(n + 1) + 1/q² +
  (36 + 12N)/(q⁴ − 1)). The last term covers stale capacity profiles.
  `permutation_gamma_success_mass` lower-bounds the return probability by the original
  acceptance probability less this loss.
* `permutation_gamma_return` relates both verified submissions. They share the first
  input, alpha and beta, with distinct gamma. Statement equality is subject to the
  explicit digest collision alternative. No later challenge is held fixed.
* `permutation_gamma_expected_queries` gives N + 6 + N² forward calls on average.
  `permutation_gamma_worst_queries` gives N + 6 + nN even without the room condition.
  For N = 2²⁰ and n = 2¹⁴² the joint loss is below 2⁻¹⁰⁰ and the expected bound is
  below 2⁴¹. At N = 2¹⁰⁰ the term N/q² alone exceeds 2⁻²⁸
  (`permutation_gamma_profile`). These are component bounds for the ideal permutation.

The [one-step test](../../tests/Meta/CacheNonVacuity.lean) instantiates the guard and
checks positive acceptance under the uniform law using the pinned permutation as a
witness. Positive acceptance alone can fall below the loss. The scan controls distinguish
a repeat from a rejection followed by a distinct return. A successful gamma return
on a concrete fixture remains open.

[PermutationForks](Security/Reductions/PermutationForks.lean) gives L2 bounds for a
fixed application, seed and producer. Sample the permutation, gamma tape and replay
bits independently and uniformly. Both final replays use the same bits.

* Under the guarded bound N < q⁵, `permutation_forks_transport` bounds every
  nonnegative cost of the returned permutation by its uniform average, assigning zero
  to a miss. Conditioning on success would change the bound.
* `permutation_forks_saved` identifies two saved forks. Each has a common prefix and
  distinct final ring challenges internally. Across the two roots alpha and beta agree,
  gamma differs and the statements agree or expose a digest collision.
  `permutation_forks_sound` binds any capped report to the original accepted statement.
  The alternatives are valid openings, a lattice collision and a digest collision.
* Under the same guard and room conditions, `permutation_forks_joint_miss` charges
  the gamma loss and two final replay losses for acceptance with no saved pair.
  `permutation_forks_capped_loss` adds the prediction fee, the expected call bound
  divided by L + 1 and the probability of matching invalid labels missed by a fixed
  first-visit predictor. Changing gamma preserves earlier challenges, so agreement
  alone gives no such predictor.
* `permutation_forks_cap` enforces L forward calls. For the uncapped pair program,
  `permutation_forks_worst` assumes the guard and `permutation_forks_expected`
  also requires N < q⁵. With N = 2²⁰, 2¹⁴² retries of each type and slack 16,
  `permutation_forks_profile` puts the expected bound below 2⁴³. At L = 2¹⁴⁷ the
  charges excluding the residual sum to less than 2⁻¹⁰⁰. At L = 2¹⁰⁰ the timeout
  term alone exceeds 2⁻⁵⁸. These bounds omit local runtime and tape generation.

The L3 [one-step control](../../tests/Meta/CacheNonVacuity.lean) uses an honest file
that passes the fixed verifier in every world
([`example_accept`](../Proofs/History/Checkpoint/Ideal/LocalReference.lean)).
Its projected row passes the checkpoint at the deployed permutation. The row's
uniform acceptance probability lies strictly between zero and 2⁻¹⁰⁰
(`gammaAccepted`, `permutation_forks_reference`). The producer repeats that row.
For every permutation, tape and cap the report is empty
(`permutation_forks_reference_empty`).

### Selecting a row before final replay

[PermutationRows](Security/Reductions/PermutationRows.lean) gives an L2 alternative
to the gamma edit. Fix the application, seed and producer. Draw a uniform permutation
and independent bits for the original replay. The verifier and producer share the
permutation. A clean accepted row selects its initial input and pre-visit log.
`permutation_rows_draws` identifies the private sample space with all permutations
consistent with that log, paired with all replay tapes. Draw independently and
uniformly up to n times. Stop at the first clean accepted row selecting the same
input and log. This can change alpha and beta. Only then attempt the final replays.

* Under the guarded mixed bound N < q⁵, `permutation_rows_miss` charges two
  replay losses, N/(n + 1) and one prediction fee for acceptance with no evidence.
  The stopped selection sends at most the uniform mass to each destination,
  counting a miss as zero. This pays for the second replay. A most frequent
  invalid label at each visit bounds repeated labels without giving the extractor
  access to the predictor.
* `permutation_rows_expected` bounds the mean number of forward calls by
  (N + 1)N + 2 × `replayCalls N 0 slack`. `permutation_rows_worst` needs only
  the guard. It charges (n + 1)N + 2(3N + 1 + 2mN). The accounting includes the
  original scan on a miss. It reserves the original replay even after retry exhaustion
  on a selected visit. It reserves both replays on a hit even if the first fails.
* `permutation_rows_delivered` links each report within L calls to the original
  accepted statement. `permutation_rows_success` deducts the joint miss bound
  and the expected cost bound divided by L + 1 from acceptance. Under the same
  hypotheses `permutation_rows_witnesses` also deducts the probabilities of a
  checked Module-SIS solution and a digest collision involving the original row.
  The remainder lower-bounds recovery of both predecessor openings.
* `permutation_rows_profile` checks N = 2²⁰, m = n = 2¹⁴² and slack 16. The
  expected bound is below 2⁴³ and improves the earlier full-pair bound by a factor
  above 2¹⁸. Before the two collision probabilities, the charge falls below
  2⁻¹⁰⁰ at L = 2¹⁴⁷. With N = 2²⁰, `permutation_rows_floor` proves that every
  L ≤ 2¹⁴⁶ exceeds the target for this bound, for all retry counts and slack.
  The allowance filters outcomes by reserved calls. It does not implement a deadline
  on a physical machine.

The [tests](../../tests/Meta/CacheNonVacuity.lean) instantiate the success bound at
this profile and check early stopping and skipped replays. The honest frozen row
has zero success for all allowances (`permutation_rows_fixed`, `rowsFrozen`).
The finite implementation preserves the row selection rule and changes the order
of the original replay.

### Finite packets and a shared query limit

[PermutationRowSampler](Security/Reductions/PermutationRowSampler.lean) gives L2
bounds with an independent uniform bit vector and the original uniform permutation.
The application, seed and producer stay fixed. The original scan and replay run
against the public permutation before private retries begin. Only the remaining
allowance is available for retries. Each private attempt starts with the original
pre-visit log. Only a matching clean accepted row triggers the private final replay.
That replay uses the same cache as the scan. Each fresh
input gets up to d independent 1,024-bit proposals. Used or out-of-range outputs
are rejected. A failed packet stops the entire search.

* `permutation_sampler_meter` equates the measured result and public trace with
  those of the finite program. `permutation_sampler_limit` bounds the public trace
  length plus the private query count by L, including cache hits, rejected scans and
  the query that exhausts a packet. The cutoff prevents the next request at zero.
* `permutation_sampler_completion` lifts a report to a valid ideal completion tape
  within the same allowance. `permutation_sampler_original` binds the evidence
  to the original accepted row. Both hold for every supplied permutation and tape.
* `permutation_sampler_word` preserves the joint law of the public permutation
  and report when the replay tapes and private packets are unpacked from one uniform
  word. The original permutation is still sampled separately.
* With a guarded mixed bound N < q⁵, set F = N + 3N + 1 + 2mN and
  g = 1 − max(q¹⁶ − N − F, 0)/2¹⁰²⁴. `permutation_sampler_success` adds at
  most gᵈ × `Rows.cost N slack` to the previous charge. It pays for reached
  private queries using the ideal reservation bound. `permutation_sampler_witnesses`
  subtracts the checked kernel and digest collision probabilities in that same
  finite experiment to lower-bound recovery of both predecessor openings.
* At N = 2²⁰, m = n = 2¹⁴², slack 16 and L = 2¹⁴⁷,
  `permutation_sampler_profile` puts the added fee below 2⁻¹²⁰ with d = 3 and
  below 2⁻¹⁷⁴ with d = 4. For d = 2 the fee exceeds 2⁻⁶⁶. For d = 3 the whole
  charge before collision terms is below 2⁻¹⁰⁰. `permutation_sampler_width` places
  the fixed word between 2³¹⁶ and 2³¹⁷ bits, including all unused suffixes.

The [tests](../../tests/Meta/CacheNonVacuity.lean) instantiate the success bound,
check the frozen producer (`permutation_sampler_frozen`) and exercise cache hits,
packet failure and exact exhaustion. The next experiment draws coins and
packets only when needed.

### Replay on one consecutive bit stream

[PermutationRowBits](Security/Reductions/PermutationRowBits.lean) gives L2 bounds.
Fix the application, seed and producer. The public scan and replay query the original
permutation first. Private attempts share the remaining query allowance L across
their separate caches. A cache hit costs one query and zero bits. A fresh private
input costs 1,024d bits when query and packet capacity remain, even if the first
proposal works.
A ring retry costs 320 + slack bits. No private ring retry starts before a match.
A failed packet ends the search.

* `permutation_bits_fit` and `permutation_bits_enough` give a sufficient word
  length of 2m × (320 + slack) + L × 1,024d, for every permutation and word.
  The public replay uses at most m ring coins. Every private miss preserves all m
  private coins (`miss_keeps_coins`). Only the first match can spend them.
* For a fixed permutation and an independent uniform word of B bits,
  `permutation_bits_cutoff` gives the exact report law with the bit limit.
  Outer `none` means a request would exceed B. The value `some none` means the
  computation completed without evidence, including query or packet exhaustion.
  `permutation_bits_original` binds any returned evidence to the original
  acceptance even for smaller B.
* At the sufficient length, `permutation_bits_law` preserves every report score
  for each fixed permutation. For a uniform permutation and a guarded mixed bound
  N < q⁵, `permutation_bits_success` and `permutation_bits_witnesses` retain the
  finite sampler's charge and separate collision probabilities.
* At slack 16, m = 2¹⁴², d = 3 and L = 2¹⁴⁷, `permutation_bits_width` puts the
  reserve between 2¹⁵⁸ and 2¹⁵⁹ bits. With n = 2¹⁴² and N = 2²⁰, the earlier
  encoding reserves over 2¹⁵⁷ times as many bits.

The [tests](../../tests/Meta/CacheNonVacuity.lean) instantiate the example bound
and show the frozen producer always completes without evidence at this reserve.
A small three-element example exercises a cache hit followed by a coin request,
a nonmatching scan, bit exhaustion, packet failure and the query cutoff. The following
control exercises an oracle-dependent producer. Execution time, adversarial
collision reductions and deployment transfer remain open.

### One honest fold with an oracle-dependent proof

[PermutationHonest](Security/Reductions/PermutationHonest.lean) reaches L3 for
a positive control. Fix any 32-byte salt and four field elements. The reference
application takes its first honest step before sampling a uniform permutation.
The producer holds this state fixed, queries for each new challenge and recomputes
the fold proof and folded witness on every replay. The initial running witness
is zero at fold index 0 (`LaneIVC.proveStep`, `laneInitState`). The step transcript
uses the sampled permutation. `LaneReplyFork.withOracle` retains the existing
accumulator digest. `checkedUnder` runs `laneFsVerify` on the encoded proof and
checks the running relation.

* `permutation_honest_calls` bounds a guarded verified run by 135,252 forward
  calls. `permutation_honest_accept` requires an honest lane state at index
  1 through 64. `permutation_honest_first` discharges acceptance for every
  permutation on the reference state.
* `permutation_honest_report` identifies any completed report for this producer
  as the original running and fresh witnesses. This holds for arbitrary bit
  limits. `permutation_bits_original` binds the report to original acceptance.
  Interpolation uses invertibility of the difference of distinct final ring
  challenges. Changing the earlier gamma is a separate experiment.
* Use an independent uniform word of the sufficient length, slack 16 and three
  proposals. `permutation_honest_exact` gives probability above 1 − 2⁻¹⁰⁰ at
  N = 2²⁰, m = n = 2¹⁴² and L = 2¹⁴⁷. `permutation_honest_smaller` gives
  probability above 90% at N = 135,252, m = n = 2²³ and L = 2⁴¹. Even the
  smaller word reserves more than 2⁵² bits.
* `permutation_honest_depth` gives the same large-profile exact recovery bound
  for any one index i < 64 fixed before sampling. `stateAfter` constructs i prior
  folds with the reference lane and its own hash. `after_honest` proves the
  needed invariant by induction. Prior folds do not use the new permutation.
* `permutation_honest_joint` also samples an independent gamma tape with 2¹⁴²
  trials. On the same original permutation, the large sampler returns the pair
  and the separate restoration program returns a value with joint probability
  above 1 − 2⁻¹⁰⁰. `permutation_honest_changed` gives two accepted runs with the
  same predecessor statement, alpha and low beta, and distinct gamma. The
  sampler may use a different private continuation. The restoration program
  has a separate allowance of N + 6 + nN calls (`Restoration.worst_queries`)
  beyond the sampler's L.

[CacheNonVacuity](../../tests/Meta/CacheNonVacuity.lean) exhibits simultaneous
success at index 0 and checks exact recovery at index 63. With zero private attempts the same producer accepts and the sampler
always returns no evidence. These results cover one fold with fixed input
witnesses. They leave adversarial extraction across a history open.

### How often a shorter replay tape runs out

[PermutationBitTail](Security/Reductions/PermutationBitTail.lean) gives L2
bounds for any fixed application, seed and producer with guarded query bound
N < q⁵. Choose the public permutation uniformly, then an independent uniform
B-bit word. The sampler still stops at the shared forward-query limit L.
Exhaustion means the next coin or packet does not fit. It produces outer
`none`. A packet with no usable image consumes its bits and ends the search
without evidence.

* `permutation_tail_mean` bounds the expected number of requested bits before
  imposing B. The bound `bitMean` charges both endpoints for ring draws,
  every reached private scan for packets and only the first matching private
  row for a final replay. Charging a packet even for a private cache hit gives
  an upper bound. Public forward calls consume no packets. The bound is uniform
  in n and L.
* `permutation_tail_exhaustion` divides that mean bound by B + 1. For each
  fixed permutation, `permutation_tail_change` bounds the loss of any event
  requiring a report by the exhaustion probability on that permutation.
  `permutation_tail_success` subtracts the mean-based charge and the previous
  sampler losses from original acceptance. `permutation_tail_witnesses` also
  subtracts two probabilities measured on the B-bit experiment. They cover
  a checked Module-SIS solution and a digest collision at the original
  running accumulator.
* At N = 2²⁰, m = n = 2¹⁴², slack 16, d = 3 and L = 2¹⁴⁷,
  `permutation_tail_profile` gives an expected length below 2⁵⁴ bits and
  exhaustion below 1% at B = 2⁶⁰. At B = 2¹⁵⁸ the report loss bound is below
  2⁻¹⁰⁰. Adding the separate gamma charge puts the sum above 2⁻¹⁰⁰.
  B = 2¹⁵⁸ + 2¹⁴⁵ puts that sum below the target
  (`permutation_tail_joint_threshold`). These comparisons concern upper bounds.

The L3 reference control fixes one index below 64 before sampling, as above.
It uses the proved N = 135,252, slack 16 and d = 3. The separate restoration
program uses an independent tape of n gamma draws and its own N + 6 + nN
query allowance. The following probabilities concern exact recovery and
successful restoration together on the same original permutation.

| Claim | m = n | L | Sampler bits B | Joint probability |
| --- | --- | --- | --- | --- |
| `permutation_tail_selected_short` | 2¹⁴² | 2¹⁴⁷ | 2¹⁴⁸ | > 1 − 2⁻¹⁰⁰ |
| `permutation_tail_selected_small` | 2²⁵ | 2⁴⁴ | 2⁵¹ | > 90% |

With N = 135,252, the estimate exceeds one for every B up to 2⁴⁵ bits
when d ≥ 1, regardless of m and slack (`permutation_tail_obstruction`).
The bound charges all private queries as fresh. This limitation of the
estimate leaves actual bit requirements and timed execution open.
[CacheNonVacuity](../../tests/Meta/CacheNonVacuity.lean) checks that limit,
the last fold and a two-bit example with unequal stopping times.

### Distinct private inputs

[PermutationFresh](Security/Reductions/PermutationFresh.lean) keeps the sampler
and changes how we count its bits. Fix the application, seed and producer
before sampling the uniform public permutation and independent sampler word.
A visit records the first query at an input and the replies before it.
A visit in a run counts toward J if some run can select that same input
and saved history. Several such visits can occur even when the current
run returns only one or none.

- `permutation_fresh_mean` bounds the expected bits requested under L.
  For each private trial `trialBits` charges a packet once per distinct
  input outside the saved history and charges each reached ring draw.
  The next attempt starts from the saved history again. Packet failure
  can stop a run early. The averaging bound `work_mean` prices the
  whole retry loop by averaging the sum of one trial cost per selectable
  visit over the original sample. A single run can make many attempts.
- `permutation_fresh_exhaustion` bounds the probability of outer `none`
  by this mean bound divided by B + 1. Neither result needs a query
  bound on the producer. Both concern the finite sampler with its own
  cutoffs. The query cutoff still counts cache hits.
- `permutation_fresh_cap` and `permutation_fresh_success` require the
  guarded query bound N < q⁵ and at most J selectable visits in every
  sample. The simpler bound `widthMean` charges up to JN scan packets
  and retains the previous replay allowance. Setting J = N recovers
  `bitMean`. The success event includes witnesses and collision reports.

For `HistoryHonest.producer` at a fixed state, the initial statement is
independent of the permutation. The saved replies determine its first
exposure even on a completion that fails verification. This gives J = 1
(`permutation_fresh_unique`). The following joint controls use the same
single chosen reference index, separate gamma experiment, slack, d and N as
above. They concern the pair at that index and a successful distinct gamma
return on the same original permutation. The two continuations can differ.

| Claim | m = n | L | Sampler bits B | Joint probability |
| --- | --- | --- | --- | --- |
| `permutation_fresh_selected_short` | 2¹⁴² | 2¹⁴⁷ | 2¹⁴⁷ | > 1 − 2⁻¹⁰⁰ |
| `permutation_fresh_selected_small` | 2³⁶ | 2⁵⁰ | 2⁵⁰ | > 90% |

The second row allows more retries and queries than the earlier 90%
control. The reduction in these numerical bounds comes from J = 1.
The estimate for replay still includes repeated inputs. The smaller tape
alone allows 128 TiB. Machine time and deployment security remain open.

### Expected final retries

[PermutationSites](Security/Reductions/PermutationSites.lean) also prices
the final replay. Fix the application, seed and producer before drawing
the uniform original permutation. Keep the same independent B-bit word,
query cutoff L and retry limits m and n as in the preceding experiment.

The general statements take two bounds. J limits the number of selectable
initial visits in each sample. R bounds the mean of the second component
of `CheckpointBlockChosen.selected` over original permutations. This
counts ideal final attempts on clean, accepted originals, with zero
charge on the others. The physical bit estimate also covers draws on
originals with a capacity escape.

- `permutation_sites_queries` requires the guarded query bound N and
  both J and R. It bounds the mean calls in the ideal stopped row search
  used to charge the cutoff and packet failures. Hits consume query budget.
- `permutation_sites_bits` also requires N < q⁵. It bounds `freshMean`,
  hence the expected bits requested with L enforced. The calculation
  allows up to one packet per query on the private replay.
- `permutation_sites_success` uses the same hypotheses. It subtracts
  the ideal search loss, the allowances for query timeout and packet
  rejection, and the bit exhaustion bound from original acceptance.
  Successful reports include collision evidence.

For a fixed state of `HistoryHonest.producer`, use J = 1 from
`permutation_fresh_unique`. Under the guarded bound N < q⁵,
`permutation_sites_final` proves R = 1 is an upper bound. The first 31
byte queries determine the proof. Both remaining replies may change
without changing the final input when the saved history is preserved.
The proof averages over all compatible completions, including rejected
ones. The bound need not hold conditional on acceptance or for a fixed
permutation.

For the same single reference index i < 64, N = 135,252 and slack 16,
the following controls recover the exact pair and obtain a separate
successful gamma restoration. The independent gamma tape and its
N + 6 + nN query allowance are additional. At i = 0 the running witness
is zero. The continuations need not coincide.

| Claim | m = n | d | L | Sampler bits B | Joint probability |
| --- | --- | --- | --- | --- | --- |
| `permutation_sites_short` | 2¹⁴² | 3 | 2¹²⁴ | 2¹³² | > 1 − 2⁻¹⁰⁰ |
| `permutation_sites_small` | 2²⁵ | 3 | 2²⁸ | 2³⁵ | > 90% |
| `permutation_sites_single` | 2²⁵ | 1 | 2²⁶ | 2³⁴ | > 90% |
| `permutation_sites_gib` | 2³⁰ | 1 | 2³⁰ | 2³³ | > 90% |

The last row allows 1 GiB for the sampler word. These L3 controls leave
runtime, memory needed to execute the sampler, and security of the
deployed hash open. No bound R = 1 is assumed for arbitrary producers.

### Sampler clock

[PermutationClock](Security/Reductions/PermutationClock.lean) gives a
cutoff for every original permutation and every B-bit sampler word.
Under the guarded mixed query bound N, `permutation_clock_cutoff`
proves that the run returns the exact finite-word result once it has
enough ticks. Below that threshold it returns a clock timeout. This
distinguishes a timeout from a short word and from a completed search
with no report. `permutation_clock_exact` gives a sufficient allowance

    4100 N + n + 1025 L + B + 5125 floor(B / 1024).

The clock charges one tick per original oracle query, private attempt
entered and bit consumed. It charges the tree operations in
`Cache.load`, `Cache.scan`, `Cache.save` and the forward lookup at
their returned costs. Each private attempt starts at the same saved
cache. One 1024-bit proposal can pay for a used-image lookup and
both writes. The sampler consumes the full packet even when
the first proposal succeeds.

At this allowance, `permutation_clock_success` retains the report
bound under the same N < q⁵, J and R hypotheses as
`permutation_sites_success`. Fix the reference salt, input and one
index i < 64 before sampling. `permutation_clock_single` retains joint
success above 90% at 172,537,774,416 ticks for the 2 GiB profile.
`permutation_clock_short` retains joint failure below 2⁻¹⁰⁰ at 2¹⁴³
ticks for the larger profile. Both L3 controls use independent gamma
randomness on the same original permutation. The gamma work, producer
computation, address encoding, log processing and report generation
remain outside the clock. Cache transactions are atomic. A machine
implementation must also bound the cost of determining their charges.

### Deterministic gamma replay

[PermutationShift](Security/Reductions/PermutationShift.lean) changes
the replay experiment. After selecting the original visit, the
extractor reads the six-block walk and adds one to the decoded gamma.
It tries that value once. This removes the extra gamma tape in this
experiment. The protocol and the randomized extractor are unchanged.

For any guarded producer with mixed query bound N,
`permutation_shift_queries` limits the replay to 2N + 6 forward calls.
`permutation_shift_cutoff` charges those calls first, one tick each,
and gives the remaining ticks to the finite sampler on the original
permutation. The sufficient clock increases by 2N + 6. Neither the
cutoff nor the query bound guarantees a successful replay.

For a fixed honest state accepted under every permutation with the
guarded bound N < q⁵, `permutation_shift_success` bounds the probability
of no gamma return by twice the capacity escape bound plus N times the
six-block profile failure bound. The edited world determines the
original even if the edit causes escape. At N = 135,252 this loss is
below 2⁻²¹⁸ by `permutation_shift_scale`. For this honest producer,
`permutation_shift_changed` gives two accepted submissions with equal
statements, the same alpha and beta-low, and distinct gammas on a
gamma return from the joint clock.

Fix the salt, input and one reference index i < 64 before drawing
the original permutation and sampler word independently.
`permutation_shift_single` gives joint success above 91.5% at
172,538,044,926 ticks with 2 GiB of sampler bits.
`permutation_shift_short` gives joint failure below 2⁻¹⁰⁰ at 2¹⁴³ ticks
with 2¹³² bits. Both L3 controls require the exact original pair and a
gamma return. The joint run can use different private continuations.
A selective producer can reject the shifted challenge. Neither control
covers adversarial extraction or the cost of implementing relabeling,
log processing, producer computation or report generation.

### Randomized gamma and the shared sampler clock

[PermutationRandom](Security/Reductions/PermutationRandom.lean)
allows a producer to reject particular gamma values. Fix the
application, seed, producer and limits before drawing the uniform
original permutation and an independent uniform word. Reserve the
first (128 + s)h bits for up to h gamma proposals. The search starts
only if the original execution selects a clean visit and its six-block
walk passes the freshness test. Each reached trial takes 128 + s bits,
reduces their integer value modulo q² and decodes the two field
coordinates. The first accepted replay with no escape and the same
visit key stops the search. A replay selecting a different key is
skipped. Repeating the original gamma on return counts as failure.
The remaining B bits start at the fixed partition even if the search stops early.
The sampler runs on the original permutation.

For a guarded mixed query bound N, `permutation_random_worst` gives
a gamma allowance of N + 6 + (N + 128 + s)h ticks.
`permutation_random_cutoff` proves an exact threshold per permutation
and word at most this allowance plus the sampler limit. Each reached
gamma bit and forward call costs one tick. With N < q⁵,
`permutation_random_mean` replaces h in the gamma estimate by
(1 + 2⁻ˢ)N in expectation over the entire experiment.
`permutation_random_failure` bounds the joint mass of original
acceptance and gamma failure, including decoding bias.

At sufficient clock, `permutation_random_success` lower-bounds the
probability of returning both gamma and a report by original
acceptance minus the sampler and gamma losses. With N = 2²⁰,
`permutation_random_guarded` obtains an additive loss at most 2⁻¹⁰⁰
with fewer than 2¹⁵⁹ bits and 2¹⁶¹ ticks. This L2 result permits
collision evidence. `permutation_random_return` ties the report and
the gamma replay to the same original submission. The edited run
agrees with the saved prefix and changes gamma while retaining alpha
and beta-low. Equal statements or a digest collision are possible.
`permutation_random_witnesses` deducts the lattice and digest report
probabilities on the same joint execution. Only reports paired with a
gamma return enter these probabilities. The remaining event gives a
valid pair for the original statement. This experiment allows the edited statement to differ even on a
witness return. The confirmation step below addresses that case.

For one fixed reference salt, input and index i < 64,
`permutation_random_small` gives probability above 91% of the exact
original pair and gamma at 944,203,010,474 ticks. The 2 GiB word
includes 72 MiB for gamma. `permutation_random_short` gives failure
below 2⁻¹⁰⁰ at 2¹³² bits and 2¹⁴³ ticks. Both are L3 controls under
the ideal permutation. Gamma and the sampler can use different
private continuations. The clock omits integer decoding, relabeling,
producer and verifier work, log processing and report construction.
The word length alone gives no machine memory bound.

### Confirming the original and edited statements

[PermutationConfirm](Security/Reductions/PermutationConfirm.lean)
adds a deterministic check to the randomized gamma experiment.
Fix the application, seed and producer before drawing the uniform
ideal permutation and independent uniform word. Assume a mixed
query bound N for the guarded verified producer. After gamma and a
sampler report return together, the checker rereads the original
submission and recovers its visit from the forward log. It reads the
six outputs there and repeats the verified producer with the returned
gamma under the same permutation edit. Neither step draws new coins.

The checker compares the canonical bytes of the running accumulators.
A difference replaces any sampler output with a digest report on
these two accumulators, original first. On agreement the checker
retains the sampler output, which may itself report a collision.
`permutation_confirm_return` proves that both runs accepted with the
same prefix, alpha and beta-low and distinct gammas. Any statement
difference gives a checked digest report and the accumulator break
in `DigestAt`. By `permutation_confirm_opening`, any returned witness
pair is valid for both submissions, which have equal statements.

The checker reserves 2N + 6 forward calls, 253,184 bits to compare,
128 bits for gamma and up to 4,294,967,305 evidence bits. The latter
allowance covers a branch bit and either the encoded witness pair
or a canonical collision report together with its kernel or digest
projection. These are bit and call counts. They omit the execution
cost of constructing and checking those strings, producer and verifier
work, decoding, log processing and permutation relabeling.
`permutation_confirm_iff` preserves joint success pointwise after
adding the reserve to the original clock. An outer none means a
timeout. A completed run without a paired result returns some none.

For N < q⁵ and sufficient ticks, `permutation_confirm_success`
preserves the original additive loss bound. The L2
`permutation_confirm_guarded` uses N = 2²⁰, 2¹⁶¹ ticks and fewer
than 2¹⁵⁹ random bits. Witness probability is at least original
acceptance minus 2⁻¹⁰⁰ and the two collision report probabilities
on this same confirmed run. These probabilities include the edited
disagreement branch exactly once. Both hardness bounds remain open.

The L3 controls fix one honest reference salt, input and index i < 64
with its prior state before sampling. `permutation_confirm_small`
returns gamma and the exact pair with probability above 91% using a
2 GiB word and 948,498,501,601 ticks. `permutation_confirm_short`
gives failure below 2⁻¹⁰⁰ with 2¹³² bits and 2¹⁴³ ticks. Neither
control establishes a 64-fold history guarantee.

### Confirmed recovery over setup and producer randomness

[PermutationConfirmSeed](Security/Reductions/PermutationConfirmSeed.lean)
uses one family F fixed before sampling. Draw a uniform 32-byte seed
and independent b-bit producer tape. F chooses the application and
producer from these inputs. Draw an independent uniform ideal
permutation and a separate uniform extractor word. Every rerun uses
the same family choice. Both report games use the same
trial. Only the digest game requires the original running accumulator.

The observer runs the forward gamma search, public sampler calls
and confirmation calls. It keeps the original submission from the
gamma pass. Its trace includes calls made before a word runs out.
Private sampler continuations use the remaining bits and their
saved prefixes. The observer cannot read the inverse permutation.
Under the guarded bound and sufficient ticks,
`permutation_seeded_confirm_recover` reconstructs the original row
and optional gamma and report from the seed, both full words and the
encoded query log. Completing this log to a permutation is a
mathematical reconstruction. No time bound for this computation
follows from the query limit.

`permutation_seeded_confirm_scores` identifies the two report
probabilities with the exact bit games. The kernel game checks only the
seeded key and the candidate chain Module-SIS vector. The digest game checks the accumulator
branch against the original running accumulator. On a joint hit,
disagreement with the edited statement takes priority. The L2
`permutation_seeded_confirm_bound` deducts the two probabilities and
the sampler and gamma losses from original acceptance, averaged over
all four draws. It requires the guarded mixed bound N for each family
choice, N < q⁵ and sufficient ticks.

For the following L2 profiles the producer has mixed budget 978,961
for every seed and producer tape. Verification and guarding add 69,615,
so N = 2²⁰. The observer bounds hold without hardness assumptions.

| Seeded profile | Extractor bits | Abstract ticks | Maximum forward queries | Total observed input bits |
| --- | ---: | ---: | ---: | ---: |
| Short | 2⁶⁴ | 2⁶⁸ | < 2⁵⁶ | < b + 2⁶⁷ |
| Long | < 2¹⁵⁹ | 2¹⁶¹ | < 2¹⁵⁷ | < b + 2¹⁶⁸ |

`permutation_seeded_confirm_short_observer` and
`permutation_seeded_confirm_long_observer` give fewer than 2⁴²
forward calls and 2⁵³ log bits in expectation. The full extractor
word precedes the log even when few bits are consumed. The short
profile uses two candidates per packet. At the same word length,
`permutation_seeded_confirm_packet_margin` puts the loss expression
above 3/2000 with one candidate and below it with two.

`permutation_seeded_confirm_short_reduction` and
`permutation_seeded_confirm_long_reduction` assume one machine
producing the packed report from the specified observation within
its control and mean-step budgets. Each applies two reporter bounds
at the derived reader budgets. The resulting witness lower bound
is original acceptance minus the two reporter bounds and respectively
3/2000 or 2⁻¹⁰⁰. The observer's own computation, preparation of the
input, retained advice and preprocessing need separate cost bounds.
Neither the packed machine nor the hardness bounds are supplied here.

The L3 control `permutation_seeded_confirm_reference` fixes one
index i < 64 and lets the four honest inputs depend on the seed and
producer tape. Acceptance has probability one. At the same budgets
the witness probability exceeds 1 − 3/2000 or 1 − 2⁻¹⁰⁰ respectively.
This direct proof uses the honest state and its fixed prior hash.
It does not instantiate the two general hardness assumptions.

### Replay from consumed bits

[PermutationPrefix](Security/Reductions/PermutationPrefix.lean) keeps
the seeded experiment above. The input frames the raw gamma proposals
tested up to stopping, then the complete sampler requests served
before exhaustion. The rest contains the seed, the full producer tape
and the ordered forward log. The lengths reveal both stopping points.
A partial final request contributes no bits. Unread suffixes still
count in the probability of every trial.

At L2, `permutation_prefix_recover` preserves the original submission
and optional gamma and report under the guarded bound and sufficient
ticks. Replay pads both prefixes with zeros at the original limits.
`permutation_prefix_report` gives the resulting packed bit string.
Completing a log and padding a word are mathematical operations here.

`permutation_prefix_limit` charges two bits per retained bit, two
frame terminators, 256 seed bits, b producer bits and up to 2,048 bits
per allowed forward query. For producer budget 978,961,
`permutation_prefix_short_mean` and `permutation_prefix_long_mean`
bound the mean input length by b + 2⁵⁵ bits at the profiles above.
The worst case can be larger than sending the full word.
`permutation_prefix_readers` compiles three separate machines for the
two prefixes and the remaining fields. Each takes the entire observation
as input. Its mean step allowance is its compiler slope times a supplied
mean length bound plus its fixed cost.

The L2 claims `permutation_prefix_short_reduction` and
`permutation_prefix_long_reduction` deduct the same sampler and gamma
allowances as above and two reporter losses. Each assumes a machine
for the packed report and two output bounds for machines on these
exact observations at the composed reader budgets. Generating the
observation and implementing the full report remain open. The L3
`prefixLast` control combines the honest index 63 opening probability
with both mean bounds. It covers a single fold under the ideal permutation.

### Ordered replay from generated answers

[PermutationAnswers](Security/Reductions/PermutationAnswers.lean)
keeps the full seeded trial distribution above. The machine copies
both frames, the seed and the producer tape, skips every query rank
and keeps every answer rank. For a repeated call the same answer
appears again. The replay plan chooses the next query from earlier
answers. It consumes the next 1,024 bits in order. The cursor uses no
inverse oracle and never completes the supplied global log to a
permutation. Local selection uses the index described below.

Under the guarded bound and sufficient confirmation ticks, the L2
`permutation_answers_exact` gives the original outcome precisely
when the call allowance covers the generated trace. The outer
option records replay success even when the original run returned
no evidence. `permutation_answers_complete` uses the forward limit.
`permutation_answers_truncated` rejects any strict prefix of the
answer payload with the other fields unchanged. This last claim
only needs the guard. Invalid ranks and trailing data also stop
the cursor. The `answersUntrusted` test shows why callers must
authenticate the source. Different answers to the same query can
pass the cursor's format checks.

`permutation_answers_saved` saves exactly 1,024 bits per call.
At producer budget 978,961, `permutation_answers_short_mean` and
`permutation_answers_long_mean` give mean lengths below b + 2⁵⁴
and b + 2⁵⁵ bits respectively. Given mean length bounds U for the
original observation and V for the projected one, the L2
`permutation_answers_machine` constructs a machine with control
3b + 6,950 and mean step allowance U + V + 2. Each trial is charged
for scanning its input and writing its output.

`permutation_answers_rate` equates the probability of replay returning
a valid witness pair to the original confirmed opening probability.
The L2 claims `permutation_answers_short_reduction` and
`permutation_answers_long_reduction` assume a packed reporter on
the generated answer input. They charge the projection and another
43 control units and 2V + 4 mean steps for handoff before the two
evidence readers. Both reporter bounds still concern the original
prefix input at these larger budgets. The sampling allowances stay
3/2000 and 2⁻¹⁰⁰. Observation generation, timed execution of the
plan, efficient packing and both hardness bounds remain open.

The L3 `permutation_answers_reference` applies to the honest family
at any fixed index below 64. Acceptance is one and replay returns
a valid witness pair with probability above 1 − 3/2000 and
1 − 2⁻¹⁰⁰ respectively for one ideal-permutation fold.

### Indexed local selection

[PermutationIndex](Security/Reductions/PermutationIndex.lean) is L2.
For each checked run under a permutation, `permutation_index_observation`
recovers the selected visit from the returned row and its forward trace.
Selection and confirmation's initial observation have exactly that trace.
The index maps each full query to its answer and records both capacities.
Only a fresh reply can trigger escape. The address program has at most
one lookup per log entry in total, counting repeated calls. A scan stops
at the first visit and returns the earlier calls in reverse order.

`permutation_index_cost` allows 5,388 units per entry on any input.
The scan of capacities and replies costs at most 4,362 tree node reads,
allocations and comparisons per entry. Address replay adds up to 1,025
node reads per entry and the first-visit scan adds one address comparison.
Correctness requires generated data. A caller can supply inconsistent
pairs. The index does not authenticate a log.

`permutation_index_clock` accounts for a completed run. Its charge
depends on the original selection and the probes reached before stopping.
It cannot determine a timeout in advance.

`permutation_index_reserved` instead gives the existing gamma clock
one tick per 5,389 supplied units. It returns unused ticks and the
division remainder to the continuation. This reserves indexing work
as each query is made, including queries inside probes. It also charges
the same rate for setup and word bits. `permutation_index_covers` proves
that a successful return fits the supplied units. The `indexCut` control
checks one unit short, the exact price and a remainder of 5,388.

For a guarded budget N,
`permutation_index_worst` bounds this augmented clock by 5,389 times
`gammaLimit`. For N < q⁵, `permutation_index_mean` gives the corresponding
bound with `gammaMean` over uniform permutations and words.
`permutation_index_reserve_mean` bounds the conservative charge by
the same expression under the same hypotheses. At N = 2²⁰
and slack 16, `permutation_index_profile` gives a mean below 2⁵³ units
and hard bounds below 2⁶⁵ and 2¹⁶⁹ for caps 2³² and 2¹³⁶.
The L3 control `indexLast` applies the mean bound at honest index 63.
These units exclude key encoding, list construction, producer execution
and machine instruction costs. The combined clock below accounts for these index operations.

### Shared sampling and confirmation clock

[PermutationSamplerClock](Security/Reductions/PermutationSamplerClock.lean)
is L2 for the ideal permutation. The seed and producer tape determine
the application and producer before drawing the permutation and the
single word. The clock preserves the original order of bit draws.
`permutation_indexed_sampler` gives a cutoff for each word and
permutation under the guarded bound N. The sampler reserves
4,100 N + n + 6,413 L + bitReserve(B) units. A public request or a
private cache lookup consumes one of the same L slots. The reader computes the index fee from the completed selection
and debits it before reading the rest of that row. The private loop restarts from the selected cache on a mismatch
with only the remaining slots. The fee proof covers every possible
answer path. Packet, random bit and cache update charges remain separate.

`permutation_indexed_confirmation` reserves 5,388 N units on top of
the confirmation allowance. `permutation_indexed_cutoff` includes
the reserved gamma clock. It compares the full nested result with
the previous clock at its sufficient budget. This includes timeouts,
empty returns, openings and both collision alternatives. Under the
guarded family bound and enough ticks for every run,
`permutation_indexed_report` and `permutation_indexed_rate` recover
the same packed output and opening probability as ordered answer replay.

`permutation_indexed_worst` and `permutation_indexed_mean` bound the
per-trial allowance. The mean and timeout bounds require N < q⁵ and
uniform permutations and words. During execution the clock reserves confirmation,
runs gamma and passes the balance to the sampler. The proof of
`permutation_indexed_timeout` subtracts both the sampler and confirmation
allowances to bound the gamma tail. With U positive units left in that
calculation, the chance that the nested result changes is
at most 5,389 gammaMean(N,s) / U. The bound holds before conditioning
on acceptance.

| Profile at N = 2²⁰ | Sufficient hard limit | Mean allowance below | Deadline used for openings |
| --- | ---: | ---: | ---: |
| Short | 2⁶⁹ | 2⁶⁹ | 2⁶⁹ |
| Long | 2¹⁶⁹ | 2¹⁶² | 2¹⁶⁵ |

The long deadline can truncate the computation.
`permutation_indexed_tail` bounds the resulting change probability by
less than 2⁻¹¹². `permutation_indexed_margin` checks that adding the
timeout charge to the existing sampling and gamma losses fits below
2⁻¹⁰⁰ at 2¹⁶⁵ units. The same calculation exceeds 2⁻¹⁰⁰ at 2¹⁶⁴.
This comparison concerns the upper bound alone.

`permutation_indexed_short_reduction` and
`permutation_indexed_long_reduction` assume a producer budget of
978,961, a machine for the full answer report and the two corresponding
`PrefixBound` hypotheses. The one-fold opening bounds subtract the
two game advantages in addition to 3/2000 and 2⁻¹⁰⁰ respectively.
The long proof uses the full reporter to bound the original games
and charges changed results separately. At the reduced deadline it
does not assert equality of the two reports. The L3
`permutation_indexed_reference` covers the honest family at any fixed
index below 64. `selectionLast` instantiates index 63.

### Physical report production on generated inputs

[PermutationReporter](Security/Reductions/PermutationReporter.lean) gives
an L2 construction for each fixed family. Given mean answer length at
most V, `permutation_reporter_packed` computes the packed answer report
in at most V + 1 mean TM2 transitions. A label reads one bit or reaches
the end and writes its stored output. The control charge includes every
terminal push. The machine only has to agree on generated inputs.

For a guarded family, `permutation_reporter_machine` first projects the
stopped prefix to ordered answers. It outputs the vector on a kernel
report, the digest evidence on a collision report and nothing otherwise.
Each game retains all its original wins. The proof allows extra wins if
one game accepts bytes intended for the other. With mean prefix and
answer lengths bounded by U and V, `permutation_reporter_price` charges
U + 4V + 7 mean transitions and 3b + 6993 + C control units for tape
width b. C counts the scanner for the shared output.

`permutation_reporter_control` bounds C by
`15 + 5 Σ(|input| + 1) + Σ|output|`.
The sums count each distinct input with nonempty output once. Equal
future responses share a label. `permutation_reporter_payload` bounds
C below by the total length of distinct outputs. The toy control
`reporterCopy` exceeds 2¹⁰⁰ for the identity on 100 bits under this
construction. Other machines can copy with far less storage.

`permutation_reporter_short` and `permutation_reporter_long` replace the
external reporter premise at the same deadlines and losses. Each needs
the 978,961 producer bound and both `PrefixBound` hypotheses at the
derived charge. The long result keeps the original timeout loss.
For the L3 reference family, `permutation_reporter_reference` gives
C = 15 because it emits no game evidence. `reporterLast` checks both
charges and acceptance at index 63 with one tape bit. An efficient
general machine, generation of its input, preprocessing costs, game
bounds, recursive composition and deployment remain open.

### What the producer query budget leaves free

[PermutationAdvice](Security/Reductions/PermutationAdvice.lean) gives an
L3 limitation of the seeded ideal experiment. The oracle program can
store a different continuation for each of the q¹⁶ possible responses
to a single public block query. Fix one address. The four reference
inputs may depend on setup and tape. The
table maps responses to the number of prior folds, from 0 through 63.
`permutation_advice_depth` reads that number from the original verified
submission for every permutation. `permutation_advice_budget` charges
one raw call and at most 33 × 1,989 weighted calls for the selected
honest fold. `permutation_advice_guard` verifies the 2²⁰ guard.
`permutation_advice_accept` gives acceptance one.

The quantifiers matter in `permutation_advice_limit`. Fix the decoder
and a set of at most 2ᵏ descriptions. When 440(k + 2) < q¹⁶, there is a
table for which every description predicts the verified depth on fewer
than 1/40 of trials. The description may depend on the table and must
be fixed before sampling. The decoder sees the setup, producer bits,
independent finite uniform coins and the entire uniform permutation.
The bound averages over all four. A table-specific decoder or advice
selected after the permutation can reveal the depth directly.

`permutation_advice_control` applies the finite TM2 program count to
every observed machine with control below 2²⁵⁰. The input encoding and
reader are fixed first. They can inspect the full trial. The machine
may then depend on the table. Its transition budget is unrestricted.
`permutation_advice_replay` applies the same obstruction to reproducing
the complete result of ordered answer replay. That result includes
the original accepted row, even if no extraction evidence returns.

The controls `depthChanges`, `depthAdviceOrder`, `depthDescription` and
`depthReplayLong` exercise the two endpoint depths, informed prediction,
2¹⁰⁰ bits of advice and the long v1 selection parameters. The number
2²⁵⁰ is a lower bound on control for a worst-case member of the class.
It gives no lower bound for an individual deployed producer, a machine
given its producer-dependent observations or a machine which only
emits kernel or digest evidence. A reduction for efficiently described
producers must also charge any input generation, preparation and advice.

### Machine controls with application choice after setup

The [controls](../../tests/Meta/CacheNonVacuity.lean) exercise the decoder, verifier
and missed evidence on a one-step empty constraint block with zero endpoints. This is L3
for these examples. The valid file attains the minimum framed width for a present file.
No false file is exhibited.

* A machine can store the file for one chosen seed for 24,617,981,354 units. It passes
  at that seed and never wins the false-file game. Matching the chosen seed has probability
  2⁻²⁵⁶. More generally, **if** any n-bit false file exists at one seed, storing it
  gives success at least 2⁻²⁵⁶ at price 3n + 290 (`permutation_price_preset_target`).
* A full lookup table passes for every seed. Its pinned replay misses evidence with
  probability one for every profile, yet its false-file loss is zero. The certified
  lookup budget exceeds 2¹⁰⁰. That budget is an upper bound for this construction.
  It gives no lower bound on the cost of alternative generators.

The experiment permits the machine to choose a checked application after setup.
The Rust verifier uses a caller-built key. Linking those interfaces, charging actual
oracle access before submission and deriving a small loss for adaptive replay remain open.

## Extraction cost

`HistoryExtraction.fixed_root_mean` exposes the cost of passing from mean transitions on
all tapes to mean transitions for one input. For a positive cutoff T,
`HistoryExtraction.fixed_root_mean_tail` bounds the fraction of inputs with conditional mean
above T by the joint time budget divided by T. The concrete 100-bit target remains open.

`HistoryExtraction.terminal_report_loss` bounds failure to reach a valid terminal report for the
original accepted claim by the sum of the chain’s first-opening failure probabilities.
`RecursiveUpdate.from_clear_claim` charges the initial check and the subsequent updates
given a canonical input producer and admitted opening machines. The initial check uses a
finite lookup on up to 244888 bits. Its control cost matters for any concrete estimate.
`RecursiveUpdate.pending_fold` physically projects the selected setup and next fold on the original tape.

## Computational claims for v1

For the v1 computational claims, start with the table-free `RecursiveUpdate` theorems
(`RecursiveUpdate.adaptive_runtime`, `RecursiveUpdate.adaptive_expected_bounded`,
`RecursiveUpdate.adaptive_child_bounded`, `RecursiveUpdate.compact_adaptive_chain`,
`RecursiveUpdate.closure`), `Retry.interactive_fold_compact` for table-free public-coin
fold extraction drivers, `PrimitiveSecurity.compact_split_keyed_history` for split compact
extractor profiles, and `TerminalCubic.kind15_registered_fixed_transfer` for the registered
six-row verifier at the pinned v1 seed (`OpenSecurity.compressed_opening_transfer`).
The older table-based wrappers remain for reference with explicit limits.
`Security.canonical_forwarded_closure` charges at least 2^2,147,738,885 finite control.
`Security.adaptive_history_from_keyed_primitives` uses a 3^256 reporter table whose primitive
advantage floors are at least one (`PrimitiveSecurity.framed_history_budget_limit`).
`Security.kind15_history_transfer` takes an existential `PathEvidence` predicate and constructs a
fixed-seed strategy that ignores the ideal game and query budget. The one-step, Akita, query,
sponge, output-cutoff and deterministic transfer bounds likewise do not establish stage
admission. `CompressedHistory.compressed_history_of_admitted_transfer` requires the stage of the same
selected strategy to satisfy the fold-extraction hypothesis and the model to cover the
reference verifier’s accepted statements. The corresponding open targets are
`OpenSecurity.admitted_compressed_opening_transfer` and
`OpenSecurity.seeded_admitted_compressed_opening_transfer`.
`Security.interactive_fold` charges an exponential input-tape table to control.
`Security.recursive_span_update` restricts the fresh-witness lookup to the ring elements
occupied by the application’s DR-033 spans. The reference block’s key has 256,840,965 bits
(`Security.recursive_reference_key`). Finite control is still exponential.
`Security.recursive_coefficient_time` bounds a direct read of one fresh coefficient.
`Security.recursive_column_time` collects up to 41 digits of one column in one scan.
`Security.recursive_column_relation` proves that the decoded columns give the same relation inputs.
`Security.recursive_decoded_column_time` bounds the byte machine that reads the opening
and computes the selected column value modulo the v1 field.
`Security.recursive_decoded_column_bits` charges conversion from the successful opening’s bit tape and returns 64 field bits.
`Security.recursive_assignment_bits` reads all columns and identifies the emitted assignment with the one used by the v1 relation.
`Security.recursive_history_fields` computes the current state and application witness in their canonical stage encodings.
`Security.recursive_prior_fields` computes the bits of the encoded predecessor proof from 3,818 field words and the inherited decider witness.
`Security.recursive_counters` computes the three iteration encodings and the base-case bit from the same opening.
`Security.recursive_next_hash_input` computes the canonical input to the successor hash, including the new running accumulator.
`RecursiveUpdate.runtime` computes the complete next record on every canonical stage and opening.
`RecursiveUpdate.cost_by_width` identifies its common profile across setups of equal witness width.
`RecursiveUpdate.shared_machine` fixes the application before setup and takes its derived key as input.
`RecursiveUpdate.seeded_machine` derives that key from the setup seed within the machine budget.
`RecursiveUpdate.adaptive_key` reads the setup request for any fitting application.
`RecursiveUpdate.adaptive_hash_input` and `RecursiveUpdate.adaptive_predecessor` use the same readers across applications and seeds.
`RecursiveUpdate.adaptive_witness` and `RecursiveUpdate.adaptive_witness_fits` identify the witness bytes and bound their read extent.
`RecursiveUpdate.adaptive_span` bounds the machine time to decode one tagged slice.
`RecursiveUpdate.adaptive_runtime` computes the whole update from the setup request, stage and opening with one polynomial time bound.
`RecursiveUpdate.adaptive_expected` and `RecursiveUpdate.adaptive_child` charge that update using a
finite tape-count factor (`Fintype.card`). `RecursiveUpdate.adaptive_expected_bounded` and
`RecursiveUpdate.adaptive_child_bounded` replace that factor with a deterministic polynomial input-length bound.
`RecursiveUpdate.compact_adaptive_chain` iterates `RecursiveUpdate.adaptive_child_bounded` across `n`
recursive extraction stages without `Fintype.card` or `2^k` multipliers while preserving a deterministic
polynomial output-width bound. `RecursiveUpdate.compact_adaptive_chain_control` and
`RecursiveUpdate.compact_split_chain_reporter_control` give the exact finite control of that `n`-step
chain and of its primitive reporter inside `PrimitiveSecurity.compact_split_keyed_history`.
`Retry.interactive_fold_compact` eliminates the exponential lookup-table finite control from
`OpenSecurity.interactive_fold` for any compact TM2 driver family executing the sequential fold scan over
an admitted prover's replay machine, and achieves the proved 29,772-call experiment-averaged expected
runtime over public paths and extractor coins with extraction loss below `2^-119`.
`RecursiveUpdate.adaptive_record` assembles the successor given those bytes and the derived key.
`RecursiveUpdate.closure` uses that update in fixed-setup recursive extraction.
`PrimitiveSecurity.framed_history_recovery` charges the two reporter machines separately. Its
Poseidon2 assumption lets the primitive checker derive the tagged messages from two canonical
field records. On the existing finite-table reporter profile, the unkeyed assumption can only
give δ ≥ 1 (`PrimitiveSecurity.framed_hash_joint_floor`). `PrimitiveSecurity.framed_keyed_hash`
states the reduction when the first record must carry a key derived under the sampled seed.
`PrimitiveSecurity.keyed_hash_constant_reports` characterizes fixed-report success by the
fraction of seeds at which some fitting application derives the selected key.
`KeyOracle.deployed` interprets adaptive VCVio entry queries on the seed-derived DR-011 key.
`KeyOracle.msis_oracle_bits` counts the random bits in one oracle response for any fixed matrix.
`KeyOracle.msis_paper2` bounds the success of the oracle used by Paper 2, Theorem 10.2.
`KeyOracle.ideal` bounds the change in success probability between two lazy ideal oracles.
`PrimitiveSecurity.msis_coefficient_report` converts a winning seeded rank-17 report into a
nonzero integer coefficient vector with squared Euclidean norm at most 2⁷³.
`PrimitiveSecurity.msis_reduction_modulus` checks the modulus condition for C = 256. The uniform-matrix
oracle of Paper 2, Theorem 10.2, has a different input distribution.
`PrimitiveSecurity.keyed_framed_history_recovery` bounds missing clear histories by the sum
of the keyed Poseidon2 and seeded rank-17 Module-SIS advantages at the stated reporter budget.
`PrimitiveSecurity.framed_history_budget_limit` proves that each advantage bound at this budget
is at least one because all 256-bit seeds fit in the reporter’s finite table.
`PrimitiveSecurity.compact_keyed_history` instead charges a supplied extractor its actual control,
tape and transition bounds and adds its probability of missing a valid terminal report.
Because `laneAccDigest` is unkeyed across seeds, `PrimitiveSecurity.keyed_structured_polytime_limit`
and `PrimitiveSecurity.keyed_hash_polytime_limit` exhibit an affine-time non-uniform TM2 that wins
even the keyed structured state-hash game with probability one across all 256-bit seeds without a
per-seed table; `PrimitiveSecurity.keyed_structured_branch_split` separates the keyed state branch
from the unkeyed accumulator branch, `PrimitiveSecurity.keyed_break_zero_on_state_branch` proves
that the polytime accumulator bypass has probability zero on the keyed state branch, and
`PrimitiveSecurity.compact_split_keyed_history` recovers clear histories using a non-uniform TM2
bound on the keyed state branch. For each attacker the same admitted extractor must bound both
missing reports and valid accumulator collisions it reports from the accepted claim.
`PrimitiveSecurity.tagged_hash_time` gives byte-machine costs for both fixed DR-008 tags.

## Affine batch experiment

**L4, quantified for DR-036.** [affine_file](Compression/History/Affine.lean)
bounds the probability of accepting even one false history in a batch.
The same bound covers failure to recover the original openings and
application witnesses. Under the [matrix assumption](../../../TRUST.md#affine-batch-assumption),
both probabilities fall below **0.000628** at a mean of at most 2⁶³
local gate units and 1,024 oracle calls. The target is 2⁻¹⁰, about
0.000977. The result uses an ideal public oracle and a fresh uniform
matrix. The model has no calibration to hardware.

[DR-036](../../../paper/decisions/DR-036-affine-batch.md) retains the v1
fold, pinned inner key, augmented circuit and terminal relations. Its
outer proof covers every step and loses succinctness. The full 32-lane
file would occupy about 75 TB. The executable kind-15 result below
remains L2.

### Which producer and which file

1. Fix a [profile](../Proofs/Compression/Batch/Profile.lean) before
   setup. It has 1–32 lanes, a block and spans per lane, proofs of
   v1 layout fit and 8 < 2ᵉ. Choose the producer and any nonuniform
   advice before seeing the fresh draws.
2. Draw a uniform private tape from a finite nonempty set, a uniform
   matrix M and a uniform random function O, all independently. The
   tape chooses a circuit and two upper bounds that must hold for
   every M and O. The circuit sees M. It may query O adaptively,
   including at repeated or malformed addresses.
3. Submit any byte string. [Packet.body](../Proofs/Compression/Batch/File.lean)
   projects the body after 72 bytes per lane. The circuit must produce
   those bits, including all setup-dependent preprocessing. For this
   cost test [Packet.byteRead](../Proofs/Compression/Batch/Packet.lean)
   fills missing bits with zero and ignores excess bits. An unpriced
   caller may choose the header and length from the tape, M and all
   of O, subject to that projection. It cannot feed advice to the circuit.
4. [verifyFile](../Proofs/Compression/Batch/File.lean) checks the entire
   file. The header uses the registered count and two four-word endpoints
   per lane. The body must match its exact encoding. Truncation,
   trailing bytes, noncanonical words and mismatched endpoints fail.
   [file_exact and file_iff](../Proofs/Compression/Batch/File.lean)
   connect the single string to the checked bit arrays and original request.

A lane is false when **no** valid list of application witnesses of the
submitted length takes its initial state to its final state. Each length
can range from 1 to 64. One bad lane suffices. Rejections contribute
zero to false acceptance. [fileLoss](../Proofs/Compression/Batch/WholeFile.lean)
counts an extraction budget overrun in full, even on rejection. Otherwise
it counts an accepted file without [Recovered](../Proofs/Compression/Batch/Result.lean).
Neither probability conditions on acceptance.

### How the four reductions change

| Obligation in kind 15 | Result for DR-036 |
| --- | --- |
| Recover the original tables | [The reader](../Proofs/Compression/Batch/Protocol.lean) reruns the same producer on the same tape and matrix. [The charged extractor](../Proofs/Compression/Batch/Delivery.lean) returns the original proof bits, raw rows, a kernel candidate, application coordinates and mask openings. Inactive rows must be zero. |
| Bind the terminal opening | [Eight distinct accepted evaluations](../Proofs/Compression/Batch/Check.lean) force the equations at zero or yield a short kernel. [Secant comparisons](../Proofs/Compression/Batch/Secant.lean) bind the same witness across masks. [The terminal proof](../Proofs/Compression/Batch/Terminal.lean) establishes the v1 precondition, running decision and fresh check. |
| Account for adaptive replay | [Replay](../Proofs/Compression/Batch/Replay.lean) changes only the original payload and tag address. It includes the verifier query. [Retries](../Proofs/Compression/Batch/Retry.lean) bound failure to see eight distinct replies in one common coordinate. The deterministic inner transcript is checked directly. |
| Recover predecessor histories | [The lane proof](../Proofs/Compression/Batch/Lane.lean) recovers every active opening in one batch. [Shared boundaries](../Proofs/Compression/Batch/Trace.lean) give consecutive v1 transitions. [The profile proof](../Proofs/Compression/Batch/Profile.lean) recovers valid histories for the original endpoints. |

[RegisteredTables](../Proofs/Compression/Batch/LinkedTables.lean) places
the recovered final witnesses in one registered witness table W with
honest lookup counts, common to all fresh challenge points. For each
safe lookup challenge τ there is a corresponding inverse table V(τ).
[IdealOpenings](../Proofs/Compression/Batch/IdealOpenings.lean) proves
the key, witness and inverse evaluations and terminal equations for
regular key challenges. Both challenge conditions are inhabited. These
tables are mathematical consequences of the recovered rows. The circuit
has no claimed cost for constructing them or for proving an Akita file.

### Accounting

[Meter](../Proofs/Compression/Batch/Meter.lean) counts local gates g
and oracle calls q separately. A query adds one call and zero extra
local units. [The reduction](../Proofs/Compression/Batch/Reduction.lean)
uses n = g + 2⁵³q to cover the simulation, with a 2¹¹⁶ solver cap on
each replay tape. The only hardness premise is
[MatrixMSIS](../Proofs/Compression/Batch/MatrixGame.lean) at this cap
and advantage at most 2⁻¹². [Build.local_law](../Proofs/Compression/Batch/Compile.lean)
eliminates the oracle from the solver experiment.

| n on the private tape | Maximum producer queries in the reduction | Private replay vectors | Replay term |
| --- | ---: | ---: | ---: |
| n ≤ 2⁷² | 2¹⁹ | 2⁴² | 0.000139624 or less |
| 2⁷² < n ≤ 2⁷⁶ | 2²³ | 2³⁸ | 0.035193 or less |
| n > 2⁷⁶ | No extraction | 0 | Charge one |

For each schedule with cap Q and m replays,
[original_replay](../Proofs/Compression/Batch/Probability.lean) gives
(Q + 1) × ((7/128)⁹ + 9 × 128 / (m + 1)). The second schedule alone
exceeds the target. It is used only when n/2⁷⁶ exceeds 1/16, enough
to cover its full replay term. [plan_rate](../Proofs/Compression/Batch/Allowance.lean)
and [separate_numerical](../Proofs/Compression/Batch/Separate.lean) give

    p(false acceptance) ≤ loss
        ≤ first replay term + 2⁻¹² + (mean g + 2⁵³ × mean q) / 2⁷⁶.

At half success, mean g + mean q must be at least 1,024 counting each
call as one. All means are over private tapes. The other
[public theorems](Compression/History/Affine.lean) expose the intermediate
experiments. The query theorem uses separate header and body inputs.
The byte-header and mean-size theorems charge 2⁵³ per call and allow
mean size 2⁶¹. The fixed-cap soundness and recovery theorems allow
size 2⁷² on each tape and any payload encoding with a proved left inverse.

### Instantiation and review

[Profile.acceptance_one](../Proofs/Compression/Batch/Realization.lean)
covers valid programs, matching spans and bounded masks.
[The tests](../../tests/Meta/AffineBatch.lean) instantiate e = 17 with
Poseidon chain blocks and arbitrary starts fixed before setup. They
prove acceptance on every matrix and oracle and exact recovery on an
explicit sequence cycling through 128 challenges. Each reference
producer uses at most 2⁵⁵ local units and one call.

- The 32 lanes of 64 steps exercise the maximum affine profile.
  [affine_reference](Compression/History/Affine.lean) also bounds
  failure on random replays by the first replay term. No kind-15 row
  fits. The ideal tables use [fallback dimensions](../Proofs/Compression/Akita/Setup/Placement.lean).
- The mixed 1-, 2- and 64-step batch selects registered row (28, 29)
  and checks the single-step case with no running slice. It verifies
  under the affine protocol. Selection alone says nothing about the
  validity of a kind-15 file.

Controls reject an altered endpoint with the original body and after
rebuilding the tags and responses with centered polynomials
P(H,W + tR) − P(H,W). Other controls check truncation, extra bytes,
noncanonical field words, repeated oracle reads, insufficient challenge
diversity, the two transition points between budgets and an overrun.
A deliberately degenerate matrix exercises the kernel report.

Independent reviews covered the game, equation-to-history proof,
simulation of the oracle, byte encoding, budget arithmetic, table
placement and both instances. They led to checks for mask openings,
padding, projection cost and the caller's role. The reviewers supported
conditional L4. The [premise inventory](../../artifacts/claims-premises.tsv)
adds seven public theorems and 47 rows. The [target inventory](../../STATUS.md)
adds eight targets, six with the new hardness premise. The 21 open
propositions are unchanged.

L5 still needs an implementation tied to these codecs and verifier, a
setup and hash model for that implementation, and evidence that the
application blocks express the intended external semantics. All four
original kind-15 obligations remain open.

## Conditional security of the registered compressed batch

### Ten-bit conditional bound on the executable verifier

[The direct theorem](Compression/History/Direct.lean) is **L2**.
`kind15_direct_ten` bounds the probability that the producer's original
output passes `RegisteredReplay.verify` and at least one lane has no valid
witness sequence of the claimed length between its two endpoints.
Rejections count as zero. The probability is over the producer's tapes.
It is a joint probability, with no division by the acceptance rate.

Fix the lane count k, fitting circuits, spans, verifier key and page
budget, public input and program control limits before the experiment.
The seed is pinned. The [two-stage producer](../Proofs/Compression/Transfer/ReportMachine.lean)
prepares advice on that seed, then runs on the public bits followed by
the advice. Mean work u includes both finite control tables, the lengths
of both random tapes, the public bits and the certified transition counts.
The theorem applies for u ≤ 2²². Control limits are separate parameters.
It does not account for how the programs or public bits were obtained.

[ClaimSource](../Proofs/Compression/Transfer/Direct/ClaimSource.lean)
offers two experiments. With fixed statements the producer returns the
proof. With supplied statements it returns the step count and both
four-word states for each lane, then the proof. Each of the nine words
is a canonical eight-byte field element. These 72 bytes per lane are
part of the producer's output. The verifier receives the original proof
and separate public statements. `kind15_supplied_complete` covers every
accepted pair, including its exact length. `kind15_assembled_inputs`
identifies the executable lane assembly and parameter digest with
the inputs used here. The [file equivalence](../Proofs/Compression/Transfer/Direct/Endpoint.lean)
preserves the actual file. Acceptance enforces key30 and 1 ≤ k ≤ 32.

#### Reduction before numerical assumptions

`kind15_direct_reduction` holds for **any** candidate reconstruction
program, opening reports, comparison, fold routes and paired solvers of
the stated types. The circuits must fit. The comparison slots must be
uniform given their bad sets, and each ideal fold prover must meet Q.
No upper bound on transfer errors, program costs or solver success is
assumed. Poor choices can give a bound above one.

The [inequality](../Proofs/Compression/Transfer/Direct/Reduction.lean)
charges one cutoff term u/(H+1), the shared replay and opening losses
and the sum of the lane losses. Each lane contributes 63 ideal checkpoint
losses, the sum of mismatch probabilities at the reached stages, hash
collision reports and a folding solver term. Each
[solver term](../Proofs/Compression/Transfer/Direct/SolverLoss.lean)
adds the probability of a valid solution on the solver's own tapes to
the probability of a report without a valid solution on the paired
tapes. Any solution for that target counts as a win here. The numerical
theorem requires emission of the exact reported vector, which makes the
second probability zero.

#### Assumptions for the ten-bit bound

1. **Open the same submission.** Assume an admitted reconstruction
   program for each eligible producer. It gets the original preparation
   and online randomness as prefixes and extra private bits. [Readback](../Proofs/Compression/Transfer/Direct/Readback.lean)
   proves that the exchange preserves the uniform joint tapes. One output
   encodes alternating witness and inverse entries for every lane.
   [wrongEvaluation](../Proofs/Compression/Transfer/Direct/OpeningGame.lean)
   requires a parsed file, transcript replay and a passing Akita opening.
   This test applies even if the key pin or round checks fail.
   Assume the joint probability of disagreement with at least one of
   the three requested evaluations and no report is at most 2⁻²⁰. Bound reported
   digest and capacity collisions separately by 2⁻¹⁹ each. The remaining
   reports must produce the actual registered Module-SIS vectors.
2. **Check the replay.** [preliminary](../Proofs/Compression/Transfer/Direct/Preliminary.lean)
   requires the round and opening checks and agreement with the recovered
   tables. It precedes the final key, named-value and matrix checks.
   `kind15_preliminary_density` proves a bad set has uniform mass at most
   2⁻¹²⁰ for each recorded challenge. Assume a [comparison](../Proofs/Compression/Transfer/Direct/DrawComparison.lean)
   with Q = 2²¹ slots, each sampling uniformly after its bad set is fixed.
   The probability of an actual hit missing from all slots must be at
   most 2⁻²⁰. Slots can be correlated. The fresh and aggregate checks
   together cost at most Q/2¹²⁰ plus this gap, once for the batch.
3. **Recover the histories.** [split_submission](../Proofs/Compression/Transfer/Direct/Submission.lean)
   reduces any remaining false acceptance to a false history with
   valid final witnesses. For each lane assume a [route](../Proofs/Compression/Transfer/Direct/FoldChain.lean)
   through the 63 predecessor stages. At each stage, couple the pending
   claims to a message prover with at most Q queries. Charge the joint
   probability of a pending accepted fold and no matching ideal acceptance
   on that stage's full tapes. Assume the sum over the lane is at most
   63/2²³. No individual cap or independence between stages is required.
   The application, count, running instance and fresh instance
   must match. Proof bytes and transcripts may differ. Lean uses the
   checkpoint extractor, appends its private tapes and proves the
   additive error over all stages. Per lane assume probability at most
   2⁻¹⁹ of reaching a report of two distinct inputs with the same scheme
   hash. A machine must emit any resulting folding kernel. The invalid
   lane can depend on the producer's tape.
4. **Price the reductions.** Assume the folding solver's success is at
   most mean work times 2⁻¹³⁷. For Akita assume nonnegative per-target
   rates summing to at most 2⁻¹¹⁸. These are fixed-input hardness
   assumptions for all admitted solvers. The [joint cost proof](../Proofs/Compression/Transfer/Direct/JointPrice.lean)
   adds the mean of reconstruction to that of each reporting program,
   preserving the original tape distribution. The required reporting
   programs, couplings and work ceilings remain assumptions.

#### Numerical check and scope

With H = 2³⁴, K = 1,879,013,896,224,768 and a = (Q+3)KH, the assumed
joint work ceiling is 2a per Akita target and F = a + H + 63(3Q+4)H
for folding. Let d be `adaptiveRate Q`, the ideal checkpoint loss with
both retry limits 2¹²⁸−1. The theorem proves the following upper bound.

```
u/(H+1) + Q/2^120 + 3/2^19 + 2a/2^118
+ k (63 (d + 1/2^23) + 1/2^19 + F/2^137)
```

The first term restores the original execution after truncation. Two
2⁻²⁰ allowances and two 2⁻¹⁹ allowances make up 3/2¹⁹.
`kind15_direct_ten_budget` proves the bound below 2⁻¹⁰ for every
supported k at u = 2²². The [regressions](../../tests/Compression/DirectRegression.lean)
place the 32-lane value strictly between 0.00095868 and 0.00095869.
They also check a short header, the original proof suffix, table
decoding and a bad set chosen after seeing the draw. With a one-bit
kernel output, `malformedKernel` proves that the solver never wins
and the full probability of a report remains in the loss.

`kind15_direct_reference` assumes that Lean's `RegisteredReplay.verify`
returns a file for a 118,123-byte proof of the 64-step reference chain
at the page-size budget. With the statement and proof published, the
copy program has control 128 and cost 2,837,068. It reaches the same file with probability one.
Lean constructs the history and identifies the exact table disagreement
event for every reconstruction program. Separately, the
[native test](../../scripts/kind15_vector.lean) checks the fixture's
trace, accepts its proof and rejects a changed final byte. This exercises
the submission budget. The table extractor and the computational
assumptions remain to be justified.

Independent statement review checked the verifier inputs, statement
choice, original-tape event, solver output failure, the sums across
reached stages and lanes, and the reference submission.
The query limits on the ideal experiments have no proven derivation
from deployed work. Bounding the fixed-transcript comparisons, proving
the expected reporting costs including replay, justifying the control
limits and hardness rates, and linking all Rust executions remain open.
See [the trust boundary](../../../TRUST.md).

### Earlier fixed-statement batch bounds

Start with [CompressedHistory](Compression/History.lean). The L2 theorem
`kind15_batch_loss` bounds the probability that one admitted attacker
submits bytes accepted by `verifyRegisteredBits` for which **any** run
lacks a valid sequence of witnesses between its claimed endpoints.
The key, schedule parameters, spans and public statements are fixed
before the attack. The experiment uses the pinned seed. Its probability
is over the original attacker tape. Rejections contribute zero.

For k runs and Q restoration queries the bound is the smaller of the
following two expressions. The first also covers an empty batch.

```
common = Q / 2^120 + miss + digest + capacity + AkitaMSIS
lane   = 63 × fold + hash + kernel
min (k × (common + lane)) (common + k × lane)
```

The attacker returns one batch. On the event that every opening is
clear, each decider already has both witnesses. Bound each lane on
this event. Pay the probability of any unclear opening and the
transfer errors once for the entire batch. This needs no independence
between lanes. Each term has a separate obligation.

- Lane shapes fit and the compression setup satisfies its premises at
  2⁻¹²⁰. Fold extraction satisfies Assumption 1 at the stated error and
  the admitted class stays closed under each efficient extraction.
- For every attack meeting the tabulated profile, one checkpoint has
  the same distribution of returned runs, including rejection, for
  every event. The checkpoint relates its recovered result to a single
  ideal strategy. Its miss, digest, capacity and terminal Module-SIS
  events obey the four bounds for that same checkpoint.
- Every lane starts admitted for that strategy. For each efficient
  63-stage chain from this start, bound the chance of a reported
  collision with unequal inputs and equal hashes and the chance of a
  report satisfying the lane break relation. Malformed reports cannot
  pay these terms. They fall under extraction failure when relevant.

`kind15_batch_ten` uses the following **proposed** work-dependent
budgets for at most 32 runs and Q ≤ 2¹⁰⁰. W is supplied preprocessing
work plus tabulated control size, random tape allowance and expected
transition allowance at the 256-bit seed. Fold error is at most
(W + 1)/2²³. Each of the other six event bounds is at most (W + 1)/2²⁰.
These assumptions give success at most (111W + 119)/2¹⁸. At success p,
work must therefore reach (2¹⁸p − 119)/111. For W below 2¹⁰, success
is below one half. The controls in [CheckpointRegression](../../tests/Compression/CheckpointRegression.lean)
check the maximum batch budget, the first integer where the ceiling
crosses one half, disjoint batch failures and an invalid break report.

The proof uses the v1 compressed extraction chain and checks the
terminal evidence before applying the two computational bounds.
The stronger rates require independent evidence. For any nonempty
batch, the test theorem `tenAcceptance` proves that the same work
limit already forces *all* acceptance below one half. The mean output
is at most 84,001 bits and each accepted file needs at least 171,352.
This threshold alone cannot demonstrate cryptographic security.

At L2, `kind15_registered_ten` applies to any admitted profile with
at most 32 runs and Q ≤ 2¹⁰⁰. It fixes the v1 setup, terminal plan,
zero offset and clear invalid flag. Assuming lane fit, fold extraction
with error at most 2⁻²², closure, a checkpoint preserving the entire
output law for each admitted producer, stage admission and six event
bounds of 2⁻¹⁹, joint failure is below 2⁻¹⁰. The four checkpoint
events are miss, digest, capacity and Akita Module-SIS. The other two
are the hash and kernel reports after 63 predecessor stages. This
probability bound also applies at profiles large enough to submit the
recorded proof. At the caps the shared expression is 641/2²⁰ for
32 lanes and 273/2²² for three. The caps remain unproved for those profiles.

The preprocessing cost is a parameter. The statement does not price the
work of building the coupled strategy, deriving the fold extractor or
running the primitive reductions. It leaves deployment and the 40-bit
and 100-bit milestones open.

### Work and success for a selected extraction chain

At L2, `kind15_registered_work` bounds the **joint probability of
acceptance and any false history** at the same pinned verifier. Fix the
application, statements, key, public bit string, control limits, rates
and W before choosing the attacker. Keep the lane fit assumptions
and at most 32 lanes. W ≤ 2¹⁰⁰ caps expected attacker work. The proof
also uses W as a hard restoration budget. Expected work alone does
not give this cap. Cover every cutoff in the coupling or step losses.

1. [Solver](../Proofs/Compression/Transfer/ReportMachine.lean) runs
   preparation on the pinned seed. A separate online program reads
   the public bits followed by generated advice. Each tape length is fixed before
   either run. Charge the binary length of each tape size in control.
   Both programs pay for tabulated control, random bits and certified TM2 transitions. Also
   charge the public length once. Control includes hardwired constants.
   A control limit restricts the nonuniform class. There is no certificate
   of the earlier work used to design those two programs.
2. For each admitted machine, supply a strategy for the restoration game.
   [JointOpening](../Proofs/Compression/Transfer/JointOpening.lean) takes
   the product of the attack tape and the ideal draws, then permutes it
   before replay. Both marginals follow. An accepted submission whose
   full returned statement differs from replay counts as unmatched.
   Charge unmatched with no report, digest reports and capacity reports
   at most 2⁻¹⁹ each. Rejection contributes zero to false acceptance.
3. For each lane supply **one** chain of 63 extractors starting at that
   strategy. On its actual stage tape and independent extractor coins,
   the mass of accepted fold claims yielding neither openings nor a
   valid break is at most `adaptiveRate W + 2⁻²³` per step.
   [Selected](../Proofs/IVC/Scheme/Selected.lean) sums the failures
   on this chain. Bound valid hash collisions on the same final tape
   by 2⁻¹⁹. This version requires no statement about unrelated chains.
4. [KernelOutput](../Proofs/Compression/Transfer/KernelOutput.lean)
   requires an admitted solver emitting the canonical bytes of the actual
   reported vector. One solver handles a selected fold chain and one
   per registered tuple handles the Akita reports. [Family](../Proofs/Compression/Akita/Registered/Family.lean)
   checks nonzero kernels and the stated norms against coefficients
   loaded from the fixed setup. Successful page loads agree across
   budgets. It remains necessary to prove loading and to derive these
   reports at all levels. Each solver uses the same public input.
5. The solver tape is paired with its source tape by a permutation of
   their product. Every solver cost must fit the account on that pair.
   The account reserves at least W. Its reserve plus mean overhead
   fits one run budget. The charge covers total solver work pointwise.
   It imposes no separate ceiling on the solver's initial program. [ReplayWork](../Proofs/Compression/Transfer/ReplayWork.lean)
   prices attempt j by its expected cost weighted by reach, capped at
   the run budget times its reach probability. Bound mean attempts by
   3W+4 per predecessor and K+(W+1)(K−1) for compression. These limits
   are hypotheses. For each admitted solver assume success at most mean
   work times a rate. The folding rate is 2^(-hf). The fixed Akita rates
   are nonnegative and sum to at most 2^(-ha). The target events partition
   one report. Apply the separate solver bound to each target.

With tf and ta the respective per-run budgets and K the maximum registered
tree factor, the theorem gives the following sufficient conditions.

```
F = tf + 63 (3W + 4) tf
A = (W + 3) K ta
P[accept and false] ≤ 575/2^20 + 32 F/2^hf + A/2^ha
2^18 F ≤ 2^hf and 2^13 A ≤ 2^ha  imply  P ≤ 831/2^20 < 2^-10
```

The arithmetic in `kind15_work_small` and `kind15_work_forty` satisfies
these tests at the following **hypothetical** parameters.

| W | tf and ta | hf | ha | What Lean checks |
|---|---|---|---|---|
| 2²² | 2³² | 137 | 118 | Both inequalities |
| 2⁴⁰ | 2⁶⁴ | 137 | 190 | Both inequalities. Substituting 118 fails. |

The exponents are assumptions for sensitivity analysis. Attack estimates
supply no expected-work hardness guarantee. For the first row,
`kind15_published_acceptance` takes an already accepted 118,123-byte file
as the fixed public input. A program with 128 control units resubmits it
with probability one for 2,835,340 units. This prices copying, including
the public input. It excludes generating the file. The input must be
identical in the hardness assumptions. The native check below supplies
evidence of acceptance, separate from this conditional Lean theorem.

Nonuniform fixed-key hardness has a necessary control restriction.
`kind15_fold_control` and `kind15_akita_control` use [counting](../Proofs/Compression/Akita/Registered/SmallKernel.lean)
and [literal output](../Proofs/Compression/Transfer/CodeLimit.lean).
For public length L and a valid vector of n bits there exists a program
of control 3n+64 and work 3n+2L+324 that outputs it with certainty.
If this work is below the assumed hardness scale, exclude such control
sizes. For folding, n = 2³¹ given a fitting application. For Akita,
n = 315,392 provided the rank-two width-77 matrix loads. This consistency
test gives no algorithm to find those vectors. The same restriction
matters when choosing attacker control for submission of a fixed file.

### Mean work and hard cutoffs

At L2, [`kind15_registered_curve`](Compression/History/Curve.lean) bounds the
same joint event for k ≤ 64. It separates three inputs fixed before
the attacker runs. W caps **mean** work, H caps the work on each
retained tape and Q limits queries in the restoration game. Couple
only the verifier run on tapes costing at most H. Return rejection on
the rest. The conclusion concerns the original verifier on **all**
tapes. [`Solver.cutoff_sharp`](../Proofs/Compression/Transfer/Cutoff.lean)
charges only successful overruns. The curve pays the coarser bound
u/(H+1) for u equal to actual mean work. Costs are integers.

Use the same public input, solver classes, rates and report obligations
as above. Replace W with Q in the stage loss. For this theorem, supply
a direct mean cost bound on each paired solver selected for that attacker.
F(u) and A(u) are affine with nonnegative integer coefficients, fixed
before the attacker. The result for u ≤ W is

```
D(Q) = (236 + 25 Q) / q² + 3/5^64 + 2 (Q+1)/2^128 + 2^-23
P[accept and any false history] ≤
    k (63 D(Q) + 2^-19 + F(u)/2^hf)
  + Q/2^120 + 3/2^19 + A(u)/2^ha + u/(H+1)
```

Write this bound as B + s u. Success at least p requires work at least
min(W, (p−B)/s). If B + s W < p, it requires **more** than W.
[`fold_charge` and `akita_charge`](../Proofs/Compression/Transfer/RegisteredCurve.lean)
give the constant prices above with Q replacing W, conditional on the
same accounting certificates. No bound on mean work supplies a query
bound for the coupled strategy.

Here are exact tests of the expression for 32 lanes under full replay.
The run price t applies to both reductions. The first two rows test
both the half-success criterion and the stronger probability target.
They do not establish the stated rates, coupling or solver costs.

| W | t | hf | ha | Result with H = Q |
|---|---|---|---|---|
| 2²² | 2³² | 137 | 118 | Below 1/32 at 2²⁹. No cutoff reaches below 2⁻¹⁰. |
| 2⁴⁰ | 2⁶⁴ | 137 | 190 | Below 1/256 at 2⁵⁰. No cutoff reaches below 2⁻¹⁰. |
| 2¹⁰⁰ | 2¹⁰⁰ | 177 | 214 | At least one for every cutoff. |

In the first row, `kind15_small_exponent` requires ha ≥ 128 to get
below 2⁻¹⁰ with equal cutoffs. At 128, `kind15_small_range` gives
exactly 9,385,652,786 through 18,842,781,519 inclusive.
`kind15_small_queries` keeps ha = 118 and meets that target with
H = 2³⁴ and Q = 2²⁴. This needs separate evidence for the smaller Q.
The cutoff merely filters the result by certified cost. It implements
no clock and exceeds the 2³² mean price per reached attempt. The price
therefore needs a separate proof even on the retained tapes.

For H+1 = g (Q+1), the three ratio theorems in [Curve](Compression/History/Curve.lean)
give the exact smallest positive integers g. The first two rows need
910 and 7 respectively to get below 2⁻¹⁰. The last needs 2,649,977,380,797
just to get below 1/2. [`queries_within`](../Proofs/Compression/Transfer/Thresholds.lean)
shows how a pointwise charge of at least g per counted query would
imply the count bound. The correspondence with actual queries and
restoration remains open. The results concern this upper bound alone.

At W = 2¹⁰⁰ a hypothetical F(u) = 2²⁹ u, A(u) = 2¹⁵ u with hf = 137
and ha = 118 gets below 0.28 at H = Q = 2¹⁰⁶. If ha = 107 instead,
`kind15_hundred_maximum` shows that some equal cutoff gets below 1/2
for A(u) = a u exactly when the natural number a ≤ 44. At zero,
`Solver.control_le` rules out this price for any paired solver with
nonempty public input. No such linear reduction is known here. [The independent calculation](../../../paper/checks/registered_curve.py)
checks the thresholds with rational arithmetic. [Regression tests](../../tests/Compression/CheckpointRegression.lean)
check the copy cost cutoff, toy query counting, both ends of the
interval and failed neighboring parameters.

### Replay factors and the registered schedules

[`kind15_checkpoint_table`](Compression/History.lean) applies
[Akita equation (197)](https://eprint.iacr.org/2026/1983.pdf#page=94)
with one application checkpoint, seven nonterminal folds and a terminal
factor of six. The [independent check](../../../paper/checks/akita_checkpoint.py)
counts active blocks from the four pinned artifacts.

| W variables | V variables | K |
|---|---|---|
| 26 | 27 | 503,858,794,070,016 |
| 27 | 28 | 362,308,310,138,880 |
| 28 | 29 | 529,556,299,776,000 |
| 29 | 29 | 563,749,373,214,720 |
| 29 | 30 | 1,879,013,896,224,768 |
| 30 | 30 | 1,129,570,674,278,400 |

`kind15_checkpoint_scale` evaluates the replay expressions under
[Theorem 10.17](https://eprint.iacr.org/2026/1983.pdf#page=78) and
[Remark 10.50](https://eprint.iacr.org/2026/1983.pdf#page=104). At equal
query and per-run budgets of 2^b with b ≥ 10, the compression work
expression is strictly between 2^(2b+48) and 2^(2b+51).
`kind15_replay_forty` places the low end above 2¹²⁸ at b = 40.
`kind15_replay_hundred` puts the 63-step folding replay expression
between 2²⁰⁷ and 2²⁰⁸ and the compression expression between 2²⁴⁸
and 2²⁵¹. These are conservative upper-bound calculations. Cheaper
reductions could change them. No attack follows.

The tables leave the deployed reduction open. In particular, instantiate
the application checkpoint and address resampling, bound the actual grinding
and transcript losses, construct the selected chains and the costed solvers,
justify the fixed-key rates and link the executable checks to Rust. The
ideal adaptive rate alone establishes no claim about fixed Poseidon2.

### Which accepted runs can the ideal prover reproduce?

[The reference chain](Compression/History/Honest.lean) reaches L3 for
**honest ideal restoration**. For any starting state, Lean constructs
one 64-step run of `chainApp` on the 2¹⁷-column circuit, with the pinned
seed and final state given by 64 applications of `chainF`.
`kind15_reference_restoration` supplies an ideal strategy whose probability
of returning those runs and passing `CompressSetup.Clear` is at least
1−2⁻⁴⁷ at exactly 82 draws. The table slices returned on that event
satisfy both the running decider and the fresh relation. No cryptographic
hardness assumption enters this example.

1. [The honest prover state](../Proofs/Compression/Akita/Registered/HonestState.lean)
   retains both witnesses before the final fold. [The registered layout](../Proofs/Compression/Akita/Registered/HonestTables.lean)
   holds the witness cells and lookup counts on disjoint slices.
2. [The honest strategy](../Proofs/Compression/Verifier/HonestGame.lean)
   constructs the inverse table after the lookup challenges. The
   [parameter bounds](../Proofs/Compression/Akita/Registered/HonestParameters.lean)
   charge at most 2⁻⁴⁸ for a lookup denominator and 2⁻⁴⁸ for a key
   denominator. These are honest rejection events.
3. [Restoration](../Proofs/Compression/Game/ReachRestoration.lean)
   queries the draw at the current position, records its answer and
   continues along that edge. It may spend extra queries at a leaf.
   [`Reach.select`](../Proofs/Compression/Game/Reach.lean) uses classical
   choice over messages. It minimizes the rejection allowance. The
   restoration game itself enforces Q. The strategy has no bound on
   computation time or program size.

For a **fixed** tuple r of at most 64 runs and Q ≤ 2¹⁰⁰,
`kind15_restoration_threshold` characterizes when some ideal strategy
returns precisely r with probability at least 1−2⁻⁴⁷. Each run must pass
`RunProof.Pre` and have witnesses of its running and fresh claims. The
[draw count](../Proofs/Compression/Akita/Registered/HonestGame.lean) must fit Q.
Each lane uses 27 fresh draws. Add the witness variables of the common
layout, 25 key rounds and three other argument draws. Below that count
the probability is zero for every strategy. If the witnesses are absent,
`no_opening` bounds the match probability by Q/2¹²⁰.

| Step counts | Witness variables | Draws |
|---|---|---|
| One lane of 64 | 27 | 82 |
| Three lanes of 64 | 28 | 137 |
| 32 lanes of one | 30 | 922 |

For the registered byte verifier, `kind15_registered_draws` proves
acceptance implies the preliminary checks, 1 through 32 lanes and at most
922 draws for this layout. From 922 through 2¹⁰⁰ queries,
`kind15_submitted_iff` leaves exactly the existence of the two witness
types per lane. `kind15_published_opening` starts with an accepted
118,123-byte file, a copy cutoff of at least 2,835,340 and Q ≤ 2¹⁰⁰.
A coupling with total mismatch at most 2⁻⁴⁷ exists exactly when both
witnesses exist in each lane and the file's draw count is at most Q.
The [boundary tests](../../tests/Compression/CheckpointRegression.lean)
include 81 versus 82 draws and the vacuous zero mismatch when the cost
cutoff rejects the copy.

The statements about submitted bytes are L2. The native test checks
file acceptance separately from the Lean proof of ideal restoration.
It remains open to exhibit the witnesses of the recorded commitments.
The strategy above may depend on r. A reduction for randomized
submissions must account for their whole distribution, including
rejection. It must also recover witnesses efficiently and charge the
actual query count, retries and computation. The draw count for one
honest path cannot replace that budget.

### Recorded proof and the registered verifier

The L2 equivalence `kind15_registered_replay` covers the original
bytes at the pinned seed, with the terminal plan, offset zero and
the invalid flag clear. [RegisteredReplay.read](../Implementation/Compression/Akita/Registered/Replay.lean)
checks the pinned key bytes, parses the file, replays the transcript,
checks fresh, main and key sum-check rounds, and runs Akita from root
to terminal with the three derived opening requests. Use the actual
parameter digest of each registered lane. The theorem identifies the
returned runs and requires [Remaining](../Proofs/Compression/Akita/Registered/Replay.lean)
on the very same file. Those checks cover layout dimensions, named
values and terminal scalar equations. `RegisteredReplay.target_eq`
proves that the executable starting sum agrees with the formal
verifier for every such file. It uses all 17 commitment rows, the
five named rows and the lookup contribution of running claims.

For up to 64 runs, `kind15_registered_setup` proves the 2⁻¹²⁰
component premises of [the v1 setup](../Proofs/Compression/Akita/Registered/Layout.lean).
The ideal game needs a layout for every step profile. When no schedule
fits, [widths](../Proofs/Compression/Akita/Setup/Placement.lean) supplies
dimensions only for that game. `RegisteredLayout.selected` proves that
a successful read always has a registered row and the matching round
counts. `kind15_registered_equations` therefore reduces full acceptance
to the read, [keyChecks](../Implementation/Compression/Akita/Registered/KeyCheck.lean),
the named checks, the final main equality and equality of the returned
runs on that file. `RegisteredLayout.shaped` proves the point and block
bounds. `RegisteredLayout.key_checks_iff` identifies the executable key
test with the verifier's lookup exclusions, nonzero row factors and
terminal key equality. None of these lemmas proves that Rust and Lean
compute the same layout for all inputs.

With this setup, the pinned seed, the invalid flag clear, the terminal
plan and offset zero,
`kind15_registered_verify` proves that the bit verifier returns the
specified runs on `seedBits bs` exactly when
[verify](../Implementation/Compression/Akita/Registered/Main.lean) returns
a file on those bytes whose runs are the specified ones. The input is
`RegisteredLayout.inputs`, derived from each v1 lane. The
[named checks](../Proofs/Compression/Akita/Registered/Named.lean)
use the public state and its recomputed digest for each fresh claim.
The [matrix proof](../Proofs/Compression/Akita/Registered/Matrix.lean)
expands the factored rows into sparse column contributions. The
[final equality](../Proofs/Compression/Akita/Registered/Equations.lean)
uses the same points, challenges and file as the key and named checks.

[The vector checker](../../scripts/kind15_vector.lean) runs this verifier
on the recorded 64-step proof. The test theorem `registeredLane_eq`
identifies the assembled lane data, including its four parameter words,
with `RegisteredLayout.inputs`. The checker also compares the public
starting sum, pinned seed, parameter digest and seven-level opening with
independent calculations or the fixtures. It flips the last opening
byte and separately alters the decoded key evaluation, lookup challenge,
row factor, running and fresh evaluations and matrix contribution.
The recorded byte comparisons are native tests. The universal
checkpoint construction remains open.

For any file of the recorded length (118,123 bytes),
`kind15_recorded_submission` prices a deterministic machine that
returns those bytes. Given successful replay at the formal lane
digests, its probability of returning exactly the verified runs is
one iff the remaining checks hold. `kind15_recorded_acceptance` gives
that probability directly given successful `verify` at the formal
inputs. The machine uses no random bits and costs 2,835,242 plus supplied preprocessing. This covers storing
and returning the proof. Its generation cost is separate. The
`recordedBudget` test admits that producer under a profile allowing
2²⁰ random bits, with total work below 2²² if preprocessing costs at
most 2¹⁸. This is a test profile. The proof neither establishes that
preprocessing limit nor a security level of 22 bits.

## Terminal compression

`TerminalCubic.grinding_trace` checks the complete operation order against the registered
Akita grinding-plan digest. The caller supplies the trace. `TerminalCubic.registered_file_norm`
traces the reported integer norm through all six registered file routes.
`TerminalCubic.terminal_reference_loss` gives the uniform-grid bound against five checked
reference pairs. `TerminalCubic.terminal_six_replies` proves that a checked center and one checked
neighbor in each coordinate supply all five sibling pairs. `TerminalCubic.terminal_integer_loss`
and `TerminalCubic.terminal_unit_norm`
give soundness and a nonzero honest example in the fixed-table, fresh-challenge game.
`TerminalCubic.kind15_akita_msis_instances` pins the 75 unique Akita key30 commitment-matrix
Module-SIS instances and their 24 pairwise-incomparable Pareto-dominating frontier instances,
covering the Lean-proved terminal comparison radius `61,877,599,001,600`.
`TerminalCubic.kind15_akita_break_pareto` compares the terminal witness parameters with
the catalog. Each reported Module-SIS break carries a short nonzero kernel vector for the
loaded terminal matrix. Catalog comparisons alone give no reduction between matrix keys.
`TerminalCubic.kind15_registered_runs_verified` proves that acceptance pins the setup seed
and replays the seven Akita levels. Given a checkpoint coupling and four event bounds,
`TerminalCubic.kind15_registered_fixed_transfer` bounds transfer for that verifier at
the supplied machine and query budgets. `TerminalCubic.kind15_terminal_comparison_akita_break`
and `TerminalCubic.kind15_terminal_recovery_akita_break` classify terminal failures.
`TerminalCubic.kind15_akita_knowledge_of_checkpoint` and
`TerminalCubic.kind15_v1_compressed_knowledge_of_checkpoint` use the coupling's ideal strategy.
`TerminalCubic.kind15_seeded_transfer_of_checkpoint` applies to a hypothetical verifier family
with an accepting input at every seed. Constructing the concrete compact driver TM2 for `Retry.interactive_fold_compact` and the
concrete middle-level (root through level 6) checkpoint extractor remain open.

## Protocol and verifier declarations

* `Fold` gives completeness and opening extraction for Figure 2. DR-001 also recovers satisfying witnesses.
* `FPrime` gives soundness and completeness of the augmented lane circuit.
* `IVC` gives the single-function HyperNova extraction bound and v1 lane completeness.
* `Nebula` covers the memory check from *Nebula: Proving machine executions via folding schemes*
  (ePrint 2024/1605), including the conditions for a valid execution.
* `CCS` covers field-to-ring encoding and CCS linearization as used in
  *Cyclo: Lightweight Lattice-based Folding via Partial Range Checks* (ePrint 2026/359).
* `Deployed` states executable correspondence, interactive security and compressed final verification.
  `kind15_file` identifies the registered run statements and typed aggregate argument in accepted
  bytes. `kind15_schedule_capacity` gives the exact batch limits for the pinned key30 rows.
  `kind15_fixed_file` derives witnesses from the registered transcript, its three opening
  evaluations, and the conditions on its draws. `kind15_akita_root` checks the ordered root groups
  and the first Akita message. `kind15_akita_weights` derives the root batching weights
  from the registered descriptor and the proof nonce. `kind15_akita_fold_challenges`,
  `kind15_akita_fold_cursor` and `kind15_akita_sparse_challenge` cover the next two nonces,
  transcript position and signed sparse polynomials. `kind15_akita_successor` derives the first
  ring-switch challenge, and `kind15_akita_successor_openings` lists the remaining extraction assumptions. `kind15_packed_file` gives the packing assumptions.
  `kind15_akita_ring_switch` replays both row and witness points. `kind15_akita_relation_scalar`
  and `kind15_uniform_relation` give the scalar formula and its collision bound under uniform draws.
  `kind15_akita_stage_one` checks the root digit rounds. `kind15_akita_balanced_digit` states the
  exact digit range. `kind15_akita_digit_trace` classifies failures on the actual transcript,
  and `kind15_uniform_digit_check` bounds the loss for uniform draws and a true terminal opening.
  `kind15_akita_stage_two_input` gives the public mixture, and `kind15_akita_stage_two` checks
  the terminal cubic equation using the resolved weights. `kind15_akita_registered_weights` derives the binary
  and packing contributions from the registered layouts and the compression-linear contribution from
  the fixed public matrix. On the ordinary root, `kind15_akita_ordinary_matrix` computes the remaining term
  from the Stage 3 claim. `kind15_akita_setup_product` classifies false claims on the replayed transcript.
  `kind15_uniform_setup_product` bounds their success in the uniform experiment with true terminal evaluations.
  `kind15_registered_setup_binding` derives the entire setup query from the registered layout and
  prior transcript. `kind15_public_setup_binding` identifies the unique opening value obtained from the full SHAKE prefix.
  `kind15_akita_child_openings` identifies the two commitments and their batched opening in the first recursive child.
  `kind15_akita_child_response` follows the signed fold challenges drawn from that child batch.
  `kind15_akita_child_switch` continues from its response to the successor commitment and both evaluation points.
  `kind15_akita_child_cubic_input` checks the child range image and starts the cubic sumcheck.
  `kind15_akita_child_initial_value` identifies its public terms. `kind15_akita_child_interstage_loss` bounds the uniform batching loss.
  `kind15_akita_child_cubic` checks the terminal equation at a supplied linear weight.
  `kind15_akita_child_compression` derives its quotient-lift component from the fixed setup matrix.
  `kind15_akita_child_packing` derives the packing term from the child’s two signed groups. `kind15_akita_child_linear` shows the remaining relation-matrix premise.
  `kind15_akita_second_response` follows the singleton coefficient-packing child through its signed response.
  `kind15_akita_extension_handoff` covers the 23-round extension reduction on row (30,30).
  `kind15_akita_dispatched_file` traces an accepted file through the handoff selected by its registered row.
  `kind15_akita_second_switch_file` continues both branches through the level-two payload and challenge checks.
  `kind15_akita_second_cubic_file` reaches the level-two cubic from the submitted bytes.
  At level seven, `kind15_akita_terminal_suffix` starts from a supplied predecessor.
  `kind15_akita_terminal_incoming_opening` recovers its incoming value from two checked scalar
  trees under a common terminal commitment, or identifies a tagged digest collision or a short
  vector in the registered eight-row matrix kernel. The tree and its production cost remain
  obligations for the deployed `OpenSecurity.compressed_opening_transfer`. For fixed source blocks and
  independent uniform row and scalar draws, `kind15_uniform_terminal_opening` bounds the fraction
  of challenge tuples accepting a fixed false opening by 33 divided by the challenge set size.
  `kind15_uniform_terminal_extraction` selects the terminal tree from a fixed reply function
  above density 33 / |S| + 1 / |C|, with independently uniform scalars in S and ring challenges in C.
  `kind15_terminal_full_certificate_size` counts at least 516,560,652 distinct checked
  challenge tuples across the two scalar trees and five coordinate forks per leaf. `kind15_terminal_nonce_support` bounds the tuples reachable at a fixed
  cursor. `kind15_terminal_pool_conditioning` and `kind15_terminal_pool_cost` give the exact law
  and capped mean draw count when the whole terminal pool message is sampled uniformly.
  `kind15_terminal_pool_window` identifies its 38 native Keccak outputs.
  `kind15_terminal_pool_permutations` gives the group law and the loss for reusing a capacity
  at a fresh query of a uniform ideal permutation, with the earlier query history held fixed.
  `kind15_terminal_nonce_grinding` bounds selection among nonce pairs at fresh inputs when
  the cursor has room to absorb both nonces and the target set is fixed before their outputs.
  `kind15_terminal_nonce_reader` identifies the same reader in the deployed nonce sampler and
  the ideal-permutation experiment. `kind15_fixed_keccak_probe` distinguishes the raw fixed Keccak
  permutation oracle from a uniform permutation oracle at the public zero state in one query.
  `kind15_adaptive_nonce_grinding` allows a bounded two-way query prefix to choose the menu
  and target set, and charges wins at previously answered inputs separately.
  `kind15_terminal_world_conditioning` preserves event counts on full permutation completions.
  `kind15_terminal_continuation_queries` simulates a continuation with 38 extra calls.
  `kind15_terminal_coordinate_values`, `kind15_terminal_sparse_forks`, `kind15_terminal_fork_retries`
  and `kind15_terminal_coordinate_reader` give the single-coordinate fork, sparse-bin loss,
  capped raw-word retry bound and ring values returned by the verifier reader.
  `kind15_terminal_observed_fork` runs the capped search using only the observed permutation
  and bounds its mean query count, failed tapes and returned challenges.
  `kind15_terminal_group_fork_failure` counts accepted worlds where at least one of the five
  coordinate searches fails on the shared retry tape. From a supplied level-seven entrance,
  `kind15_terminal_file_search_loss` covers an adaptive suffix prover and locates its accepted terminal input.
  `kind15_terminal_inverse_query_loss` charges first discovery through an inverse query.
  `kind15_terminal_file_matrix_openings` gives a matrix preimage for each T column or a tagged digest collision.
  `kind15_terminal_file_opening_loss` also recovers the E evaluation for each source vector, up to collisions
  on the actual terminal absorption traces or on the tagged T or E encodings.
  `kind15_terminal_evidence_loss` bounds failure of the executable recovery whose verified result contains all six raw suffixes, their receipts
  and five concrete findings. `kind15_terminal_five_opening_loss` charges the two parameterized collision risks.
  `kind15_terminal_recovered_comparison` clears the denominators of unequal openings
  recovered on two paths with matching T fields and bounds the resulting kernel vector.
  `kind15_level_six_terminal_comparison` obtains those fields from two level-six ring-switch
  reads with matching output capacities after tau1, or returns a traced capacity collision.
  `kind15_terminal_cubic_handoff` replays the last cubic into the terminal entrance given its
  input claim, expected-output evaluator and grinding context on the path without an inherited setup draw.
  `kind15_terminal_physical_range` derives the cubic cursor, range image and physical L2 batch
  from the registered level-six ring-switch exit.
  `TerminalCubic.fifth_fold` derives the level-five signed fold and cubic result from the preceding checkpoints.
  `TerminalCubic.middle_fold_file` derives those checkpoints from the checked file on rows (26,27) and (27,28).
  `TerminalCubic.fixed_matrix` derives the reduced matrix weight from the 32 fixed setup pages.
  `kind15_terminal_cubic_output` checks the raw terminal equation given the reduced matrix weight.
  `kind15_terminal_raw_handoff` derives both incoming scalars from the preceding commitment,
  opening payload and extension reduction. `kind15_terminal_raw_prefix_loss` bounds collisions
  of two fixed prefixes under fresh uniform challenges.
  `kind15_akita_digit_binding_trace`
  follows both checks on the actual challenges. `kind15_uniform_digit_binding` bounds their
  combined loss in the uniform game with the same fixed witness at the terminal opening.
* `PrimitiveSecurity.msis_seed_prefix_floor` gives the seeded Module-SIS advantage required at each prefix-table budget.
* `Compiler` gives the arithmetic-gate compiler, CCS readback, the default running instance, fixed
  clear-proof size, polynomial-time proofs for both forward encoders and decoders, and extension of any accepted clear prefix on valid advice below the cap.
* `Retry` bounds the queries needed to rewind a public-coin fold.

## Extraction and primitive security

* `Security.interactive_fold` proves public-coin extraction with loss below 2⁻¹¹⁹ at the
  stated machine budget. `adaptive_fold_iff_unopenable` characterizes the fixed-hash fold.
  `fixed_stage_evidence` and `adaptive_fold_evidence` prove zero loss for the evidence alternative at
  fixed-setup and pre-setup budgets respectively. `adaptive_evidence_any_depth` covers every
  declared depth because the clear verifier accepts at most 64 steps. `adaptive_history_any_depth`
  charges witness loss to the two primitive advantages at the capped reporter budget. `adaptive_history_iff_unattainable` identifies the exact loss for actual witnesses at
  the history-selection table budget. `deterministic_history_failure` relates it to the endpoint of the application.
  `block_history_search` finds a row-valid history or proves that none reaches the decoded endpoint at the required depth.
  `adaptive_extractor_call_time` bounds the mean total transitions of the fold-extractor calls on a decoded chain.
  `adaptive_extractor_call_deadline` charges missed histories and calls exceeding a transition limit on those same tapes.
  `compressed_transfer_of_coverage` transfers a bound to a reference verifier only with coverage of its accepted bytes and public endpoints.
  `compressed_false_tape_count` counts accepted compressed submissions with no valid history over a fixed attacker’s tapes.
  `compressed_history_certificate` gives zero loss when exhaustive search succeeds at the attacker’s output width.
  `kind15_deterministic_transfer_iff` relates subunit transfer to the registered deterministic endpoint when an accepted file fits the budget below the query floor.
  `compiled_history_failure` characterizes failure when no sequence of private source advice reaches the endpoint.
  `clear_history_output_cutoff` and `clear_history_output_budget` bound positive-step submissions on
  a framed statement containing the tagged clear proof. `finite_chain_profile` charges the exact stage and tape widths of a supplied chain.
  `fixed_setup_physical_fold_evidence` exhibits a zero-coin extractor that always reports a fixed-setup commitment break.
  `bounded_recursive_history` constructs the indexed chain at a budget fixed by the initial records,
  root tape bound and depth. `indexed_chain_machines` charges all stage and extractor maps.
  `normalized_chain_machines` covers other tape codecs by reindexing their uniform tapes.
  `supported_recursive_closure` covers arbitrarily many deterministic rounds on the reachable record set.
  `clear_history` composes physical machines on inherited framed tapes. `recursive_fold_projection` implements the fold projection.
  `recursive_successor_inputs` computes the parent record and extractor answer on one tape.
  `recursive_record_bytes` specifies the executable update on their canonical encoding.
  `recursive_update_time` certifies an affine-time update with finite-table control at fixed setup.
  `canonical_recursive_closure` composes that update with fold projection and child replay on the canonical wire.
  In the earlier typed-coin model, `recursive_closure_coin_partitions` counts the labeled child-tape behaviors required by the free choice of coin equivalence.
  `recursive_closure_fails` and `recursive_closure_fixed_stage` exhibit machine budgets that refute unrestricted closure.
  `recursive_closure_fixed_wire` constructs incompatible budgets on any chosen v1 stage wire.
  `physical_fold_knowledge` preserves fold error using actual machine coins. `adaptive_physical_chain`
  certifies those coins on every edge counted in the adaptive witness bound.
  `deterministic_chain_budget` admits every depth on indexed tapes from a charged root and zero private bits.
  `adaptive_history_fitting_output` gives the exact loss at a fixed witness length limit. `adaptive_history_output_floor`
  relates the same event to any extractor's charged output capacity.
  `recursive_closure_output_floor` gives the empty-input output budget required to cover all typed break reports.
  `fixed_clear_chain` supplies stage machines for every fixed-setup typed prover. `decoded_recursive_history`
  covers the original machine tapes accepted for one application and seed at a pre-setup fold budget.
  `adaptive_history_from_decoded_chains` uses the decoded chains to bound one pre-setup witness
  selector's loss, weighting terminal evidence by the original seed and tape distribution.
  `adaptive_history_from_stages` gives conditional history recovery through 64 steps.
  `history_reporter_hash_limit` gives the state-hash limit for its finite-table evidence reporter.
  `compressed_query_floor_transfer` characterizes transfer below the ideal verifier’s 27k+9 draw threshold.
  `compressed_file_history` gives its consequence for the selected run of any file within the stated budget.
  `compressed_all_budgets_iff` characterizes subunit transfer when every machine budget and query count is allowed.
  `kind15_file_length` gives the registered file length outside the final opening. `kind15_output_cutoff`
  and `kind15_output_budget` bound submissions using the attacker's output capacity.
  `kind15_one_step_loss` identifies three events on the same checked compressed file.
  `kind15_one_step_transfer` gives the transfer guarantee from their probability bounds.
  `kind15_akita_transfer` separates failure to extract packed partials from cancellation
  under the fixed Akita root weights. `kind15_akita_history_loss` gives the four loss terms
  through 64 steps.
  `kind15_pool_distribution` and `kind15_pool_rejection` describe the eight-word decoder on
  uniform input. `kind15_uniform_queries` bounds adaptive cancellation in the memoized uniform
  experiment. `kind15_query_transfer` states the coupling and event bounds needed for one real step.
  `kind15_query_match_limit` bounds the share of deployed replies that a uniform log can match.
  `kind15_sponge_transfer` bounds one real step using the cancellation test on deployed and ideal sponge replies.
  `kind15_history_loss` covers longer runs under fixed-setup fold extraction.
  `kind15_transfer_from_recovery` gives a sufficient ideal opening estimate for compressed verification.
* `PrimitiveSecurity` projects collision and Module-SIS outputs to the deployed primitive games.
  `state_hash_ideal_queries` bounds a pair chosen after adaptive ideal queries. `state_hash_uniform_table` identifies its
  probability with sampling a whole function table before the first query. `state_hash_fixed_pair`
  gives a deployed state-message collision and the exact ideal probability for the same fixed pair.
  `framed_state_hash_seed` and `state_hash_constant_threshold` give the seed law and constant-output
  threshold for the framed A2 evidence game.
  `msis_seed_coverage` bounds success by the fraction of covered DR-011 seeds. `msis_uniform_family`
  and `msis_seed_comparison` state the ideal rank-17 bound and the excess probability for seed-derived keys.
  `msis_uniform_ring_family` uses the two degree-32 factors, and `msis_uniform_short_vector` gives the
  exact full-matrix probability at the chain norm bound. `msis_short_seed_comparison` uses that probability
  on the eligible family. `msis_single_seed_floor` charges one fixed framed output, and
  `msis_seed_family_separation` exhibits a family covering every seed.
  `msis_table_limit` and `history_reporter_msis_limit` give the finite-table limits on seeded Module-SIS hardness.

## Cost and open obligations

* `Cost` proves polynomial-time preparation of the complete serialized key under the Rust v1
  column cap and refutes the same bound for unbounded column exponents. It gives separate
  costs for the commitment matrix, layout words, Keccak-f[1600] and the Poseidon2 permutation.
  Its succinct-fold theorem uses a 32-byte verification key and a finite prefix table with
  at least 2²⁴⁸³⁸⁴ control units. It also proves polynomial-time production of the full honest
  fold output and affine-time production of the complete clear prefix update. Both charge the finite tables to control.
  `Cost.registered_driver_cost` builds the intermediate proofs from one accepted initial request
  and a list of valid advice vectors, and returns a final proof accepted by the registered verifier.
* `OpenCost` and `OpenCompiler` index the cost and compiler predicates. `OpenSecurity` defines the outstanding propositions. Their names
  are checked against `artifacts/open-claims.txt`. The proof census covers the other claim modules.

HyperNova (ePrint 2023/573), Definitions 7–12 and 29 and Appendix H.3, Lemmas 17–18, supplies
the comparison for one application function under the v1 cap. Non-uniform dispatch, zero knowledge, CycleFold and nlookup require
additional constructions outside this profile.
