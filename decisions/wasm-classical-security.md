# Classical security of the four WASM sizes

## Status

Accepted for the work target on 2026-11-22. The complete public WASM verifier
must reach 128-bit classical work at one-half success probability. The default key30 uses the Akita parameters below. The proposed changes to folding and memory fail the combined budget when the reduction counts nested reruns. [Deployed profile and gates](../SPEC.md)

## Problem

A false final statement must be hard to prove through the public WASM memory
verifier. Measure the classical work needed for an adversary to succeed
with probability at least one half. The target is `2^128` operations.
Count oracle calls and prover work in that cost. The per-component
checks each allow up to that many queries. A complete proof must charge all
calls to the same work budget. Akita also bounds the total error at a
fixed query count. Giving each protocol
component the full error budget would overstate the security of their sum.

## SuperNeo

The field and ring are fixed. SuperNeo v1.2 permits extension-field
challenges. The shipped fold uses the quadratic extension. A cubic field
is possible for folding alone. The smallest larger field that contains the current
quadratic field has degree four. The pinned Akita configuration also
requires a power-of-two extension degree. A change affects the
recursive verifier, its witness and its emitted circuit packages.

## Decision

Evaluate the following changes on the light path. The four sizes allow at
most 30, 24, 24 and 24 steps. The estimates below use the current sizes and
counts. Each estimate applies only to the indicated part of the bound.

- **Memory.** For the four fixed sizes, pack index `g`, timestamp `t` and
  value `v` into the field word `v + 2^32 · (t + 2^w_ts · g)`. The largest
  encoding space is `5 · 2^61 < q`. The circuit must enforce these ranges
  and bind the operation, initial and final records before the challenge.
  At three independent base-field points, compare the product of
  `point − packed_record` on the two sides. Three challenge words and six
  running products fit the current twelve words for challenges and products.
  With four-word digests the compact carry is 36 words. With five-word
  digests it is 42. The deployed carry has 39 words.
  The unequal-multiset root bound over all segments is `S_max · m³/q³`.
  For Micro, Small, Medium and Large the whole-bit floors are 147, 147, 145
  and 143. One quadratic point or two base points exhaust their respective
  bounds at the target work. One quadratic and one independent base point
  also fit in three challenge words and give 160, 160, 159 and 158 bits.
  These bounds count the fixed records. The adaptive memory argument also
  charges the retry term normalized by the probability of successful reruns.
  [Lean proof](../formal/nightstream-fprime/tests/NebulaRepeatedFingerprint.lean) · [Rust checks](../crates/neo-wasm/tests/wasm_sizes_lean.rs)
- **Folding and final compression.** Increase the scalar challenge degree for
  both the light polynomial tests and the ideal final test. Their quadratic
  terms each exceed one at the work limit. Degree three is sufficient for the
  numerical bound. Degree four is the smallest that retains the current
  quadratic subfield and is compatible with key30. Keep the ring challenge
  and four independent base-field lookup challenges. With up to
  `2^128 + 2^64` counted calls, their statistical subtotal is below 19 parts
  per million for Micro and 16 for the other sizes at the current dimensions.
  A quartic implementation needs four base words per scalar coin, new transcript
  packing and a new F′ relation. The current rank and key widths describe the
  old relation. Recount constraints, challenge addresses, public cells,
  witness widths and key fit on the regenerated packages.
  [Lean fold and final bounds](../formal/nightstream-fprime/tests/AxiomsFoldGate.lean) · [Rust count check](../crates/neo-params/tests/piccs_test_error_lean_parity.rs)
- **Akita.** Use the quartic evaluation field for key30. It
  contains the existing quadratic opening points and values. In Akita’s
  cyclotomic basis the embedding sends `a + bu` to `(a, 0, b, 0)`. The
  verifier samples its internal scalar challenges in the full quartic
  field. The outer Nightstream argument still uses quadratic challenges.
  The verifier admits a signed-unit shell of weight 37 for dimension-128
  packing. Its degree-64 Euclidean groups use the signed (26,26) shell
  with operator-norm threshold 26. Both rows have 1,408 root coordinates
  with 144 bits of support. The full rows have 1,706 (W26) or 1,713 (W27)
  coordinates at 144 bits and 14 more at 140 bits. The root contribution
  at `2^128` probes is about 0.021484375. The worst-row Fiat–Shamir charge is
  below 0.029557, within the 1/32 allocation. The accounting takes
  no credit for grinding. The shipped schedule requires zero nonce probes and
  retains the separate bounded fold-response trials. [Field check](../formal/nightstream-fprime/tests/AkitaQuarticField.lean) · [Threshold-26 certificate](../scripts/check_akita_terminal_support.py)

  Let `B = 2^128`, charge one operation per oracle call, and let the sum
  of all adversary calls and other adversary work be at most `B`. Count
  verifier calls as well. The numerical check reserves up to `2^64`
  additional calls for verification. For each replay, the reduction
  charges the adversary run plus verification, replay and extraction
  overhead. Both the conditional per-run overhead and the one-time
  overhead have ceiling `B`. For `Q` calls, `L` other operations, tree size `K` and overhead
  ceiling `H`, the expected-work cap is `(Q+2)K(Q+L+H)+H`. The
  adaptive two-row calculation uses the
  larger extraction tree, 589,432,422,942,720 nodes, and all 116 physical
  matrix occurrences. It includes coefficient, Euclidean and compression
  views. At the emitted ranks their summed inverse whole-bit prices are
  `1,966,166 / 2^336`. This gives a binding charge below 0.001918 under
  the expected-work MSIS premise of Akita Remark 10.50. The smallest modeled ADPS16 price is
  320.616 bits. [Rust estimator](../scripts/akita_matrix_prices.rs) · [Rust row replay](../scripts/akita_row_errors.rs) · [Lean ledger](../formal/nightstream-fprime/tests/AkitaQuarticLedger.lean)

  Use distinct SHAKE256 tags for the root commitment digest and the two
  recomputed terminal messages. The 256-bit digest in Akita (213) gives
  a bound above one half already at an admissible split of the work.
  For a total of `C` counted calls and at most three variable digest
  positions per challenge query, the sum of the unscaled digest terms
  is at most `9C²/10`. With the field and matrix charges, 257 output bits
  give a sum below 0.481474. The smallest whole-byte choice is 33 bytes.
  Its sum is below 0.034990. The shipped catalog binds protocol epoch 7. The expanded Akita proof stream has a ceiling of 147,686 bytes on each row. The outer Nightstream proof adds its own fields. [Shipped catalog and key](../crates/ns-compress/artifacts) · [Reproduction](../scripts/akita_schedules.py)

- **Poseidon2.** At the current width of 16, the separate-finder accounting
  needs five capacity and five digest lanes for a hard call limit of
  `N = 2^128 + 2^64`. The present four-lane capacity fails the duplex bound,
  and four output lanes fail the sum of birthday bounds. For `d` light
  stages, budget three collision finders per stage, one state-link and
  one memory-chain finder. The candidate reserves one more for memory retries,
  one duplex transfer per stage, one for final compression, and an ordinary
  transfer for the memory challenge. The two-run memory reduction below needs a smaller collision bound to meet that allowance. The five-lane hash allocation is below `2^-54`
  under these call limits. Four digest lanes can be retained if all collision
  events reduce to one fresh-input table across every replay. A two-batch
  count bounds that joint birthday probability by 0.453126. No deployed
  theorem constructs this table. [Lean hash bounds](../formal/nightstream-fprime/tests/AxiomsHashEncodings.lean) · [Rust hash bounds](../crates/neo-params/tests/poseidon2_tests.rs)

### Combined work and binding

Let `B = 2^128` bound all adversary work, including oracle calls. Allow
`V = 2^64` additional verifier calls and put `Q = B + V`. Using `Q` as
an upper bound in each error term also covers every split of the same
adversary budget. A replay, including verification and local overhead, has
work ceiling `W = 2B + V`. The cutoff is `R` adversary runs. The price
assumption bounds the advantage of the main Ajtai solver by its total work
divided by `2^h`. One light stage then contributes at most
`(7Q + 124)/R + R·W/2^h` in addition to its statistical, hash and setup
terms. The full coefficient includes both hash-finder cutoff losses.
The kernel-only cutoff uses `3Q + 61`. [Light reduction](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/RandomOracleSetup.lean)

The table uses five output lanes, `h = 274` and `R = 2^138`. It prices the components under an external cap of `Q` per stage and finder, including the entire memory sampler. It omits the cost of constructing those stage adversaries and the loss from truncating the reverse extractor. The model
allows up to rank 31 in the direct rank-mixing and setup terms. Other
circuit dimensions use the current census. The hard call caps on each
stage, finder and the complete memory sampler are separate proof obligations.

| WASM size | Scheduled stages | Fixed-record memory bits | Sum under external caps only |
|---|---:|---:|---:|
| Micro | 30 | 147 | 0.474463 |
| Small | 24 | 147 | 0.386569 |
| Medium | 24 | 145 | 0.386573 |
| Large | 24 | 143 | 0.386591 |

At 273 price bits the cutoff and binding terms alone exceed one half on
Micro for every positive cutoff. This follows from their product, which is
independent of the cutoff. At the recorded 140 whole price bits, a new
reduction with no cutoff loss could afford 31 full-cost runs per stage on
Micro under the same allocation. A 32nd run exceeds it. The joint four-word
digest option fits all sizes with 286 price bits and `R = 2^144`.
[Combined Lean check](../formal/nightstream-fprime/tests/WasmClassicalBudget.lean) · [Independent Rust check](../crates/neo-params/tests/piccs_test_error_lean_parity.rs)

At the recorded chain norm of 25,165,824 and width of `2^28` coefficients,
the ADPS16 classical cost calculation gives 140.160 bits for rank 18,
268.932 for rank 29, 281.488 for rank 30, and 293.752 for rank 31. Rank
30 is the first modeled rank to clear 274. These projections use
ProtogaLattice's decimal calculation at revision `12f16b65`; rank 18
reproduces the recorded Sage result. An attack cost does not establish a
work-to-advantage law for the fixed public key. A changed rank requires
new setup and circuit keys, a fresh census and a new price for the actual
matrix. [Deployment estimate](field-2p64-59-ring-x64.md) · [Estimator method](https://github.com/malb/lattice-estimator/blob/3e48ef421ec256afddb3e7d2249a77eab6e9ba12/estimator/sis_lattice.py)

### Reverse extraction and memory retries

At a collision-free, successfully extracted prefix, each nonempty WASM fold
uses circuit 0 and its light key. A terminal statement at iteration `i`
has at most `i − 1` such targets. The general reverse walk also selects an
extractor answer at the base visit. The count of nonempty targets therefore
applies only on the good prefix. [Walk invariant](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/LightVisit.lean) · [Four public iteration caps](../formal/nightstream-fprime/tests/WasmLightVisits.lean)

In the classical random-oracle model, one light extraction runs its stage
adversary once and at most `E` more times. Each retry replaces the answer
at the original `ρ` address. This replaces one whole oracle answer. The
ring sampler reads its first five field words. The computation follows the same query prefix
through its first read at that address. If it never reads the address, it
returns the same result. After reading the replacement it can take a different
branch and query new addresses.

The 58 verifier challenge reads use 34 distinct oracle addresses. The
28 alpha coins and gamma share five answers. The 28 sumcheck rounds and
`ρ` use one each. The extractor first compares the retry's final address
with the original. A different address ends that retry. An equal address
fixes the full transcript, so the verifier can use its original 34 answers
and the replacement at `ρ`. At `Q` adversary queries per run, the original
and all retries together use at most `Q + E·max(Q − 1, 0)` distinct
adversary addresses, plus up to 34 verifier addresses and `E` replacement
draws. This includes prover queries in the refresh namespace. For an
MSIS solver's separate resampling step, only the addresses before the fork
index retain their original table. Every queried address outside that set
reads from the solver's new table. [Light extractor](../formal/nightstream-fprime/NightstreamFPrime/Lifecycle/BoundedDepth/RandomOracle/LightReverseClock.lean) · [Solver and retry bounds](../formal/nightstream-fprime/NightstreamFPrime/Lifecycle/RandomOracle/FreshQueries.lean)

Across nested retries the extractor identifies a primitive draw by its
table and address. A rerun with the same coins reuses identical table entries.
An inner replacement at the same address takes precedence on that branch.
For a base computation with at most `F₀` distinct addresses, the nested
trace has at most `Fⱼ₊₁ = (E + 1)Fⱼ + 34 + E` primitive draws. For two
histories with a cap of `C` each on fold draws and internal eta reads, the
union including checkpoints and the replacement has size at most
`2(C + 1) + 1`. The numerical check splits adversary calls equally between
folding and memory, reserves `2^64` verifier calls, and uses the trial
cutoff `2^138` at each modeled light stage. The exponents it prints are
floors of the logarithms of upper bounds. [Nested trace and two-history bound](../formal/nightstream-fprime/NightstreamFPrime/Lifecycle/BoundedDepth/RandomOracle/LightReverseClock.lean)

At an allowed budget split with `Q = 2^127`, one pivot leaves `Q − 1`
queries per branch. At 1,593,092 disjoint branches, the number of new
addresses divided by the ring challenge space `5^64` first reaches one
half. Lean constructs a light-stage oracle computation and a tape with
`2^22` such branches and exactly `2^22·(Q − 1)` new canonical `ρ`
addresses. The scan can reject every retry. This ratio exceeds one.
For cutoffs below `2^22` the existing uniform loss `(Q + 1)/E` already
exceeds one half. The witness concerns the hard address count. It gives
neither a probability of producing the tape nor a forgery probability.
All four WASM sizes allow a second fold. Positive Akita, memory or matrix
charges only increase this accounting bound. [Concrete trace](../formal/nightstream-fprime/tests/FreshQuerySupport.lean) · [Combined Lean check](../formal/nightstream-fprime/tests/ReverseWorkBudget.lean) · [Rust check](../crates/neo-params/tests/piccs_test_error_lean_parity.rs)

A smaller quantity controls the fold's repeated-scalar and extraction
cutoff terms. Fix all oracle answers except at one candidate address.
Count that address if some replacement lets the fold succeed and select
that address as its final `ρ`. Let `H` be the expected number of such
addresses over the base oracle. Lean proves that the success-weighted
expected retry count is exactly `H`. For the one-coordinate light fold,
the repeated-scalar term is at most `H · sampleError` and the cutoff term
is at most `H/E`. The mismatch, polynomial-test and solver terms have
separate charges. A queried address on a rejected branch can add to the
hard query count without adding to `H`. A small upper bound on `H` for
the public reverse stages remains open. With the trial cutoff `E = 2^138`,
the cutoff term alone needs `H < 2^137` at a single stage to stay below
one half. The combined allocation also charges the other stages. [Reachability and cutoff proofs](../formal/nightstream-fprime/NightstreamFPrime/Lifecycle/RandomOracle/FreshQueries.lean)

The existing memory round runs the same history sampler on two oracles
with the same coins. It replaces the pair of quadratic challenges at the
first run's selected point. With at most `Qη` raw eta queries per run,
the two checked traces together visit at most `Qη + 1` distinct addresses
if the raw sampler misses the selected point. If it queries the point,
the bound is `2Qη` with different final checkpoints and `2Qη − 1` with
the same checkpoint. A winning disagreement requires the same checkpoint.
There is one separate replacement draw. The gross work bound still counts
both sampler runs and both checkpoint reads.

Let `Dη` be the expected number of distinct raw eta addresses in the
first run, and `P` the two-run disagreement probability. The normalized
retry mass is at most `Dη·t + P/(4t)` for any positive `t`. Thus
`Qη·P ≤ ε²` suffices for an allowance of `ε`. The separate until-success
procedure has an expected ceiling of `Qη + 1` extra runs. [Memory retry proofs](../formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/EtaRetryFinder.lean) · [Rust retry tests](../crates/neo-wasm/tests/wasm_sizes_lean.rs)

| WASM size | Scheduled slots | Maximum nonempty targets | Chain permutations, deployed 4 words | Chain permutations, proposed 5 words |
|---|---:|---:|---:|---:|
| Micro | 30 | 29 | 2,286 | 2,490 |
| Small | 24 | 23 | 2,742 | 2,990 |
| Medium | 24 | 23 | 5,456 | 5,952 |
| Large | 24 | 23 | 10,944 | 11,944 |

The two closing segments contain `6(n + 1)` tagged hash inputs. The table
counts one forward pass over the three chains of each segment with the
prefix digests retained. The plan digest is an input. Producing the two
histories, selecting the point, checking the segments and any other
permutation queries of the sampler need their own work budgets. Even before
nesting, at `Qη = 2^127` the separate five-word ideal collision and sponge
bounds evaluated at `2Qη` calls plus the two chains are too large to give
`Qη·P < 1/4`. This calculation uses an upper bound for `P` and assumes the same retry
reduction for the proposed three-base-point challenge. That protocol change
still needs its own implementation and reduction.
[Permutation accounting](../formal/nightstream-fprime/tests/ReverseWorkBudget.lean) · [Independent Rust counts](../crates/neo-params/tests/piccs_test_error_lean_parity.rs)

**Accepted folds and memory retries.** Fix a light-stage program, its coin,
refresh table and key slot. A queried address other than the original
`ρ` contributes to `H` only if changing its answer makes the fold accept
and select that address. The original address contributes at most one.
For a stage with raw query bound `Q_j` and acceptance probability `a_j`,
Lean gives `H_j ≤ min(Q_j + 1, a_j · q^12)`. The 12 lanes are one oracle
answer. A cover of all accepted `ρ` addresses also bounds `H_j` by its
size. With a starting allowance of `2^127` queries, cutoff `2^138`, and
the nested replay clock, the whole-bit floors of the log of the ceilings
are 127, 265, 403, 541, 679, then 767 at every later stage. These use
`a_j ≤ 1`. Only the first ceiling puts the cutoff term below one half.
[Stage bound](../formal/nightstream-fprime/NightstreamFPrime/Lifecycle/BoundedDepth/RandomOracle/LightReverseClock.lean) · [Four-size check](../formal/nightstream-fprime/tests/ReverseWorkBudget.lean)

For memory, keep the sampler, its coins and all other oracle answers
fixed. At each distinct raw query address, let `r` count the different
unbalanced record lists that can close there as the answer varies.
Let `M` be the expected sum of `r(r−1)` over those addresses on the
first run. With `β = 2m/q²`, the two-run disagreement probability
satisfies `P ≤ Mβ²`. Each ordered pair of different lists must pass two
fixed-record root tests. If each address admits at most one list then
`P = 0`. With at most two, `P ≤ 2Qηβ²`. Equal checkpoint digests alone
give no proved one-list or two-list cap for the public sampler.
Without a class cap, `P` is also at most `1−1/q⁴` times the probability
that the first run queried its selected address and an unbalanced segment
closed there. An equal replacement answer cannot cause disagreement.
[Same-sampler proof](../formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/EtaRetryFinder.lean)

At the allowed split `Qη = Qfold = 2^127`, the table uses the shipped
quadratic memory test. Its fixed-record term is `(Qη+1)β` even if the
retry term vanishes. The last column gives the whole-bit floor of
`−log₂(2Qηβ²)` under the two-list hypothesis. Even this allocation for
`P` fails the sufficient retry test `Qη·P_bound < 1/4`.

| WASM size | Scheduled stages | Floor of fixed-record term | Conditional disagreement bits |
|---|---:|---:|---:|
| Micro | 30 | 8,704 | 99 |
| Small | 24 | 10,496 | 99 |
| Medium | 24 | 20,864 | 97 |
| Large | 24 | 41,728 | 95 |

One term also survives a change to the fingerprint or the fold field.
The existing kernel finder contributes `(3Qfold+61)/R` at replay cutoff
`R`. With the rank-18 modeled price of 140 whole bits, charging only
`Qfold` work per run adds `R·Qfold/2^140`. Lean proves this optimistic
sum exceeds `2^57` for every positive cutoff. These are upper-bound terms
in a reduction. They do not give the probability of a forgery.
[Lean arithmetic](../formal/nightstream-fprime/tests/WasmClassicalBudget.lean) · [Rust arithmetic](../crates/neo-params/tests/piccs_test_error_lean_parity.rs)

**Public reverse extraction.** The light reverse program starts from a memory
statement and a terminal proof. It records every selected fold and every
fallback. Projecting this program to its fold or memory queries gives the
same history for each pair of tables. A rejected base fold skips its
retries without changing the returned answer. The classical experiment
uses a new independent row of retry tables at each depth and reuses the
earlier rows when it replays a prefix. Its loss includes a separate event
for a failed extraction from a fold that F′ accepts and the light oracle
rejects. The memory bound likewise retains the event that the extracted
run passes the deployed test and fails the sampled challenge test. The restored result and outer coins are drawn
first. Conditional on them, the same independently drawn memory table,
primary light table and retry rows feed both bounds. A disagreement between
the restored output and the computed seed remains a separate term. The
fold loss counts at most 29 or 23 active stages. The program still pays
for the full history at 30 or 24 stages.
[Restored experiment](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/RandomizedFinal.lean) · [Public history](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicReverseProgram.lean) · [Fold events](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicReverseExperiment.lean) · [Memory events](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/ReverseMemorySampler.lean)

The full mixed-program work calculation charges the seed once. At each
depth it adds the verifier's 34 cached reads when a target exists, then
prices the retried prefix at the actual replacement. Acceptance and prefix
cost can depend on the same answer. The finite-table expectation therefore
contains their joint moment. Multiplying their separate means can give a
different price. The memory retry replaces the challenge selected on the
first run. Its second run therefore uses a reweighted challenge table.
Count one independent replacement, and count each address shared by both
runs once when pricing fresh draws. In the finite Rust example the eight
pairs cost 49 raw reads. Pricing the second table as independently uniform
would give 48. With a hard limit of `n` raw reads across both runs and
the replacement, the finder returns both samples exactly when their
total cost fits. A disagreement either exposes a transcript collision
in the returned samples or exceeds the limit. If the weighted mean
cost is `W`, the timeout probability is at most `W/(n+1)`. The cost
of reconstructing and hashing the input lists, private prover
computation and the final opening extractor still need work bounds.
[Mixed-program work](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicReverseWork.lean) · [Two-run memory work](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicMemoryWork.lean) · [Shared read limit](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/MemoryReadLimit.lean) · [Rust expectation check](../crates/neo-wasm/tests/wasm_sizes_lean.rs)

For the *same* selected attempt to pass the public and random-oracle
checks, its carried point must match 28 quadratic sumcheck challenges.
With at most `Q` light queries the joint probability is at most
`binom(Q+28,28)/q^56`. It is below `2^-97` at `Q ≤ 2^128` and below
`2^-125` at `Q ≤ 2^127`. These numbers measure the probability of
agreement needed by this replay argument. Each nested invocation must
satisfy the stated query cap for the numerical bound to apply. A
different-transcript simulator can preserve the two inputs. If it must
also keep the folded commitment and public projection of a fixed
accepted target with a nonzero fresh image, it must reproduce the target's
ring challenge. Even with different transcripts, its chance of doing so
at `Q ≤ 2^128` is below `2^-20`.
[Lean bounds](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicFoldOracle.lean) · [Rust integer checks](../crates/neo-params/tests/piccs_test_error_lean_parity.rs)

Given the earlier fresh witness, subtract its challenge-weighted matrix
from the current folded witness. Check the supplied matrix against the
fresh CCS statement and the recovered running evaluations at the old
point. The checks cover 29 earlier folds for Micro and 23 for the other
sizes at their caps. At the oldest fold, the full default input claim
and an invertible challenge allow the checker to derive the fresh matrix
from the output. It must still check the signed norm and CCS rows.
This reduces the maximum supplied matrices to 28 or 22 when those
conditions hold. The compressed Rust proof opens the terminal witness
and its evaluations. A bounded extractor for malicious provers still has
to obtain the required earlier data. A small reachable-address count
and a small memory record-class moment for the same sampler also remain
unproved.
[Straight-line checks](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicFoldOracle.lean) · [Oldest fold](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/LightBaseRecovery.lean) · [Terminal Rust proof](../crates/nightstream/src/lifecycle/bounded_depth/compression.rs)

A second accepted light fold with the same running and fresh inputs and
a different ring challenge gives another route to the two witnesses. If
the output witnesses are `Z₁` and `Z₂`, compute the fresh matrix as
`(ρ₁−ρ₂)⁻¹·(Z₁−Z₂)`. Subtract its weighted value from the first output.
Both commitment and public-input equations then follow. Check the fresh
matrix's signed norm, its CCS rows and the recovered running evaluations
at the old point. Producing that second accepted fold for a malicious
prover at bounded cost remains open. The Rust component test constructs
both outputs with the original source matrices. On independent stage tables,
a simulator with query cap `Q_j` costs at most `Q_j + 1` light queries
per stage. If their sum is at most `2^128`, the repeated-challenge term
for the whole history is below `2^-20`. The separate probability that
the simulator fails to supply a valid second fold remains in the bound.
[Two-fold reconstruction](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicFoldOracle.lean) · [Serial query and loss bounds](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/PublicPairHistory.lean) · [Rust component test](../crates/neo-reductions/tests/rlc_dec_k_gt1.rs)

The final-challenge extractor keeps the deployed transcript through its
first read at the selected ring challenge. It resumes the prover from that
point on each replacement word and checks the second output and the two
recovered witnesses. For a fixed prover state, let `m` be the fraction of
replacement words that fail these checks. With independent words, all
`k` trials fail with probability exactly `m^k`. Average this quantity over
the states that the walk reaches. A prover that only returns the accepted
fold has `m = 1` when the fresh commitment or public input is nonzero.
Even a prover that reads the challenge can fail on every word if it
preserves both public images of the output witness.
[Second-fold extractor](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/SecondFold.lean) · [Pinned claim](../SPEC.md)

For a prover capped at `Q` reads, let `L` be the number of reads before the
saved challenge. One stage costs at most `Q + L + 34 + k·(1 + Q − L)`
reads. This includes the initial run, a second pass to find the saved
position, the verifier cache and one replacement per trial. If at least
half the words work at every active stage, six trials bound the sum of the
fold misses by `29/64` for Micro and `23/64` for the other sizes.
Five trials do not give a bound below one half by this calculation.
The half-hit premise is open on adversarial stages. The read count excludes
the prover's local work, algebraic checks, memory retries and Akita. The
restored final prover must also supply the stage program that returns the
target with its folded witness. An accepted proof alone supplies no such
program.
[Four-size arithmetic](../formal/nightstream-fprime/tests/WasmClassicalBudget.lean) · [RLC response test](../crates/neo-reductions/tests/rlc_dec_k_gt1.rs)

For an accepted fold with no valid predecessors, every extraction fails. In
the uniform-oracle experiment this removes the hit-rate penalty at that
stage. Let `Q_j` bound all source reads to reach stage `j`. Run the existing
Ajtai binding solver on `R` independent tapes, with up to `B` executions of
the stage program per tape. If one solver finds a kernel with chance `s`,
all miss with chance `(1−s)^R`. The first-bad-fold bound replaces the kernel
term by `(3Q_j+61)/B + 1/(R+1)`. It keeps the light polynomial-test and
state-collision terms. It also keeps the chance of a first invalid fold
accepted only by the deployed verifier. There is no bound for that event in
the shipped soundness argument. For a stage that admits valid predecessors,
finite failed retries still cost the reachable-address term divided by the
retry count. An efficient reduction must also pay for earlier misses of
this kind.
[First-fold probability and work](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/FirstBadChance.lean)

At the allowed split `Q_0 = 2^127`, the previous uniform quadratic bound gives
`574(Q_0+1)/q² > 287` at the root. The current upper bound is already
vacuous there. With six retries at earlier stages, the last active stage
has a query ceiling with floor log₂ of 205 for Micro and 188 for the other
sizes. For `D` active stages write `S = Σ Q_j`. To put the sum of the two
new allowances alone below one half, uniform clocks require
`B > 2(3S+61D)` and `R ≥ 2D`. The resulting scheduled fold-read ceiling
`(1+RB)S` is at least `2^420` for Micro and `2^386` for the other sizes.
These are limits of this certificate. The separate two-run memory check
charges both full histories, the two selected memory reads, one replacement
and both chains. Its ceiling has floor log₂ of 212 or 195. For a stage
with full source work ceiling `W_j`, solver verification work `V_j` per
step and setup and final kernel checks `U_j` per search, the charged
ceiling is `W_j + R(U_j + B(W_j + V_j))`. Those local costs still need
concrete prices. Hash-finder work and Akita also consume work. The
failure already follows from fold reads alone.
[Lean ledger](../formal/nightstream-fprime/tests/WasmClassicalBudget.lean) · [Rust ledger](../crates/neo-params/tests/piccs_test_error_lean_parity.rs)

With one Poseidon2 transcript, the prover and recursive verifier agree on
every selected light fold. An unchanged challenge address has zero chance
of giving a distinct ρ, even after six replays. The first-invalid-fold
bound charges a binding output and the excess probability of a finite
audit on fixed Poseidon2 over a uniform light oracle. Only that audit can
change a challenge answer. Its source reads include reaching each stage,
up to six probes at that stage, and every capped binding search. The
two-run memory charge includes both chains. Counting only six audit
probes per stage and memory, the read ceiling has floor log₂ 212 for
Micro and 195 for Small, Medium and Large. Any uniform search clocks
that put the two binding cutoff terms together below one half have a
scheduled read ceiling of at least 2^420 or 2^386, respectively, before
local work. The uniform light-table bound charges up to 326 per distinct prover
address and 574 for final verifier selections, all divided by q². The bound
at the allowed root split exceeds 163. A particular program can have a lower
price. To keep this test alone below one half across all live stages, equal
stage caps can reach floor log₂ 113 for Micro and 114 for the other sizes.
The tests check the exact integer cutoff and the next integer.
[Shared history and audit work](../formal/nightstream-fprime/NightstreamFPrime/Export/BoundedDepth/SharedTranscript.lean)

Akita's late-opening
composition compares event probabilities. Its matrix price uses an
expected-work extractor. Instantiating that extractor as a subroutine of a
hard-capped stage needs a clock or a proved tail bound with its loss.
Concrete Poseidon2 and Keccak transfers, fixed-setup extraction, the
work-to-advantage laws for the actual matrices, and joint composition also
remain open. The deployed verifier enforces the 109-bit memory gate.
[Security model](../formal/nightstream-fprime/SECURITY_MODEL.md) · [Akita composition](../formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita.lean) · [Deployed verifier](../SPEC.md)

For a quantum claim, bound each of these operations in one experiment:

1. Transfer the actual Poseidon2 hash and additive duplex, the Keccak duplex
   and SHAKE expansion to their ideal oracles under superposition queries.
   Account for the concrete framing, capacity, domain separation and grinding.
2. Extract Akita openings for the pinned setup with the filtered coordinates
   and terminal decoder. Account for quantum queries to the digest oracle,
   including guesses at the verifier's digest positions.
3. Prove fold knowledge extraction and recursive history extraction against a
   quantum prover. The classical extractors replay the prover's random tape.
   Give replacement extractors, their cost and their success probabilities.
4. Bind the two memory challenges to the same committed tuples against
   adaptive queries and retries. Compose the memory and ideal-final
   arguments with the real PCS and the actual verifier acceptance event.
   Price all resulting Ajtai and Akita Module-SIS instances at the
   extractor's quantum work, norms and success probability.

The public memory claim includes digest collisions. If the reduction needs arbitrary collision
resistance against quantum queries, a 256-bit ideal digest offers about
85 bits of generic collision-query work. For 120 bits by that route, the
output alone needs about 360 bits, or six field lanes. A reduction to a
narrower event could change that requirement. [Quantum collision bound](https://arxiv.org/abs/quant-ph/9705002) · [Security model](../formal/nightstream-fprime/SECURITY_MODEL.md)
