# DR-041: A hash certificate at each refresh for long two-slot runs

Status: **Proposed**, 2026-12-23, pending cryptographic review. Nothing here is implemented or proved in Lean. The owner chose this route on 2026-12-23 ("lets go full D") and fixed the refresh at K = 9 balanced ternary children ("9 bits"). The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1). It changes no Lean, no Rust and no vector. An independent review the same day found errors in the first draft. This text has them corrected, and the last section lists them.

The record marks where each claim comes from. "Read" means the cited paper or file says it, at the section given. "Computed" means `paper/checks/refresh_certificate_costs.py` prints or asserts it. "Derived" means this record argues it and nothing checks it. "Guess" means an estimate with no derivation.

## Summary

The route was posed as a certificate that opens the refreshed accumulator, its K = 9 children, through a hash. That certificate does not give the goal. The certificate that does give it commits something else: the step witnesses that were folded into the slot since its last refresh, as field values. It proves the step circuits on those values directly.

Two variants use that certificate, and neither gives a constant-size proof with a proved statement.

- **Variant L is not succinct.** It carries every certificate to the final verifier. The final proof grows by about 4.8 kB a step at 120 bits a certificate, and by 5.3 kB a step at the parameters that hold 120 bits over a run of 2^20 folds (computed). v1's step proof is 5,952 bytes (read, `vectors/params/v1.json`, `/sizes/proof_bytes`), and the next step's circuit absorbs it. L's bytes stay in the final proof. A run of 2^20 folds carries 5.56 GB of openings (computed). The final verifier checks every certificate, so its work is linear in the run. It also runs a decider on two accumulated witnesses of 4 MiB and 16 MiB (computed).
- **L's theorem uses nothing from the lattice fold.** L is in effect a hash-based batch proof of the run's steps, carried beside the lattice IVC. Its statement is proved in the ideal-permutation model, given the assumptions of the security argument.
- **Variant R is constant-size and its theorem ends in a transfer that cannot be proved.** It verifies the certificate inside the refresh circuit. Section 8 states the transfer.

| | |
|---|---|
| Committed at a refresh | The 65 step witnesses folded into the slot since its previous refresh, each a vector of field columns, Reed-Solomon encoded and interleaved in one Merkle tree |
| Checked | One step of hash-based accumulation (WARP, ePrint 2025/753) of those 65 instances into a hash accumulator that the slot carries |
| Extractor | Straight-line, from the permutation queries. Its cost for one certificate is quadratic in the number of queries (read, ePrint 2025/753, equation (18)) |
| Security over a run | A certificate at 120 bits leaves about 106 bits over 2^20 folds and 96 over 2^30 after the union over certificates. Holding 120 bits needs 147 and 158 queries a certificate in place of 132 (computed) |
| L, outside the circuit | 309,408 bytes a certificate at 132 queries, 344,568 at 147 (computed). The proof is linear in the run |
| R, in the refresh circuit | About 5,318 Poseidon2 calls, 797,700 columns, at 120 bits a certificate with proved coding bounds. The circuit grows from 285,568 to about 1.17 million columns and both step circuits need a key of 2^20 ring elements (computed) |
| K | 9. The certificate does not touch the children, so K does not enter its cost |

## Problem

- **The long-run theorem rests on an assumption that the known proof contradicts in spirit.** `knowledgeSound_of_additive_fold` takes `two_slot_additive_fold_knowledge`: every fold has an extractor that costs its prover plus a fixed overhead. The only known extractor of a fold rewinds its prover (`TwoAccumulator.refresh_tree_extract`, `TwoAccumulator.chain_extract`), and a rewinding extractor is not additive (read, ePrint 2012/095, Remark 6.3).
- **Rewinding multiplies, and from a large base.** The extraction of one fold is special soundness on a tree. One step's tree has `2^38 * 3 * 9^25` leaves, about 2^118.83 (read, `SPEC.md`, `/knowledge_errors/step_tree_size`, for v1's step. `LightTree` in `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotFoldKnowledge.lean` has the same arities, and `RefreshTree` has more). A tree of a run has such a tree below each leaf of the fold before it, so the leaf counts multiply (derived). Two folds need 2^237.7 accepting transcripts, and the 65 folds between two cuts need 2^7,724 (computed). The first draft said 2^65. That counted two values of the last fold challenge at each fold, which is not the tree the extraction theorems take.
- **An extractor can only read what the verifier forces the prover to hash.** A fold puts the commitment `A z` into the transcript, not `z`. Nothing in a query log gives `z` back from `A z` (derived).

## What others do

- **Straight-line extraction makes recursion additive.** A proof-carrying-data scheme built from an argument with a straight-line extractor has the argument's error, and its extraction time is the number of nodes times one extraction (read, ePrint 2023/1646, Theorem 1). This holds for a relativized argument, one that proves statements about its own oracle.
- **No such argument exists for a random oracle.** Relativized succinct arguments in the random-oracle model do not exist (read, ePrint 2024/728, abstract and Section 1.1). Valiant's first construction used a model in which the hash is sometimes an oracle and sometimes a circuit, and the standard model does not suffice under mild conditions (read, ePrint 2022/542, abstract).
- **What deployed recursive hash systems rely on.** Idealize the scheme as one whose proofs carry their oracle traces in the clear, which the verifier checks against the oracle. That scheme is not succinct, has a proof, and is conjectured to capture the deployed one (read, ePrint 2023/1646, Sections 1.1.2 and 6.3, Construction 6.8).
- **Hash-based accumulation.** WARP accumulates instances of polynomial equation systems, which include CCS, with a Merkle tree over any linear code. Its accumulation verifier opens `(1 + l2) t` Merkle paths for `l2` old accumulators, its decider is linear, its extractor is straight-line by erasure correction, and depth is unbounded (read, ePrint 2025/753, Theorems 1, 9.1 and 10.3, Table 1). Its theorem is in a model with two independent oracles: a random function for the Merkle tree and an ideal permutation for the duplex sponge of ePrint 2025/536 (read, ePrint 2025/753, Section 10.2).
- **A model instead of a mechanism.** In the open-and-sign random-oracle model a query carries the opening of each commitment and the oracle signs its answer. HyperNova then has a straight-line extractor for polynomial depth with no change to the protocol (read, ePrint 2025/1663, abstract and Section 1.1). The price is a model that is harder to instantiate. The certificate below makes the prover hash for real what that model assumes.

## Decision

### 1. What is committed

A fresh instance of a step circuit is a CCS over `F_q` with a public input `x` and an assignment `v` of field values to its columns (`SPEC.md`, section 2.1). Call the fresh instances folded into slot s since its previous refresh, with the one folded at this refresh, the slot's **pending set**. It has 65 members at a cap of 64, all of one circuit kind, since a slot folds one kind.

At a refresh of slot s the prover commits the pending set:

1. Pad each assignment `v_i` to `k` columns, the next power of two above the circuit's columns. That is `2^17` for the light kind.
2. Encode each with a Reed-Solomon code `C` over `F_q` of rate 1/16, on `n = 16 k` points of a geometric progression. The field has no large power-of-two subgroup: `q - 1 = 2^2 * 11 * 137 * 547 * 5594472617641` (computed). So the code cannot be folded as FRI folds it, and encoding goes by Bluestein's method (derived).
3. Build one Merkle tree with `n` leaves. Leaf `j` is the sponge hash of the 65 symbols at position `j`, 6 permutation calls. A node hashes three children of 4 elements each, one call at rate 12 (computed). The sponge is DR-008's duplex under two new tags, one for leaves and one for nodes.

The size of the committed object depends on the variant, because R enlarges the refresh circuit (computed).

| Pending set of | Columns | Codewords | Size |
|---|---:|---|---:|
| The light slot, L and R | 118,864, padded to 2^17 | 65 of 2^21 symbols | 1.02 GiB |
| The refresh slot, L | 285,568, padded to 2^19 | 65 of 2^23 | 4.06 GiB |
| The refresh slot, R at the Johnson row of section 5 | about 770,000, padded to 2^20 | 65 of 2^24 | 8.12 GiB |
| The refresh slot, R at 120 bits with proved bounds | about 1,173,000, padded to 2^21 | 65 of 2^25 | 16.25 GiB |

The first draft gave 8.12 GiB for the refresh slot. That is the size at 2^20 columns, which is neither L's circuit nor R's at proved bounds. The light slot is refreshed at fold 65 and then every 66 or 67 folds. The refresh slot is refreshed at fold 4,290 and then every 4,225 (computed from `Schedule.advance` in `formal/ProtogaLattice/Spec/Folding/TwoSlot/Schedule.lean`).

The children are not committed by hash. Section 4 says why.

### 2. How the commitment is bound

It is not bound to the Ajtai commitment. The certificate proves the CCS on the hashed assignments directly.

Each slot carries a **hash accumulator** beside its lattice accumulator: a Merkle root of one codeword over the challenge field, an evaluation claim on it, and a claim of the folded equation system, as WARP's accumulation relation (read, ePrint 2025/753, Definition 5.7 and Construction 10.4). The slot digest absorbs it.

The certificate is one WARP accumulation step with `l1 = 65` fresh instances and `l2 = 1` old accumulator. The verifier reads the 65 public inputs, the new root and the old accumulator, runs the two sum-checks of Construction 9.4, and opens `t` leaves of the new tree and `t` leaves of the old accumulator's tree. It does not read the CCS matrices. The decider reads them once, at the end of the run, on the accumulated witness.

- **Padding to powers of two.** Theorem 9.1 takes `l`, `n`, the number of rows and `1 + s + t` as powers of two, where `s` counts out-of-domain samples. Remark 9.3 lifts this with dummy claims (read, ePrint 2025/753, Theorem 9.1 and Remark 9.3). The 66 instances pad to 128. The field bound of section 5 uses 128.
- **Two fields.** The witnesses and their codewords are over `F_q`. The challenges, and each hash accumulator's codeword, are over an extension. This split rests on Appendix D of ePrint 2025/753. Appendix D is a sketch. It proves one lemma on list sizes (Lemma D.3), describes how to adapt Constructions 5.10, 9.4 and 10.4, and says the soundness analysis is identical. It states no theorem for the adapted scheme (read). That theorem is an open item below.

The 65 public inputs reach the refresh circuit through a **pending digest**: each step absorbs the previous instance's public input into a running hash that the state hash binds, one more permutation call a step (derived).

An extractor gets the exact assignments, not close ones. The Merkle tree fixes a word within the unique decoding radius of one codeword, and erasure correction returns that codeword's message (read, ePrint 2025/753, Section 2.7).

### 3. The extractor

It is WARP's. For each certificate it runs three extractors in turn: one for the duplex sponge, which rebuilds the prover's moves from the query trace, one for the Merkle trees, and one that corrects erasures in each of the 65 columns (read, ePrint 2025/753, proof of Theorem 10.3). From each assignment it reads the step's state and application witness. `backTrack_after` is the library's form of the sponge step for one sponge.

Theorem 10.3 bounds the extraction time of one accumulation (read, equation (18)). With `t_FS` queries to the sponge, `t_MT` queries to the tree oracle, `l1 = 65`, `l2 = 1` and `l = l1 + l2`:

    et_ACC <= O(l1 * dec_C + l * ecor_C)                                          field operations
            + O(3 * t_FS * t_MT * n * (l1 * log|F| + sigma_MT))                   bit operations
            + O(t_FS^2 * log t_FS * ((r + c^2) * log|Sigma| + l1 * n_x + l2 * n_acc))  bit operations

`dec_C` and `ecor_C` are the code's decoding and erasure-correction times, `sigma_MT` the digest length, `r` and `c` the sponge's rate and capacity over the alphabet `Sigma`, and `n_x` and `n_acc` the sizes of a public input and an accumulator. The second and third terms are quadratic in the adversary's queries. The first draft claimed one index of all queries at `O(Q log Q)`. No cited theorem gives that.

The schedule gives at most `n / 66 + n / 4,225 + 2` certificates for a run of n folds, the last two at the end of the run. A run of 2^20 folds has 15,883 light-slot and 248 refresh-slot certificates (computed). The cost of extraction over a run is

    T(n) <= (n / 66 + n / 4,225 + 2) * et_ACC

It adds over the run. It depends on the prover through its query count and not through its running time (derived, in the shape of ePrint 2023/1646, Theorem 1).

One accumulation has straight-line knowledge error at most `(t_FS + log l + log n + 4) / 2^lambda` plus a Merkle term `O(t_MT^2 / 2^sigma_MT)` and a sponge term `O(t_FS^2 / |Sigma|^c)` (read, ePrint 2025/753, equation (17)). At capacity 4 the last two are `O(Q^2 / q^4)`, and `capCollision_le` is the library's capacity bound.

**The union over certificates costs bits.** This record takes the union bound, the number of certificates times that error. A certificate at `lambda = 120` then leaves about 106.0 bits over 2^20 folds and 96.0 over 2^30 (computed). To hold 120 bits under the union, take `lambda = 134` and `t = 147` for 2^20 folds, or `lambda = 144` and `t = 158` for 2^30 (computed). A direct round-by-round count over the whole run may give one term in place of the union (guess, from ePrint 2023/1646, Theorem 1).

### 4. The interval

The certificate covers the whole pending set and not the refreshed accumulator.

- **Opening only the accumulator leaves the light folds to rewinding.** The children give an opening of the slot at depth 64. The 64 fresh witnesses folded before it, and the one folded at the previous refresh, are still behind 65 folds. By the count under Problem, their extraction takes a tree of about 2^7,724 transcripts for each interval (computed). No cap makes this affordable. At a cap of 8 an interval has 9 folds and its tree has 2^1,069 leaves (computed).
- **The accumulator does not contain the fresh witnesses.** A slot at depth 64 holds coefficients within 9,841, under 14 bits each. Sixty-five ternary witnesses on the same lanes hold 65 digits each (derived). So they must be hashed themselves.
- **They are hashed late, in one tree.** A commitment made at each step would need its own `t` openings at the refresh, 64 trees where one suffices (derived).
- **A late commitment cannot use the folds' sum-checks.** Those drew their points before the tree existed. So the certificate proves the CCS again on the hashed assignments. Once it does, it needs nothing from the lattice side.

### 5. Cost in the refresh circuit, variant R

One Poseidon2 call costs 150 columns. A column takes 41 lanes, so a key of 2^19 ring elements holds 818,400 columns and leaves 3,552 calls beside today's refresh circuit (computed). The verifier opens two trees, 39 calls a query at 16 ternary levels.

| Coding bound | Bits a certificate | Queries t | Calls | Columns added | Refresh circuit | Column exponent | Key |
|---|---:|---:|---:|---:|---:|---:|---|
| Unique decoding, rate 1/16 | 120 | 132 | 5,318 | 797,700 | about 1,173,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/16 | 100 | 110 | 4,460 | 669,000 | about 1,045,000 | 20 | 2^20 elements |
| Unique decoding, rate 1/4 | 120 | 177 | 6,719 | 1,007,850 | about 1,383,000 | 21 | 2^20 elements |
| Johnson radius, rate 1/16 | 120 | 63 | 2,627 | 394,050 | about 770,000 | 20 | 2^19 elements |
| Unique decoding, rate 1/16, 120 bits over 2^20 folds | 134 | 147 | 5,903 | 885,450 | about 1,261,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/16, 120 bits over 2^30 folds | 144 | 158 | 6,332 | 949,800 | about 1,325,000 | 21 | 2^20 elements |

All six rows are computed from two inputs that are guesses. The rate 1/4 row was 6,365 calls in the first draft, priced on a tree one level too short for its own circuit.

- **The two guesses.** They are the transcript's 170 calls and the 90,000 columns of field arithmetic. Theorem 9.1's proof length and Theorem 10.3's operation count bound both, the second only up to the constant of an `O()`. For the first row the transcript is between 94 and 246 calls, and the arithmetic between 63,556 and 122,976 columns at constant 1 and 4 columns a product in the extension (computed from guessed inputs: 12 elements a public input, and 66 or 128 instances). The script prints the range for each row.
- **The Johnson row's margin is smaller than that uncertainty.** The row is 48,782 columns under the limit of 818,400, about 6%. With the high transcript count it fits only while the arithmetic stays under 134,882 columns, 1.5 times the guess and 2.0 times the high count at constant 1 (computed). The constant is unknown, and an application block is not counted. Do not read this row as a result that R fits today's key.
- **The Johnson row needs a conjecture.** It needs mutual correlated agreement of Reed-Solomon codes up to the Johnson radius. WARP states it as a conjecture (read, ePrint 2025/753, Section 2.9). ePrint 2025/2110 outlines a proof (abstract only read). The agreement up to capacity is false (read, ePrint 2025/2046, abstract), so no row uses it.
- **It fits 2^25 rows.** It does not fit today's key at proved bounds. The refresh circuit quadruples and the key doubles to 2^20 ring elements.
- **Every light step runs at the larger size.** Both circuits share one CCS layout at one size (read, DR-020, section 1). So in R every step, light or refresh, commits against the key of 2^20 ring elements and runs its sum-checks over one more variable. The cost is paid at each of the 65 light steps of an interval and not once at the refresh.
- **Module-SIS under the doubled key.** At rank 17 and the refresh node's norm 18,465,792, doubling the key from 2^19 to 2^20 ring elements lowers the project's estimate from 149.50 to 143.96 bits in ADPS16's classical model, from 135.68 to 130.65 in its quantum model, and from 175.73 to 170.42 in the default model (computed with `sis_l2` of `paper/checks/msis_cost.py`). That is about 5.5 bits lost. All three stay above 120.
- **The challenge field must grow for 120 bits.** WARP needs `|F| >= 2^lambda * l * n / 2` in the unique decoding regime (read, ePrint 2025/753, equation (12)). With `l = 128` and `n = 2^25`, `E = F_q^2` gives at most 97 bits and a degree-4 extension 225 (computed). The certificate draws its challenges from a degree-4 extension. The fold's own challenges stay in `E`.
- **The final proof.** The decider needs each slot's accumulated witness over the degree-4 extension: 4 MiB for the light slot, and for the refresh slot 16 MiB in L, 32 MiB in R at the Johnson row and 64 MiB in R at proved bounds (computed). It re-encodes them and rebuilds two trees.
- **The light circuit** gains one call for the pending digest.

### 6. Prover time, an estimate

These figures are single-thread estimates scaled from a micro-benchmark. They are not measurements of an implementation of the certificate, and no such implementation exists.

The benchmark is a C program that is not in this repository. It timed a permutation of Poseidon2's shape over `q`, with random constants, at 2.0 microseconds a call, and a radix-2 transform of 2^22 points over a 62-bit prime at 0.088 s. Three runs on an Apple M5 Max gave 1.983 to 1.990 microseconds and 0.086 to 0.092 s, at a load average of 5 on 18 cores. The encoding model is a guess: six transforms of `2 n` points a codeword, for a Bluestein convolution over three 62-bit primes. The estimate leaves out WARP's sum-check prover, the reduction of the convolution back to `F_q`, and memory effects at the larger sizes.

The prover builds two trees at a certificate: one over the 65 fresh codewords and one over the new accumulator's codeword. The first draft counted only the first.

| Certificate of | Calls, fresh tree | Calls, new accumulator's tree | Hashing | Encoding | Together |
|---|---:|---:|---:|---:|---:|
| The light slot, L and R | 13,631,488 | 3,145,728 | 34 s | 34 s | 68 s |
| The refresh slot, L | 54,525,952 | 12,582,912 | 134 s | 150 s | 284 s |
| The refresh slot, R at the Johnson row | 109,051,904 | 25,165,824 | 268 s | 312 s | 580 s |
| The refresh slot, R at proved bounds | 218,103,808 | 50,331,648 | 537 s | 649 s | 1,186 s |

The call counts are computed. The times are computed from the two timings and the guessed encoding model. A light-slot certificate comes once in 66 folds, about 1.0 s a fold on one thread. Hashing leaves and encoding codewords are independent across leaves and codewords, so threads should divide both (derived). In L the final verifier of a run of 2^20 folds makes about 86 million calls on the certificates and 16 million in the decider's trees, about 200 s of hashing on one thread by the same timing.

### 7. Variants

| | Commits by hash | In the circuit | Extractor for n folds | Proves | Verdict |
|---|---|---|---|---|---|
| A | The 9 children, hashed whole by the circuit | 629,146 calls, 94 million columns (computed) | Rewinding, a tree of 2^7,724 transcripts an interval | An exact opening of each refreshed accumulator | Does not fit, and does not cover the light folds |
| O | The 9 children in a code, opened at the sum-check point | About the same as R | The same rewinding | The same opening | Misses the goal |
| B | Every Ajtai witness of the interval, 73 vectors of ternary digits | Not specified | Additive | Openings of every commitment. The CCS then follows from the folds by a forking reduction to Module-SIS, with a square-root loss (derived) | Not chosen, for the two reasons below |
| R | The 65 step assignments as field columns | 5,318 calls, 797,700 columns at 120 bits a certificate | Additive, `T(n)` above | The CCS of every step, in the ideal model, with the transfer of section 8 assumed | Constant-size proof, unprovable last step |
| L | The same | 1 or 2 calls a step. The accumulation proofs go to the final verifier | Additive, `T(n)` above | The same, with no transfer assumed | Proved statement, proof linear in the run |

**Variant B's cost was inflated.** The first draft priced each ternary coefficient at 8 bytes and got 36.5 GiB at rate 1/2. A field element packs 40 balanced ternary digits, since `3^40 < q`. The 2.45 billion digits are 61.2 million field elements, and the codeword is 0.91 GiB at rate 1/2 or 7.30 GiB at rate 1/16 (computed). Size does not rule B out. Two things do. Its theorem keeps a forking reduction and that reduction's loss. And nothing here specifies how a certificate would bind the hashed digits to the Ajtai commitment `A z`, which is a linear check against a key of 17 by 2^19 ring elements.

**The choice, as it stands.**

- L gives a statement that is proved in the ideal-permutation model, under the assumptions below, with a proof that is linear in the run. It fits today's circuits and key.
- R gives a constant-size proof. Its theorem ends in a transfer that cannot be proved.
- Neither gives a constant-size proof with a proved statement, and this record knows no variant that does.

L and R share the certificate, the extractor and the argument below. If the owner accepts a proof that grows with the run, build L and prove its theorem. If the proof must stay constant-size, R is the only candidate here, and the decision is whether to accept its transfer. The first draft recommended L first and R as the target without stating this.

## Security argument

**Assumptions, all of them.**

1. **Ideal permutation.** Poseidon2 is a uniform permutation of `F_q^16`, queried forwards and backwards, with at most Q queries (TRUST's existing assumption for the sponge).
2. **Coding bound.** Mutual correlated agreement of the Reed-Solomon code within the unique decoding radius, with error `n / |F|`. This is a theorem (read as cited in ePrint 2025/753, Section 2.9, from ePrint 2020/654; not read at the source).
3. **WARP's analysis.** Round-by-round knowledge soundness of its two reductions, and its compilation with Merkle trees and the duplex sponge (ePrint 2025/753, Theorems 5.8, 9.1 and 10.3). Read in statement, not checked in proof. It is a 2025 preprint. The variant with witnesses over `F_q` and challenges over an extension has no theorem statement (Appendix D, see section 2).
4. **One permutation for two oracles.** WARP's theorem samples two independent oracles, a random function for the Merkle tree and a permutation for the transcript. Its footnote 11 says that domain separation should separate them when one oracle implements both, and gives no theorem (read, ePrint 2025/753, Section 10.2). Here both are DR-008's sponge on one permutation under different tags. No cited theorem covers that sharing.
   - **What the library has.** `card_capCollision_le` and `capCollision_le` (`Proofs/Transcript/Duplex/Capacity.lean`) bound one event for one uniform permutation of `R × C`: a computation of at most Q forward or backward queries draws a fresh answer whose capacity is already known. Known capacities are those of earlier inputs and outputs, the one the query names, and a finite set of roots, which are the tags. The share is at most `(Q^2 + #roots * Q) / (|C| - 1)` when `Q <= |R|`. This is the bad event of ePrint 2025/536, Lemma 5.8.
   - **What it does not have.** No lemma says that the sponge under the leaf and node tags behaves as WARP's random function, that a Merkle tree built from it has WARP's extraction error, or that the tree's sponge and the transcript's sponge on one permutation can stand for two independent oracles in the reduction of Theorem 10.3. The loss of `O(Q^2 / q^4)` is derived here and not proved.
5. **Collision resistance of the state hash as a function.** The pending digest and the state hash are computed by the circuits, so the argument cannot treat them as an oracle. Two inputs with one hash count as a valid extraction, as in the present theorems.
6. **For R only: the transfer.** Section 8.

No assumption concerns Module-SIS, and none asserts an extractor.

**Statement for L (derived).** Fix both step circuits and the application. Over a uniform permutation and the prover's coins, the probability that the final verifier accepts a claim of n folds and the extractor's output is neither the witnesses of a valid run nor two inputs with one state hash is at most the number of certificates times the error of section 3. At `lambda = 120` that product is about `Q / 2^106` for 2^20 folds.

**Sketch.** The decider accepts each slot's last hash accumulator. Walk each slot's accumulations backwards. At each, WARP's straight-line extractor returns 65 assignments that satisfy the CCS at their public inputs and an old accumulator that the decider would accept, or the bad event of its round-by-round analysis has occurred. Every fresh instance of the run is in exactly one pending set, so every step has a satisfying assignment at its public input. The pending digests bind those public inputs to the state hashes, and each assignment contains the previous state and its hash. Chaining them gives the run or a collision. The sketch leaves three cases unspecified, listed under Open: the last step's instance, the partial sets at the end of a run, and the first accumulation of each slot.

## 8. The model gap

The step circuits evaluate Poseidon2 as rows. The argument needs the permutation to be an oracle whose queries the extractor sees. No circuit computes an oracle, so no statement about the deployed recursive scheme holds in the ideal model (read, ePrint 2024/728).

- **L has the ordinary gap.** Its certificates are checked outside every circuit. Its theorem is about a scheme whose certificate oracle is ideal and independent of the function the circuits compute. Deployment uses Poseidon2 for both, under different tags. This is the random-oracle methodology, with the caveat that the proved statements mention the function that instantiates the oracle.
- **R has the recursion gap.** What is proved in the ideal model is the theorem for R's trace-carrying idealization: every permutation call that a refresh circuit makes to check a certificate is exported with the proof, and the final verifier checks each against the oracle (the construction of ePrint 2023/1646, Section 6.3). That scheme is not succinct. The heuristic step is the claim that the deployed R, which exports nothing, is no easier to attack than its idealization. It cannot be proved, and it is the claim every deployed recursive hash-based system makes.

What the route buys over the present state: the unproved premise changes from "every fold has an additive extractor", which no known technique supports, to "the ideal-model extractor, which is additive, transfers to Poseidon2". For L the premise disappears, at the price of a proof that is linear in the run.

## What this supersedes

- **`two_slot_additive_fold_knowledge`.** L's theorem does not take it. R's takes the transfer of section 8 in its place.
- **`knowledgeSound_of_additive_fold`.** Replaced by the theorem of the Lean target. Its induction, `additive_chain`, is the shape R's conditional theorem reuses.
- **`two_slot_fold_tree_coverage`.** Not discharged. It asks for rewinding trees of the lattice fold. The long-run theorem stops needing it.
- **`two_slot_trace_coverage`.** Not discharged and not dischargeable by this route as stated. Its prover is a machine on a seed and a tape with no oracle, and its reader is the earlier coin-based one. A straight-line extractor needs an oracle model. The Lean target states coverage again over the certificate reader in the permutation model, where it is provable.
- **The lattice fold.** Not removed. With the certificate it carries no part of the long-run theorem. What it has is special soundness of one fold on a tree, under Module-SIS and with no ideal model (`light_tree_extract`, `refresh_tree_extract`). That tree has about 2^118.8 leaves. An extractor that builds it by rewinding runs the prover at least that many times, so a reduction to Module-SIS through it says nothing concrete at a 120-bit target (derived). The first draft called this a tree extraction that still stands at one fold. v1's one-step statement goes through DR-030's binding route instead, with fewer than 365 expected prover calls (read, `SPEC.md`, section 3). This record did not check whether that route carries to the two-slot folds. Whether to keep the fold is the owner's decision, listed under Open.

## The Lean target

The model is the library's: `OracleComp` over `PermQuery`, a uniform permutation counted over all permutations, `PermEscapes` and `card_permEscapes_le` for bad events, `capCollision_le` for capacities and `backTrack_after` for reading a sponge's input from a trace. The oracle is not programmed anywhere, and no theorem here needs it to be.

Shape of the theorem for L, in words. For `X` a two-slot instance with a certificate log, sound step circuits, a cap of at most 64, and a prover that is an oracle computation with at most Q queries whose output is a claim of at most n folds and a final proof: the share of permutations and coins on which the verifier accepts and the reader's output from the trace is not a valid extraction is at most `certs n * accError Q + collisionError Q`. The reader is one fixed function of the trace and the proof. Its cost is stated as a count of trace lookups and field operations, linear in the number of certificates.

Units, in dependency order. Each ends in `lake build --wfail`.

1. **Merkle tree on the sponge.** Commit, open and check as oracle computations with ternary nodes, and their query counts.
2. **Tree reader.** From a trace and a root, the unique tree outside capacity collisions, and the bound on a verified opening that the reader's tree does not contain. This unit carries the part of assumption 4 that the library lacks.
3. **Codes.** Linear codes with distance and erasure correction, the Reed-Solomon instance over `F_q`, interleaving, and the extension code of Appendix D. Mutual correlated agreement enters as a named hypothesis with its citation.
4. **The CCS as an equation system on columns.** That an assignment satisfying it gives what `StepSound` asks of a lane witness.
5. **The accumulation relation and both reductions**, with completeness, over a base field and an extension.
6. **Round-by-round knowledge soundness** of the reductions under unit 3's hypothesis. This is the largest unit and a formalization of a recent paper, including the two-field variant that the paper only sketches.
7. **Compilation in the permutation model**: straight-line knowledge soundness of one accumulation, with the error of section 3.
8. **The certificate log**: pending digest, hash accumulators in the slot digest, the final verifier, and the theorem for L.
9. **R's idealization**: exported traces, its theorem, the transfer as a named proposition, and R's conditional theorem.
10. **The refresh circuit with the accumulation verifier**: rows, size, soundness and completeness, at the chosen parameters.
11. **Claims and status pages.**

Units 1 to 8 give L. Units 9 and 10 give R.

## Ways this could be wrong, for a reviewer

Ranked by how much would fall.

1. **The premise that the certificate should replace the fold's role.** If the owner needs the long-run guarantee to rest on Module-SIS, this design does not provide it. Variant B is the alternative, and its size does not rule it out. Attack the two reasons section 7 gives against it, and the claim in section 4 that a late commitment cannot reuse the folds' sum-checks without a forking loss.
2. **WARP's theorem, and its use here.** A 2025 preprint, read in statement only. Check Theorem 9.1's field condition, and whether its relation takes a CCS of degree 7 with public inputs as used. The split between `F_q` and the challenge field has only Appendix D's sketch behind it.
3. **One permutation for the tree and the transcript.** Assumption 4 is a new claim with no cited theorem. A cross-tag collision or a backward query into a node could give a tree the reader cannot follow.
4. **The pending set.** That every fresh instance lies in exactly one pending set, including the instance folded at a refresh, the first interval, the two sets left at the end of a run, and the last step's instance, which no fold has taken. An instance in no set is an unchecked step.
5. **Late commitment and the public inputs.** The public inputs are fixed by the pending digest before the tree. Check that nothing else the certificate proves depends on a value drawn before the tree existed.
6. **The transfer for R.** Uninstantiability results for the random-oracle methodology apply. The circuits evaluate the very function the proof treats as an oracle.
7. **The cost table.** The arithmetic and transcript counts are guesses with a range wider than the Johnson row's margin. The sizes are for the refresh circuit of `TwoAccumulator.refresh_step_size_nine` with no application block.
8. **Prover time.** Section 6 is an estimate from a micro-benchmark and a guessed encoding model. A real encoder without a fast transform over `F_q` could cost several times more.
9. **The union bound over certificates** costs 14 bits at 2^20 folds and 24 at 2^30. A tighter count may remove the loss, or may fail for accumulation.
10. **The extraction time.** Equation (18) is quadratic in the queries for each certificate. Check that this is acceptable for the theorem the owner wants, since the first draft assumed a near-linear index.

## Open

- **Keep the lattice fold or drop it.** With the certificate it carries no part of the long-run theorem, and its one-fold tree is too large to give a concrete reduction. Dropping it would make this a hash-accumulation IVC and is a different project.
- **A theorem for the two-field variant.** Appendix D of ePrint 2025/753 is a sketch. Either find a published statement or prove one.
- **A theorem for one permutation serving the tree and the transcript.** Assumption 4.
- **The last step's instance.** The final step's fresh instance has not been folded when the run ends, so it is in no pending set. The final verifier must check it directly or take one more certificate. Not specified.
- **Partial pending sets at the end of a run.** Each slot ends with fewer than 65 pending instances. How the set is padded, and how the certificate binds the count of real instances, is not specified.
- **The first hash accumulator.** The first certificate of each slot has no old accumulator. Whether it runs with `l2 = 0` or folds a fixed initial accumulator, and what the decider accepts for it, is not specified.
- **Variant B's binding.** A certificate that ties hashed digits to `A z`, and the exact loss of its forking reduction.
- **Measure before R.** Poseidon2 calls a second, Reed-Solomon encoding over `F_q`, and both steps at a key of 2^20 elements. Section 6 is not a measurement.
- **The step's error at the larger key in R.** v1's step stays within 2^-120 up to a key of 2^21 (read, `SPEC.md`, section 3). Not checked for the two-slot circuits.
- **The decider's witnesses.** 16 MiB in L and up to 64 MiB in R for the refresh slot. Whether they can go under the existing compression.
- **Johnson-radius parameters.** Read ePrint 2025/2110 in full before relying on the row that might fit today's key.

## Corrections after review, 2026-12-23

The first draft was reviewed the day it was written. These are the changes.

1. The summary now says that L is not succinct and that its theorem does not use the lattice fold.
2. Rewinding through an interval takes a tree of about 2^7,724 transcripts, not 2^65. The claims that a cap near 8 makes rewinding affordable, and that one fold's extraction is concretely meaningful at 120 bits, are withdrawn.
3. Variant B is 0.91 GiB at rate 1/2, not 36.5 GiB. It is still not chosen, for the two reasons in section 7.
4. The two-field split is marked as resting on Appendix D's sketch. The extractor's cost is equation (18). The padding of 66 instances to 128 is stated.
5. Assumption 4 says what the cited model and the library's capacity lemmas cover.
6. The union over certificates is priced: 106 bits at 2^20 folds and 96 at 2^30 from a certificate at 120. The refresh slot's period is 4,225 after its first refresh at fold 4,290, not 4,290.
7. The committed size is given for each variant. The prover's hash count includes the new accumulator's tree. The two guessed inputs have ranges, and the Johnson row is marked as within their uncertainty. The rate 1/4 row is repriced. In R every light step runs at the larger key.
8. Section 6 gives a prover-time estimate and labels it as one.
9. Three unspecified cases are listed under Open.
10. Module-SIS under the doubled key is computed for R: about 5.5 bits lost at rank 17.
11. The recommendation is replaced by the choice between L and R as it stands.
