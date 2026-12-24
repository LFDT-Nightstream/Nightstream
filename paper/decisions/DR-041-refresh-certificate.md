# DR-041: A hash certificate at each refresh for long two-slot runs

Status: **Proposed**, 2026-12-23, pending cryptographic review. Nothing here is implemented. Lean proves part of the security argument and not the theorem the route needs: the section "What Lean proves, and what it does not" gives the exact line. Until the open part is proved, the long-run claim rests on `two_slot_additive_fold_knowledge`, as before. The owner chose this route on 2026-12-23 ("lets go full D") and fixed the refresh at K = 9 balanced ternary children ("9 bits"). The choice between variants L and R is open, and this record does not make it. The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1). It changes no Lean, no Rust and no vector. An independent review the same day found errors in the first draft, and a later pass checked the text against the Lean development. The last two sections list both sets of changes.

The record marks where each claim comes from. "Read" means the cited paper or file says it, at the section given. "Lean" means the named declaration in `formal/` proves it. "Computed" means `paper/checks/refresh_certificate_costs.py` prints or asserts it. "Derived" means this record argues it and nothing checks it. "Guess" means an estimate with no derivation.

## Summary

The route was posed as a certificate that opens the refreshed accumulator, its K = 9 children, through a hash. That certificate does not give the goal. The certificate that does give it commits something else: the step witnesses that were folded into the slot since its last refresh, as field values. It proves the step circuits on those values directly.

Two variants use that certificate, and neither gives a constant-size proof with a proved statement.

- **Variant L is not succinct.** It carries every certificate to the final verifier. The final proof grows by about 4.8 kB a step at 132 queries a certificate, and by 5.3 kB a step at the 147 queries that hold 120 bits of work over advantage over a run of 2^20 folds (computed). v1's step proof is 5,952 bytes (read, `vectors/params/v1.json`, `/sizes/proof_bytes`), and the next step's circuit absorbs it. L's bytes stay in the final proof. A run of 2^20 folds carries 5.56 GB of openings (computed). The final verifier checks every certificate, so its work is linear in the run. It also runs a decider on two accumulated witnesses of 4 MiB and 16 MiB (computed).
- **L's theorem uses nothing from the lattice fold.** L is in effect a hash-based batch proof of the run's steps, carried beside the lattice IVC. Its statement is argued in the ideal-permutation model, under the assumptions of the security argument. Lean proves the interactive half of that argument and not yet the non-interactive theorem.
- **Variant R is constant-size and its theorem ends in a transfer that cannot be proved.** It verifies the certificate inside the refresh circuit. Section 8 states the transfer.

| | |
|---|---|
| Committed at a refresh | The 65 step witnesses folded into the slot since its previous refresh, each a vector of field columns, Reed-Solomon encoded and interleaved in one Merkle tree |
| Checked | One step of hash-based accumulation (WARP, ePrint 2025/753) of those 65 instances into a hash accumulator that the slot carries |
| Extractor | Straight-line, from the permutation queries. Its cost for one certificate is quadratic in the number of queries (read, ePrint 2025/753, equation (18)) |
| Security over a run | One certificate's error is at most `N * 2^-120` for `N <= 2^80` permutation queries. That is 120 bits of work over advantage, not an advantage of 2^-120: at 2^64 queries the bound is about 2^-56 (Lean, for the error of the unproved target, `v1CountError_le_work`). The union over certificates leaves about 106 bits over 2^20 folds and 96 over 2^30. Holding 120 needs 147 and 158 queries a certificate in place of 132 (computed) |
| L, outside the circuit | 309,408 bytes a certificate at 132 queries, 344,568 at 147 (computed). The proof is linear in the run |
| R, in the refresh circuit | 5,953 Poseidon2 calls (Lean, `v1Compiled_verify_queryBound` at 17 public input elements), 892,950 columns, at 132 queries with proved coding bounds. The circuit grows from 285,568 to about 1.27 million columns and both step circuits need a key of 2^20 ring elements (computed) |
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
2. Encode each with a Reed-Solomon code `C` over `F_q` of rate 1/16, on the `n = 16 k` points `2^j`. They are distinct for `n <= 2^25` (Lean, `v1_geomPoints_injective_of_le`). The field has no large power-of-two subgroup: `q - 1 = 2^2 * 11 * 137 * 547 * 5594472617641` (computed). So the code cannot be folded as FRI folds it, and encoding goes by Bluestein's method (derived).
3. Build one Merkle tree with `n` leaves. Leaf `j` is the sponge hash of the 65 symbols at position `j`, 6 permutation calls. A node hashes three children of 4 elements each, one call at rate 12 (computed). The sponge is DR-008's duplex under two new tags, one for leaves and one for nodes.

The size of the committed object depends on the variant, because R enlarges the refresh circuit (computed).

| Pending set of | Columns | Codewords | Size |
|---|---:|---|---:|
| The light slot, L and R | 118,864, padded to 2^17 | 65 of 2^21 symbols | 1.02 GiB |
| The refresh slot, L | 285,568, padded to 2^19 | 65 of 2^23 | 4.06 GiB |
| The refresh slot, R at the Johnson row of section 5 | about 864,000, padded to 2^20 | 65 of 2^24 | 8.12 GiB |
| The refresh slot, R at 132 queries with proved bounds | about 1,269,000, padded to 2^21 | 65 of 2^25 | 16.25 GiB |

The first draft gave 8.12 GiB for the refresh slot. That is the size at 2^20 columns, which is neither L's circuit nor R's at proved bounds. The light slot is refreshed at fold 65 and then every 66 or 67 folds. The refresh slot is refreshed at fold 4,290 and then every 4,225 (computed from `Schedule.advance` in `formal/ProtogaLattice/Spec/Folding/TwoSlot/Schedule.lean`).

The children are not committed by hash. Section 4 says why.

### 2. How the commitment is bound

It is not bound to the Ajtai commitment. The certificate proves the CCS on the hashed assignments directly.

Each slot carries a **hash accumulator** beside its lattice accumulator: a Merkle root of one codeword over the challenge field, an evaluation claim on it, and a claim of the folded equation system, as WARP's accumulation relation (read, ePrint 2025/753, Definition 5.7 and Construction 10.4). The slot digest absorbs it.

The certificate is one WARP accumulation step with `l1 = 65` fresh instances and `l2 = 1` old accumulator. The verifier reads the 65 public inputs, the new root and the old accumulator, runs the two sum-checks of Construction 9.4, and opens `t` leaves of the tree of the fresh words and `t` leaves of the old accumulator's tree. It does not open the new accumulator's tree: its decision reads no symbol of the new word (Lean, `StepAccepts`). It does not read the CCS matrices. The decider reads them once, at the end of the run, on the accumulated witness.

- **Padding to powers of two.** Theorem 9.1 takes `l`, `n`, the number of rows and `1 + s + t` as powers of two, where `s` counts out-of-domain samples. Remark 9.3 lifts this with dummy claims (read, ePrint 2025/753, Theorem 9.1 and Remark 9.3). The 66 instances pad to 128. The field bound of section 5 uses 128. A second padding is needed and was not stated: inside unique decoding there are no out-of-domain samples, so with `t = 132` the step takes `s = 123` dummy evaluation claims and `1 + 123 + 132 = 2^8` (Lean, `v1StepParams`).
- **Two fields.** The witnesses and their codewords are over `F_q`. The challenges, and each hash accumulator's codeword, are over an extension. This split rests on Appendix D of ePrint 2025/753. Appendix D is a sketch. It proves one lemma on list sizes (Lemma D.3), describes how to adapt Constructions 5.10, 9.4 and 10.4, and says the soundness analysis is identical. It states no theorem for the adapted scheme (read). Lean now proves the interactive theorem for it: fresh words over `F_q`, challenges and accumulator words over `K`, and an extractor that returns fresh witnesses over `F_q` (`v1_step_restore_sound`, `Extracts`). The sketch omits one step, that a codeword of the extension code within the distance of a lifted word is itself the lift of a codeword (`LinearCode.eq_liftWord_of_hammingDist_lt`). Agreement is needed for the extension code, with challenges in `K` (`ReedSolomon.mutualCorrelatedAgreement_words_extend`).

**The step as Lean has it.** One instance is formalised, in `formal/tests/V1/AccumulationSound.lean` and `formal/tests/V1/AccumulationCompiledV1.lean`. Every row is a Lean definition or theorem, and the script asserts the same numbers.

| Quantity | Value | Lean |
|---|---|---|
| Base field | `q = 2^64 - 59` | `Params.v1Modulus` |
| Challenge field `K` | `q^4` elements, a hypothesis of the theorems | `v1_step_restore_sound` |
| Code | Reed-Solomon of rate 1/16, `n = 2^25`, `k = 2^21`, extended to `K` | `v1StepCode` |
| Radius | 15,728,640, the largest `e` with `2 e < 2^25 - 2^21 + 1` | `v1StepRadii` |
| System | 2^25 equations of degree at most 7 | `v1StepSystemDegree` |
| Claims | `l1 = 65` fresh, `l2 = 1` old, among 2^7 | `v1StepParams` |
| Evaluation claims | `1 + s + t = 2^8` with `s = 123`, `t = 132` | `v1StepParams` |
| Degree of a round of the first sum-check | 33, which is `1 + max(25 + 1, 25 + 7)` | `v1SumCheckTerms`, `v1FirstRoundDegree` |
| Trees | arity 3, height 16, digests of 4 elements | `v1Compiled` |
| First squeeze | 6,532 field elements over 545 blocks | `v1Compiled_headSize`, `v1Compiled_blocks` |
| Squeeze after the first sum-check | 164 field elements over 14 blocks | `v1Compiled_midSize`, `v1Compiled_blocks` |
| Verifier's permutation calls | at most `(69 kappa + 475) / 12 + 5816` rounded down, for `kappa` public input elements, on every proof. 5,953 at `kappa = 17` | `v1Compiled_verify_queryBound`, `v1VerifyCalls_rank` |

The first draft gave degree 29 for the first sum-check. That is the value at 2^21 equations. The step circuits have 2^25 (`v1FirstRoundNumbers`). The first squeeze is long because each of the 65 fresh instances draws its own zero-check point of 25 coordinates in `K`.

The instance pairs the code of R's row at proved bounds, `k = 2^21`, with the 2^25 equations of today's step circuits. R's circuit at a key of 2^20 ring elements is not a Lean object. If its equations double with the key, the script counts 5,974 calls and rounds of degree 34 (computed, no Lean theorem).

The 65 public inputs reach the refresh circuit through a **pending digest**: each step absorbs the previous instance's public input into a running hash that the state hash binds, one more permutation call a step (derived).

An extractor gets the exact assignments, not close ones. The Merkle tree fixes a word within the unique decoding radius of one codeword, and erasure correction returns that codeword's message (read, ePrint 2025/753, Section 2.7).

### 3. The extractor

It is WARP's. For each certificate it runs three extractors in turn: one for the duplex sponge, which rebuilds the prover's moves from the query trace, one for the Merkle trees, and one that corrects erasures in each of the 65 columns (read, ePrint 2025/753, proof of Theorem 10.3). From each assignment it reads the step's state and application witness. `backTrack_after` is the library's form of the sponge step for one sponge.

In Lean the extractor is two functions, with no search and no rewinding.

- **The tree reader follows digests.** A node's digest is the first 4 elements of the rate of a permutation output. For a digest, the reader finds the pair in the trace whose output has it, then follows the calls back to the tree's tag in the capacity to recover what was hashed (`readVec`, `SpongeTree.readTree`). It is right on a trace with neither of two events: a fresh answer whose capacity is already known (`capEsc`), or a fresh answer whose rate has the digest of a known output (`digEsc`). `treeEsc` is their union. A capacity bound alone does not cover the second event, because a digest is part of the rate.
- **The step's extractor** is Construction 9.5 (`stepExtract`). It corrects erasures in every row on the positions where the new accumulator's codeword has the symbol of the fold, then decodes. It is a total function of the outcome, the erasure corrector and that codeword. Lean marks it `noncomputable` because of the library definitions it is built from, for example `basePart`, a linear map from `K` to `F_q` taken by choice from an existence proof. That mark says nothing about the algorithm. At v1 the corrector is interpolation through the first `k` kept symbols (`v1StepCorrector`, `ReedSolomon.correct`).

Theorem 10.3 bounds the extraction time of one accumulation (read, equation (18)). With `t_FS` queries to the sponge, `t_MT` queries to the tree oracle, `l1 = 65`, `l2 = 1` and `l = l1 + l2`:

    et_ACC <= O(l1 * dec_C + l * ecor_C)                                          field operations
            + O(3 * t_FS * t_MT * n * (l1 * log|F| + sigma_MT))                   bit operations
            + O(t_FS^2 * log t_FS * ((r + c^2) * log|Sigma| + l1 * n_x + l2 * n_acc))  bit operations

The times of the code's decoding and erasure correction are dec_C and ecor_C, and sigma_MT is the digest length. The sponge has rate `r` and capacity `c` over the alphabet `Sigma`, and `n_x` and `n_acc` are the sizes of a public input and an accumulator. The second and third terms are quadratic in the adversary's queries. The first draft claimed one index of all queries at `O(Q log Q)`. No cited theorem gives that.

The schedule gives at most `n / 66 + n / 4,225 + 2` certificates for a run of n folds, the last two at the end of the run. A run of 2^20 folds has 15,883 light-slot and 248 refresh-slot certificates (computed). The cost of extraction over a run is

    T(n) <= (n / 66 + n / 4,225 + 2) * et_ACC

It adds over the run. It depends on the prover through its query count and not through its running time (derived, in the shape of ePrint 2023/1646, Theorem 1).

The paper gives one accumulation a straight-line knowledge error of at most `(t_FS + log l + log n + 4) / 2^lambda` plus a Merkle term `O(t_MT^2 / 2^sigma_MT)` and a sponge term `O(t_FS^2 / |Sigma|^c)` (read, ePrint 2025/753, equation (17)). The paper does not derive that bound, so this record no longer relies on it. The project's own count replaces it. Its tree term has two parts, capacity collisions and digest collisions, each quadratic in the queries over about `q^4` (`treeError`, `capCollision_le`).

**What "120 bits" means.** It is a ratio of work to advantage. No statement here gives an advantage of 2^-120.

- **Interactive** (Lean, `v1_step_restore_sound`). Against a prover that asks for at most `n` challenges of the step's state-restoration game and then names a path, extraction fails with probability at most `n * 2^-120`. A draw of that game is one coordinate of a challenge, or the one draw of all 132 positions. It is not a permutation query: the first squeeze alone yields 1,633 draws.
- **Non-interactive count** (Lean, `v1CountError_le_work`). The error of the target theorem, `v1CountError N`, is at most `N * 2^-120` for `N <= 2^80` permutation queries, the adversary's and the verifier's together.

| Permutation queries `N` | `v1CountError N` | At twice the queries |
|---:|---|---|
| 2^56 | below 2^-64 | above 2^-64 |
| 2^64 | below 2^-56 | above 2^-56 |
| 2^80 | below 2^-40 | above 2^-40 |

The table is Lean (`v1CountError_tolerates`, `v1CountError_exceeds`). The bound is close to exact. The largest term is the squeeze that yields the 132 positions, whose bad lists have density between 2^-121 and `3/4 * 2^-120` (`v1MidDensity_bounds`), and `v1CountError N` is at least `N` times that density less a negligible term (`v1CountError_ge`). Every other term at 2^64 queries is below 2^-117 (`v1TreeTerm`, `v1SpongeTerm`, `v1HeadTerms`, `v1RoundTerms`, `v1MidTerms`, `v1FinalTerm`).

Two limits on the table. `v1CountError` is the error of `CompiledTarget`, which is not proved, so the table bounds an expression and not yet an adversary's advantage. And that target charges one term for each kind of squeeze, though the transcript has 7 rounds of the first sum-check and 25 of the second. Its own text says these weights are not checked.

**The union over certificates costs bits.** This record takes the union bound, the number of certificates times one certificate's error, with every certificate charged all `N` queries. A run of 2^20 folds has at most 16,137 certificates and a run of 2^30 at most 16,522,957. The union is then about `N * 2^-106` and `N * 2^-96`: 106 and 96 bits of work over advantage (computed). At 2^64 queries that is an advantage of about 2^-42 over 2^20 folds and 2^-32 over 2^30, against 2^-56 for one certificate. To hold `N * 2^-120` under the union, the paper's query rule gives `lambda = 134` and `t = 147` for 2^20 folds, or `lambda = 144` and `t = 158` for 2^30 (computed from equation (13). Lean has no instance at these `t`). A direct count over the whole run may give one term in place of the union (guess, from ePrint 2023/1646, Theorem 1).

### 4. The interval

The certificate covers the whole pending set and not the refreshed accumulator.

- **Opening only the accumulator leaves the light folds to rewinding.** The children give an opening of the slot at depth 64. The 64 fresh witnesses folded before it, and the one folded at the previous refresh, are still behind 65 folds. By the count under Problem, their extraction takes a tree of about 2^7,724 transcripts for each interval (computed). No cap makes this affordable. At a cap of 8 an interval has 9 folds and its tree has 2^1,069 leaves (computed).
- **The accumulator does not contain the fresh witnesses.** A slot at depth 64 holds coefficients within 9,841, under 14 bits each. Sixty-five ternary witnesses on the same lanes hold 65 digits each (derived). So they must be hashed themselves.
- **They are hashed late, in one tree.** A commitment made at each step would need its own `t` openings at the refresh, 64 trees where one suffices (derived).
- **A late commitment cannot use the folds' sum-checks.** Those drew their points before the tree existed. So the certificate proves the CCS again on the hashed assignments. Once it does, it needs nothing from the lattice side.

### 5. Cost in the refresh circuit, variant R

One Poseidon2 call costs 150 columns. A column takes 41 lanes, so a key of 2^19 ring elements holds 818,400 columns and leaves 3,552 calls beside today's refresh circuit (computed). The verifier opens two trees, 39 calls a query at 16 ternary levels.

| Coding bound | lambda | Queries t | Calls | Columns added | Refresh circuit | Column exponent | Key |
|---|---:|---:|---:|---:|---:|---:|---|
| Unique decoding, rate 1/16 | 120 | 132 | 5,953 | 892,950 | about 1,269,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/16 | 100 | 110 | 5,093 | 763,950 | about 1,140,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/4 | 120 | 177 | 7,355 | 1,103,250 | about 1,479,000 | 21 | 2^20 elements |
| Johnson radius, rate 1/16 | 120 | 63 | 3,255 | 488,250 | about 864,000 | 20 | 2^20 elements |
| Unique decoding, rate 1/16, 120 bits over 2^20 folds | 134 | 147 | 6,539 | 980,850 | about 1,356,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/16, 120 bits over 2^30 folds | 144 | 158 | 6,969 | 1,045,350 | about 1,421,000 | 21 | 2^20 elements |

`lambda` is the paper's parameter in `t >= lambda / -log2(1 - delta)`. It is bits of work over advantage for one certificate, as section 3 says. The first row's 5,953 calls are a Lean theorem at 17 public input elements. The other rows are the script's evaluation of the same Lean definition, `CompiledStep.verifyCalls`, at their own `t` and code, and no Lean theorem covers them. Every row adds one guessed input, the field arithmetic. The rate 1/4 row was 6,365 calls in the first draft, priced on a tree one level too short for its own circuit.

- **The transcript is no longer a guess.** The earlier text guessed 170 calls, in a range of 94 to 246. The compiled step that Lean defines makes 805 at the first row: 682 to absorb the statement and squeeze the 6,532 elements of the first squeeze, 84 in the first sum-check, 14 for the squeeze after it and 25 in the second sum-check (computed, and equal to the Lean count less the 5,148 calls of the paths). Every row rose by about 630 calls, 95,000 columns.
- **The remaining guess** is 90,000 columns of field arithmetic. Theorem 10.3's operation count bounds it only up to the constant of an `O()`. For the first row it is between 65,932 and 127,584 columns at constant 1 and 4 columns a product in the extension (computed from 66 or 128 instances, 17 elements a public input and 2^25 equations). The script prints the range for each row.
- **The Johnson row no longer fits today's key.** With the transcript counted it is 45,418 columns over the limit of 818,400. It would fit only if the arithmetic stayed under 44,582 columns, against the low count of 40,300 at constant 1 and the guess of 90,000 (computed). The row also omits the out-of-domain samples that list decoding needs. The formalised step has none, and at `t = 63` the padding adds none. An application block is not counted. The earlier claim that this row might fit a key of 2^19 elements is withdrawn.
- **The Johnson row needs a conjecture.** It needs mutual correlated agreement of Reed-Solomon codes up to the Johnson radius. WARP states it as a conjecture (read, ePrint 2025/753, Section 2.9). ePrint 2025/2110 outlines a proof (abstract only read). The agreement up to capacity is false (read, ePrint 2025/2046, abstract), so no row uses it.
- **It fits 2^25 rows.** It does not fit today's key at proved bounds. The refresh circuit quadruples and the key doubles to 2^20 ring elements.
- **Every light step runs at the larger size.** Both circuits share one CCS layout at one size (read, DR-020, section 1). So in R every step, light or refresh, commits against the key of 2^20 ring elements and runs its sum-checks over one more variable. The cost is paid at each of the 65 light steps of an interval and not once at the refresh.
- **Module-SIS under the doubled key.** At rank 17 and the refresh node's norm 18,465,792, doubling the key from 2^19 to 2^20 ring elements lowers the project's estimate from 149.50 to 143.96 bits in ADPS16's classical model, from 135.68 to 130.65 in its quantum model, and from 175.73 to 170.42 in the default model (computed with `sis_l2` of `paper/checks/msis_cost.py`). That is about 5.5 bits lost. All three stay above 120.
- **The challenge field must grow for 120 bits.** WARP needs `|F| >= 2^lambda * l * n / 2` in the unique decoding regime (read, ePrint 2025/753, equation (12)). With `l = 128` and `n = 2^25`, `E = F_q^2` gives at most 97 bits and a degree-4 extension 225 (computed). The certificate draws its challenges from a degree-4 extension. Lean's theorems take `|K| = q^4` as a hypothesis. The fold's own challenges stay in `E`.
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

The call counts are computed. The times are computed from the two timings and the guessed encoding model. A light-slot certificate comes once in 66 folds, about 1.0 s a fold on one thread. Hashing leaves and encoding codewords are independent across leaves and codewords, so threads should divide both (derived). In L the final verifier of a run of 2^20 folds makes about 96 million calls on the certificates and 16 million in the decider's trees, about 220 s of hashing on one thread by the same timing.

### 7. Variants

| | Commits by hash | In the circuit | Extractor for n folds | Proves | Verdict |
|---|---|---|---|---|---|
| A | The 9 children, hashed whole by the circuit | 629,146 calls, 94 million columns (computed) | Rewinding, a tree of 2^7,724 transcripts an interval | An exact opening of each refreshed accumulator | Does not fit, and does not cover the light folds |
| O | The 9 children in a code, opened at the sum-check point | About the same as R | The same rewinding | The same opening | Misses the goal |
| B | Every Ajtai witness of the interval, 73 vectors of ternary digits | Not specified | Additive | Openings of every commitment. The CCS then follows from the folds by a forking reduction to Module-SIS, with a square-root loss (derived) | Not chosen, for the two reasons below |
| R | The 65 step assignments as field columns | 5,953 calls, 892,950 columns at 132 queries a certificate | Additive, `T(n)` above | The CCS of every step, in the ideal model, with the transfer of section 8 assumed | Constant-size proof, unprovable last step |
| L | The same | 1 or 2 calls a step. The accumulation proofs go to the final verifier | Additive, `T(n)` above | The same, with no transfer assumed | A statement with a proof under way, proof linear in the run |

**Variant B's cost was inflated.** The first draft priced each ternary coefficient at 8 bytes and got 36.5 GiB at rate 1/2. A field element packs 40 balanced ternary digits, since `3^40 < q`. The 2.45 billion digits are 61.2 million field elements, and the codeword is 0.91 GiB at rate 1/2 or 7.30 GiB at rate 1/16 (computed). Size does not rule B out. Two things do. Its theorem keeps a forking reduction and that reduction's loss. And nothing here specifies how a certificate would bind the hashed digits to the Ajtai commitment `A z`, which is a linear check against a key of 17 by 2^19 ring elements.

**The choice, as it stands.**

- L gives a statement that can be proved in the ideal-permutation model, under the assumptions below, with a proof that is linear in the run. Lean has the interactive half. The non-interactive theorem and the certificate log are open. It fits today's circuits and key.
- R gives a constant-size proof. Its theorem ends in a transfer that cannot be proved.
- Neither gives a constant-size proof with a proved statement, and this record knows no variant that does.

L and R share the certificate, the extractor and the argument below. If the owner accepts a proof that grows with the run, build L and prove its theorem. If the proof must stay constant-size, R is the only candidate here, and the decision is whether to accept its transfer. The first draft recommended L first and R as the target without stating this. The choice is the owner's and is open.

## Security argument

**Assumptions, all of them.**

1. **Ideal permutation.** Poseidon2 is a uniform permutation of `F_q^16`, queried forwards and backwards, with at most Q queries (TRUST's existing assumption for the sponge).
2. **Soundness of the compiled step.** `CompiledTarget`: knowledge soundness of one accumulation over one permutation, with the error `countError`. It is stated in Lean, proved by no declaration and assumed by none. The argument below takes it as a hypothesis until it is proved. It stands where the earlier text assumed WARP's Theorems 5.8, 9.1 and 10.3. The interactive half is no longer assumed: Lean proves it (`step_restore_sound`).
3. **One permutation for two oracles.** WARP's theorem samples two independent oracles, a random function for the Merkle tree and a permutation for the transcript. Its footnote 11 says that domain separation should separate them when one oracle implements both, and gives no theorem (read, ePrint 2025/753, Section 10.2). Here both are DR-008's sponge on one permutation under five tags: the transcript's, and a leaf tag and a node tag for each of the two trees (`V1Tags`). No cited theorem covers that sharing. It is part of assumption 2, since `CompiledTarget` is stated for one permutation, and it stops being an assumption when that target is proved.
   - **What Lean has.** For one tree on the shared permutation, with forward and backward queries, the extractor on the adversary's queries fails on at most a `(N^2 + #roots * N) / (|F|^c - 1) + (arity + 1) (N (N - 1) + 2 N) / |F|^digest` share of the permutations (`SpongeTree.extract_adversary_ne_le`). The first term is the capacity event of ePrint 2025/536, Lemma 5.8 (`capCollision_le`), and the second the digest event. A word read under a root does not change as the trace grows (`readWord_append_eq`). For the compiled step, the words under a stage's roots and the bad set of each squeeze are the same read when the squeeze is made and read at the end (`readWord_fresh_fixed`, `readWord_acc_fixed`, `Stage.bad_fixed`), off six escape events (`compiledEsc`).
   - **What it does not have.** The theorem that joins these to the transcript: that an adversary's failure is one of the counted events. That is the open part of `CompiledTarget`.
4. **Collision resistance of the state hash as a function.** The pending digest and the state hash are computed by the circuits, so the argument cannot treat them as an oracle. Two inputs with one hash count as a valid extraction, as in the present theorems.
5. **For R only: the transfer.** Section 8.

**No coding assumption.** The earlier text assumed mutual correlated agreement of the Reed-Solomon code within the unique decoding radius, cited through WARP's Section 2.9 from ePrint 2020/654 and not read at the source. Lean now proves it. For the Reed-Solomon code of dimension `k` on `n` distinct points of any finite field, the generator that sends `gamma` to `(1 - gamma, gamma)`, and `e` disagreements with `2 e < n - k + 1`, at most `n` challenges have the event of WARP's Definition 3.15, so the error is `n / |F|` (`ReedSolomon.mutualCorrelatedAgreement_words`). `ReedSolomon.mutualCorrelatedAgreement_words_extend` gives it for the extension code with challenges in `K`, and `Params.v1ReedSolomonAgreement` at v1's points for every finite extension of `F_q`. The proof formalises ePrint 2020/654, Theorem 4.1 (`lineAgreement_words`) and WHIR's Lemma 4.10 (ePrint 2024/1586, `mutualCorrelatedAgreement_pairGen_of_lineAgreement`). It differs from the printed sources in two places.

- **The closed end of the range.** The bound holds at `2 e = n - k`, which WHIR's Corollary 4.11 leaves out. v1's radius 15,728,640 is that case, since `n - k = 31,457,280`.
- **`max`, not `min`.** WHIR's Lemma 4.10 prints the bound `min {1 - delta_C / 2, B}`. Its proof and Corollary 4.11 use the larger of the two, and the Lean count is `max B e` (`card_agreementFails_pairGen_le_of_lineAgreement`).

Before this proof the project had agreement only at a third of the distance, radius 10,485,760, where 222 queries are the least that bring the shift term to 2^-120 (`v1ShiftThird`). That fallback is not needed. At the half-distance radius, 132 is the least `t` whose shift term `((n - e - 1) / n)^t` is at most 2^-120 (`v1ShiftHalf`).

No assumption concerns Module-SIS or a code, and none asserts an extractor.

**Statement for L (derived).** Fix both step circuits and the application. Over a uniform permutation and the prover's coins, the probability that the final verifier accepts a claim of n folds and the extractor's output is neither the witnesses of a valid run nor two inputs with one state hash is at most the number of certificates times the error of section 3. With one certificate's error at most `N * 2^-120` for `N` permutation queries, that product is about `N * 2^-106` for 2^20 folds: 106 bits of work over advantage, for example an advantage of 2^-42 at 2^64 queries.

**Sketch.** The decider accepts each slot's last hash accumulator. Walk each slot's accumulations backwards. At each, WARP's straight-line extractor returns 65 assignments that satisfy the CCS at their public inputs and an old accumulator that the decider would accept, or the bad event of its round-by-round analysis has occurred. Every fresh instance of the run is in exactly one pending set, so every step has a satisfying assignment at its public input. The pending digests bind those public inputs to the state hashes, and each assignment contains the previous state and its hash. Chaining them gives the run or a collision. The sketch leaves three cases unspecified, listed under Open: the last step's instance, the partial sets at the end of a run, and the first accumulation of each slot.

## 8. The model gap

The step circuits evaluate Poseidon2 as rows. The argument needs the permutation to be an oracle whose queries the extractor sees. No circuit computes an oracle, so no statement about the deployed recursive scheme holds in the ideal model (read, ePrint 2024/728).

- **L has the ordinary gap.** Its certificates are checked outside every circuit. Its theorem is about a scheme whose certificate oracle is ideal and independent of the function the circuits compute. Deployment uses Poseidon2 for both, under different tags. This is the random-oracle methodology, with the caveat that the proved statements mention the function that instantiates the oracle.
- **R has the recursion gap.** What the ideal model can give is the theorem for R's trace-carrying idealization: every permutation call that a refresh circuit makes to check a certificate is exported with the proof, and the final verifier checks each against the oracle (the construction of ePrint 2023/1646, Section 6.3). That scheme is not succinct. The heuristic step is the claim that the deployed R, which exports nothing, is no easier to attack than its idealization. It cannot be proved, and it is the claim every deployed recursive hash-based system makes.

What the route buys over the present state: the unproved premise changes from "every fold has an additive extractor", which no known technique supports, to "the ideal-model extractor, which is additive, transfers to Poseidon2". For L the premise disappears once L's theorem is proved, at the price of a proof that is linear in the run. Today neither change has happened: the Lean theorem of the long run still takes the first premise.

## What this would supersede

Nothing is superseded yet. `knowledgeSound_of_additive_fold` still takes `two_slot_additive_fold_knowledge`, and it is the only long-run theorem. The list says what changes when units 7 and 8 of the Lean target are proved.

- **`two_slot_additive_fold_knowledge`.** L's theorem will not take it. R's takes the transfer of section 8 in its place.
- **`knowledgeSound_of_additive_fold`.** To be replaced by the theorem of the Lean target. Its induction, `additive_chain`, is the shape R's conditional theorem reuses.
- **`two_slot_fold_tree_coverage`.** Not discharged. It asks for rewinding trees of the lattice fold. The long-run theorem stops needing it.
- **`two_slot_trace_coverage`.** Not discharged and not dischargeable by this route as stated. Its prover is a machine on a seed and a tape with no oracle, and its reader is the earlier coin-based one. A straight-line extractor needs an oracle model. The Lean target states coverage again over the certificate reader in the permutation model, where it is provable.
- **The lattice fold.** Not removed. With the certificate it carries no part of the long-run theorem. What it has is special soundness of one fold on a tree, under Module-SIS and with no ideal model (`light_tree_extract`, `refresh_tree_extract`). That tree has about 2^118.8 leaves. An extractor that builds it by rewinding runs the prover at least that many times, so a reduction to Module-SIS through it says nothing concrete at a 120-bit target (derived). The first draft called this a tree extraction that still stands at one fold. v1's one-step statement goes through DR-030's binding route instead, with fewer than 365 expected prover calls (read, `SPEC.md`, section 3). This record did not check whether that route carries to the two-slot folds. Whether to keep the fold is the owner's decision, listed under Open.

## The Lean target

The model is the library's: `OracleComp` over `PermQuery`, a uniform permutation counted over all permutations, `PermEscapes` and `card_permEscapes_le` for bad events, `capCollision_le` for capacities and `backTrack_after` for reading a sponge's input from a trace. The oracle is not programmed anywhere, and no theorem here needs it to be.

Shape of the theorem for L, in words. For `X` a two-slot instance with a certificate log, sound step circuits, a cap of at most 64, and a prover that is an oracle computation with at most Q queries whose output is a claim of at most n folds and a final proof: the share of permutations and coins on which the verifier accepts and the reader's output from the trace is not a valid extraction is at most `certs n * accError Q + collisionError Q`. The reader is one fixed function of the trace and the proof. Its cost is stated as a count of trace lookups and field operations, linear in the number of certificates.

Units, in dependency order, with their state. Each ends in `lake build --wfail`.

1. **Merkle tree on the sponge.** Done. Commit, open and check as oracle computations with ternary nodes, and their query counts (`Spec/Transcript/HashTree/Tree.lean`).
2. **Tree reader.** Done. From a trace and a root, the reader follows digests down the tree. Its tree is the only one outside two events, a known capacity and a known output's digest (`treeEsc`), and `SpongeTree.extract_adversary_ne_le` bounds a verified opening that the reader's tree does not contain. The earlier text named capacity collisions alone, which is not enough.
3. **Codes.** Done. Linear codes with distance and erasure correction, the Reed-Solomon instance over `F_q`, interleaving, and the extension code of Appendix D. Mutual correlated agreement is a theorem and not a named hypothesis (`ReedSolomon.mutualCorrelatedAgreement_words`).
4. **The CCS as an equation system on columns.** Done (`toSystem_sat_iff`, `satC_pubZC_iff`, `FqCCS.toSystem_degree_le`).
5. **The accumulation relation and the step**, with completeness, over a base field and an extension. Done (`fieldsAccRelation`, `stepGame_complete`).
6. **Knowledge soundness of the interactive step.** Done, with no hypothesis on the code and including the two-field variant that the paper only sketches (`step_restore_sound`, `v1_step_restore_sound`).
7. **Compilation in the permutation model**: straight-line knowledge soundness of one accumulation. Partly done. The scheme, its completeness, the deterministic link, the bad sets fixed at each squeeze and the counts are proved. The theorem itself, `CompiledTarget`, is open.
8. **The certificate log**: pending digest, hash accumulators in the slot digest, the final verifier, and the theorem for L. Open.
9. **R's idealization**: exported traces, its theorem, the transfer as a named proposition, and R's conditional theorem. Open.
10. **The refresh circuit with the accumulation verifier**: rows, size, soundness and completeness, at the chosen parameters. Open.
11. **Claims and status pages.** Open.

Units 1 to 8 give L. Units 9 and 10 give R.

## What Lean proves, and what it does not

Checked against `formal/` on this branch. Each line names a declaration that backs it.

**Proved.**

- **Tree and reader.** The ternary tree on the sponge, the reader as a function of the trace (`SpongeTree.readTree`), and the bound on its failure over a uniform permutation with forward and backward queries (`SpongeTree.extract_adversary_ne_le`).
- **Codes.** Distance and erasure correction by interpolation for the Reed-Solomon code on distinct points (`ReedSolomon.hasDist_words`, `ReedSolomon.isErasureCorrector_correct`), and the extension code over `K` (`ReedSolomon.words_extend`, `LinearCode.eq_liftWord_of_hammingDist_lt`).
- **Agreement.** `ReedSolomon.mutualCorrelatedAgreement_words` and `Params.v1ReedSolomonAgreement`.
- **Relations.** The CCS as a system of equations (`toSystem_sat_iff`), the accumulation relation over two fields (`fieldsAccRelation`) and the decider (`decider_iff`).
- **The step as a game.** `stepGame`, with the density of every bad set bounded (`stepGame_densityLe`) and the honest prover winning (`stepGame_complete`).
- **Interactive knowledge soundness at v1.** `v1_step_restore_sound`. Its only hypotheses are `|K| = q^4` and a system of degree at most 7. The code's distance, its erasure corrector and its agreement are theorems (`v1StepParams_hasDist`, `v1StepCorrector_isErasureCorrector`, `v1StepParams_agreement`).
- **The compiled scheme.** Proof format, transcript and verifier over one permutation (`CompiledStep`), completeness (`compiled_complete`), and a bound on the verifier's calls that holds for every proof (`verify_queryBound`).
- **The deterministic link.** On a trace with no tree escape an accepted proof is a play of the game (`compiled_reaches`), a failure gives a path of the game to the named outcome with a draw in its bad set (`fails_hits`), and off the failures the relaxed decider's conclusion holds (`relaxed_of_not_fails`).
- **Bad sets fixed at squeeze time.** `Stage.bad_fixed`, `readWord_fresh_fixed`, `readWord_acc_fixed`, and a bad squeeze as a counted event of the run (`game_visits_of_stage_bad`).
- **Counting bounds.** The number of bad lists of each kind of squeeze (`card_headBad_le_headBound`, `card_firstRoundBad_le`, `card_midBad_le_midBound`, `card_secondRoundBad_le`) and the error at v1 (`v1CountError_le_work`).

**Not proved.**

- **The non-interactive soundness theorem.** `CompiledTarget` is a proposition. Three bridging lemmas between the proved parts are open.
  1. Uniqueness of the stage: the blocks that a query's back-track gives name at most one stage of the transcript.
  2. The explicit path: the path of the game that an accepted proof's squeezes give, and that a failure puts a draw of that path in its bad set. `fails_hits` gives some path and does not tie its draws to the squeezes.
  3. From a hit to a bad stage: a draw of that path in its bad set makes some stage's squeeze bad (`Stage.Bad`), which is the event the counting bounds count.
- **The certificate log.** Unit 8, with the theorem for L.
- **The long-run theorem** that would replace `two_slot_additive_fold_knowledge`.

**What follows today.** Until those land, the long-run claim rests on the named hypothesis it rested on before. The interactive theorem alone gives nothing about the hash-based scheme. In `stepGame` the prover names its words in the clear, as messages, and the verifier reads no commitment. The Merkle tree, the sponge and the permutation enter only through the compiled scheme, whose soundness is the open target.

## Findings on the cited paper

For a reviewer of ePrint 2025/753. What the paper says was read in the version dated June 17, 2026. What the project does is backed by the Lean named.

1. **The composition theorem and the non-interactive theorem have no proof in the paper.** The four reductions, Lemmas 5.11, 6.6, 7.3 and 8.4, are proved. Theorem 9.1, their composition, has a proof of one sentence. Theorem 10.3, non-interactive knowledge soundness, cites three works, none of which states the theorem needed, and its bound, equation (17), is derived nowhere. The project proves its own: `step_restore_sound` for the composition, done, and `CompiledTarget` for the compilation, open.
2. **Construction 10.4 absorbs in two orders.** Its prover absorbs the root with the fresh targets and then squeezes the zero-check points. Its verifier absorbs the root, squeezes, and then absorbs the targets. The two derive different challenges, so the construction is not complete as written. The interactive protocol sends the targets before the points are drawn, and the project follows that order (`stepGame`, `transcriptOps`, `compiled_complete`).
3. **The verifier does not open the new word's tree.** It opens the tree of the fresh words and the old accumulator's tree at the queried positions. Its decision reads no symbol of the new word (`StepAccepts`). The new word reaches the verifier only as a root that the transcript absorbs.
4. **A verifier must reject paths of the wrong length before it hashes.** A proof carries its authentication paths as lists, so their lengths are the prover's choice. A verifier that hashes whatever it is given has no bound on its permutation calls, and the soundness count needs one. The formalisation found this defect in its own first verifier and fixed it: only a proof whose paths have the trees' heights is accepted, and the lengths are compared before any path is hashed (`Proof.Shaped`, `trace_verify_of_not_shaped`, `verify_queryBound`). An implementation must do the same.
5. **Appendix D omits a lemma.** `LinearCode.eq_liftWord_of_hammingDist_lt`, in section 2. The appendix also does not say that agreement is needed for the extension code.
6. **The bias of a sampled position is counted.** The paper sets it aside as negligible. A position is one field element reduced modulo `2^25`. The project bounds the density of the bad set under that biased draw, a factor `(1 + 2^25 / q)^132` on the shift term (`v1MidDensity`, `v1MidDensity_bounds`).
7. **The sources of the coding bound** are corrected in two places, in the security argument: WHIR's Lemma 4.10 and Corollary 4.11.
8. **The extractor is a total function.** Section 3. Lean's `noncomputable` mark on `stepExtract` comes from library definitions and not from a search.

## Ways this could be wrong, for a reviewer

Ranked by how much would fall.

1. **The premise that the certificate should replace the fold's role.** If the owner needs the long-run guarantee to rest on Module-SIS, this design does not provide it. Variant B is the alternative, and its size does not rule it out. Attack the two reasons section 7 gives against it, and the claim in section 4 that a late commitment cannot reuse the folds' sum-checks without a forking loss.
2. **The unproved target.** Everything non-interactive here rests on `CompiledTarget`, which is stated and not proved. Its text says the weights of its error terms are not checked. The paper gives no support, since its Theorems 9.1 and 10.3 have no proofs. The interactive half no longer rests on the paper: Lean proves it at degree 7, with public inputs and with the split between `F_q` and the challenge field.
3. **One permutation for the tree and the transcript.** Assumption 3 has no cited theorem. Lean bounds the two events that mislead the tree reader, a known capacity and a known output's digest, and four more for the compiled step (`compiledEsc`). The join with the transcript is inside the unproved target.
4. **The pending set.** That every fresh instance lies in exactly one pending set, including the instance folded at a refresh, the first interval, the two sets left at the end of a run, and the last step's instance, which no fold has taken. An instance in no set is an unchecked step.
5. **Late commitment and the public inputs.** The public inputs are fixed by the pending digest before the tree. Check that nothing else the certificate proves depends on a value drawn before the tree existed.
6. **The transfer for R.** Uninstantiability results for the random-oracle methodology apply. The circuits evaluate the very function the proof treats as an oracle.
7. **The cost table.** The arithmetic count is a guess. The transcript follows Lean's definition, which is a theorem at the first row only. The Johnson row does not fit a key of 2^19 elements at the guessed arithmetic. The sizes are for the refresh circuit of `TwoAccumulator.refresh_step_size_nine` with no application block.
8. **Prover time.** Section 6 is an estimate from a micro-benchmark and a guessed encoding model. A real encoder without a fast transform over `F_q` could cost several times more.
9. **The union bound over certificates** costs 14 bits of work over advantage at 2^20 folds and 24 at 2^30. A tighter count may remove the loss, or may fail for accumulation.
10. **The extraction time.** Equation (18) is quadratic in the queries for each certificate. Check that this is acceptable for the theorem the owner wants, since the first draft assumed a near-linear index.
11. **What 132 queries buy.** One certificate's bound is an advantage of about 2^-56 at 2^64 permutation queries, and about 2^-42 over 2^20 folds under the union. If the owner needs a small fixed advantage against 2^64 queries or more, 132 queries a certificate do not give it, and no row of section 5 is sized for that.

## Open

- **Keep the lattice fold or drop it.** With the certificate it carries no part of the long-run theorem, and its one-fold tree is too large to give a concrete reduction. Dropping it would make this a hash-accumulation IVC and is a different project.
- **Choose between L and R.** The owner's decision. Section 7 states it and does not make it.
- **The compiled theorem.** `CompiledTarget` and its three bridging lemmas. It carries the two-field variant, whose interactive half is proved, and the sharing of one permutation by the trees and the transcript, assumption 3.
- **R's equations at a key of 2^20.** Lean's instance has 2^25 equations. R's enlarged circuits are not defined in Lean, and their first sum-check may have rounds of degree 34.
- **The last step's instance.** The final step's fresh instance has not been folded when the run ends, so it is in no pending set. The final verifier must check it directly or take one more certificate. Not specified.
- **Partial pending sets at the end of a run.** Each slot ends with fewer than 65 pending instances. How the set is padded, and how the certificate binds the count of real instances, is not specified.
- **The first hash accumulator.** The first certificate of each slot has no old accumulator. Whether it runs with `l2 = 0` or folds a fixed initial accumulator, and what the decider accepts for it, is not specified.
- **Variant B's binding.** A certificate that ties hashed digits to `A z`, and the exact loss of its forking reduction.
- **Measure before R.** Poseidon2 calls a second, Reed-Solomon encoding over `F_q`, and both steps at a key of 2^20 elements. Section 6 is not a measurement.
- **The step's error at the larger key in R.** v1's step stays within 2^-120 up to a key of 2^21 (read, `SPEC.md`, section 3). Not checked for the two-slot circuits.
- **The decider's witnesses.** 16 MiB in L and up to 64 MiB in R for the refresh slot. Whether they can go under the existing compression.
- **Johnson-radius parameters.** The row no longer fits today's key at the guessed arithmetic. Read ePrint 2025/2110 in full, and count the out-of-domain samples, before relying on it at any key.

## Corrections after review, 2026-12-23

The first draft was reviewed the day it was written. These are the changes.

1. The summary now says that L is not succinct and that its theorem does not use the lattice fold.
2. Rewinding through an interval takes a tree of about 2^7,724 transcripts, not 2^65. The claims that a cap near 8 makes rewinding affordable, and that one fold's extraction is concretely meaningful at 120 bits, are withdrawn.
3. Variant B is 0.91 GiB at rate 1/2, not 36.5 GiB. It is still not chosen, for the two reasons in section 7.
4. The two-field split is marked as resting on Appendix D's sketch. The extractor's cost is equation (18). The padding of 66 instances to 128 is stated.
5. Assumption 4, now 3, says what the cited model and the library's capacity lemmas cover.
6. The union over certificates is priced: 106 bits at 2^20 folds and 96 at 2^30 from a certificate at 120. The refresh slot's period is 4,225 after its first refresh at fold 4,290, not 4,290.
7. The committed size is given for each variant. The prover's hash count includes the new accumulator's tree. The two guessed inputs have ranges, and the Johnson row is marked as within their uncertainty. The rate 1/4 row is repriced. In R every light step runs at the larger key.
8. Section 6 gives a prover-time estimate and labels it as one.
9. Three unspecified cases are listed under Open.
10. Module-SIS under the doubled key is computed for R: about 5.5 bits lost at rank 17.
11. The recommendation is replaced by the choice between L and R as it stands.

## Changes after the Lean development, 2026-12-23

Each claim was checked against the Lean source in `formal/` before it changed.

1. The status says what Lean proves and what it does not. "Proved statement" for L is withdrawn until `CompiledTarget`, the certificate log and the long-run theorem are proved. The long-run claim still rests on `two_slot_additive_fold_knowledge`.
2. The tree reader follows digests, which are part of the rate. Its tree is unique outside a known capacity and a known output's digest (`treeEsc`), not outside capacity collisions alone.
3. Mutual correlated agreement at the unique decoding radius is a theorem and left the assumption list (`ReedSolomon.mutualCorrelatedAgreement_words`). The 222-query fallback at a third of the distance is not needed.
4. The formalised parameters are tabulated in section 2. The first sum-check has rounds of degree 33, not 29. The step takes 123 dummy evaluation claims.
5. The verifier's transcript is counted from Lean's definition and not guessed: 805 calls where the earlier text had 170, and 5,953 calls in all where it had 5,318. The rows of section 5 and the sizes that depend on them are recomputed. The Johnson row no longer fits a key of 2^19 elements.
6. "120 bits" is stated as work over advantage, with the table of section 3. Wording that read as an advantage of 2^-120 is removed. The union over certificates is stated in the same terms.
7. The paper's Theorems 9.1 and 10.3 are no longer cited as support. The section "Findings on the cited paper" says why and lists what the formalisation found.
8. The choice between L and R is listed as open.
