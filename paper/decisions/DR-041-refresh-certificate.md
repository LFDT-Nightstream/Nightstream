# DR-041: A hash certificate at each refresh for long two-slot runs

Status: **Proposed**, 2026-12-23, pending cryptographic review. Nothing here is implemented or proved in Lean. The owner chose this route on 2026-12-23 ("lets go full D") and fixed the refresh at K = 9 balanced ternary children ("9 bits"). The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1). It changes no Lean, no Rust and no vector.

The record marks where each claim comes from. "Read" means the cited paper or file says it, at the section given. "Computed" means `paper/checks/refresh_certificate_costs.py` prints or asserts it. "Derived" means this record argues it and nothing checks it. "Guess" means an estimate with no derivation.

## Summary

The route was posed as a certificate that opens the refreshed accumulator, its K = 9 children, through a hash. That certificate does not give the goal, and the record says why with numbers. The certificate that does give it commits something else: the step witnesses that were folded into the slot since its last refresh, as field values. With that certificate the long-run theorem no longer uses the lattice fold. This is the main finding and the owner should read it before the costs.

| | |
|---|---|
| Committed at a refresh | The 65 step witnesses folded into the slot since its previous refresh, each a vector of field columns, Reed-Solomon encoded and interleaved in one Merkle tree |
| Checked | One step of hash-based accumulation (WARP, ePrint 2025/753) of those 65 instances into a hash accumulator that the slot carries |
| Extractor | Reads each tree from the permutation queries, once. No rewinding |
| Cost in the refresh circuit | About 5,318 Poseidon2 calls, 797,700 columns, at 120 bits with proved coding bounds. The circuit grows from 285,568 to about 1.17 million columns and needs a key of 2^20 ring elements (computed) |
| Cheapest variant that fits today's key | Do not verify the certificate in the circuit. Carry the accumulation proofs to the final verifier, about 0.34 MB a refresh (computed) |
| K | 9. The certificate does not touch the children, so K does not enter its cost |

## Problem

- **The long-run theorem rests on an assumption that the known proof contradicts in spirit.** `knowledgeSound_of_additive_fold` takes `two_slot_additive_fold_knowledge`: every fold has an extractor that costs its prover plus a fixed overhead. The only known extractor of a fold rewinds its prover (`TwoAccumulator.refresh_tree_extract`, `TwoAccumulator.chain_extract`), and a rewinding extractor is not additive (read, ePrint 2012/095, Remark 6.3).
- **Rewinding multiplies.** To open the input of fold i an extractor needs two openings of its output at two challenges. Each of those needs two openings of the next fold. Sixty-five folds between two cuts need 2^65 runs of the prover (derived; no better tree is known).
- **An extractor can only read what the verifier forces the prover to hash.** A fold puts the commitment `A z` into the transcript, not `z`. Nothing in a query log gives `z` back from `A z` (derived).

## What others do

- **Straight-line extraction makes recursion additive.** A proof-carrying-data scheme built from an argument with a straight-line extractor has the argument's error, and its extraction time is the number of nodes times one extraction (read, ePrint 2023/1646, Theorem 1). This holds for a relativized argument, one that proves statements about its own oracle.
- **No such argument exists for a random oracle.** Relativized succinct arguments in the random-oracle model do not exist (read, ePrint 2024/728, abstract and Section 1.1). Valiant's first construction used a model in which the hash is sometimes an oracle and sometimes a circuit, and the standard model does not suffice under mild conditions (read, ePrint 2022/542, abstract).
- **What deployed recursive hash systems rely on.** Idealize the scheme as one whose proofs carry their oracle traces in the clear, which the verifier checks against the oracle. That scheme is not succinct, has a proof, and is conjectured to capture the deployed one (read, ePrint 2023/1646, Sections 1.1.2 and 6.3, Construction 6.8).
- **Hash-based accumulation.** WARP accumulates instances of polynomial equation systems, which include CCS, with a Merkle tree over any linear code. Its accumulation verifier opens `(1 + l2) t` Merkle paths for `l2` old accumulators, its decider is linear, its extractor is straight-line by erasure correction, and depth is unbounded (read, ePrint 2025/753, Theorems 1, 9.1 and 10.3, Table 1). Its Fiat-Shamir is the duplex sponge of ePrint 2025/536, the one this library models.
- **A model instead of a mechanism.** In the open-and-sign random-oracle model a query carries the opening of each commitment and the oracle signs its answer. HyperNova then has a straight-line extractor for polynomial depth with no change to the protocol (read, ePrint 2025/1663, abstract and Section 1.1). The price is a model that is harder to instantiate. The certificate below makes the prover hash for real what that model assumes.

## Decision

### 1. What is committed

A fresh instance of a step circuit is a CCS over `F_q` with a public input `x` and an assignment `v` of field values to its columns (`SPEC.md`, section 2.1). Call the fresh instances folded into slot s since its previous refresh, with the one folded at this refresh, the slot's **pending set**. It has 65 members at a cap of 64, all of one circuit kind, since a slot folds one kind.

At a refresh of slot s the prover commits the pending set:

1. Pad each assignment `v_i` to `k = 2^17` columns for the light kind, or the next power of two above the refresh circuit's columns for the refresh kind.
2. Encode each with a Reed-Solomon code `C` over `F_q` of rate 1/16, on `n = 16 k` points of a geometric progression. The field has no large power-of-two subgroup: `q - 1 = 2^2 * 11 * 137 * 547 * 5594472617641` (computed). So the code cannot be folded as FRI folds it, and encoding goes by Bluestein's method (derived).
3. Build one Merkle tree with `n` leaves. Leaf `j` is the sponge hash of the 65 symbols at position `j`, 6 permutation calls. A node hashes three children of 4 elements each, one call at rate 12 (computed). The sponge is DR-008's duplex under two new tags, one for leaves and one for nodes.

The committed object is 65 codewords of `2^21` symbols for the light slot, 1.02 GiB, and of `2^24` for a refresh circuit of `2^20` columns, 8.12 GiB (computed). The second happens once in about 4,290 folds.

The children are not committed by hash. Section 5 says why.

### 2. How the commitment is bound

It is not bound to the Ajtai commitment. The certificate proves the CCS on the hashed assignments directly.

Each slot carries a **hash accumulator** beside its lattice accumulator: a Merkle root of one codeword over the challenge field, an evaluation claim on it, and a claim of the folded equation system, as WARP's accumulation relation (read, ePrint 2025/753, Definition 5.7 and Construction 10.4). The slot digest absorbs it.

The certificate is one WARP accumulation step with `l1 = 65` fresh instances and `l2 = 1` old accumulator. The verifier reads the 65 public inputs, the new root and the old accumulator, runs the two sum-checks of Construction 9.4, and opens `t` leaves of the new tree and `t` leaves of the old accumulator's tree. It does not read the CCS matrices. The decider reads them once, at the end of the run, on the accumulated witness.

The 65 public inputs reach the refresh circuit through a **pending digest**: each step absorbs the previous instance's public input into a running hash that the state hash binds, one more permutation call a step (derived).

An extractor gets the exact assignments, not close ones. The Merkle tree fixes a word within the unique decoding radius of one codeword, and erasure correction returns that codeword's message (read, ePrint 2025/753, Section 2.7).

### 3. The extractor

It indexes the adversary's permutation queries once. For each certificate it walks the tree from the root, recovering each node's children from the query whose answer has that capacity (`backTrack_after` is the library's form of this step for one sponge). It corrects erasures in each of the 65 columns and outputs the assignments. From each assignment it reads the step's state and application witness.

For a run of n folds the schedule gives at most `n / 66 + n / 4290 + 2` certificates, the last two at the end of the run (derived from the schedule table of `formal/ProtogaLattice/Claims/README.md`). With Q queries, the cost is

    T(n) = index(Q) + (n / 66 + n / 4290 + 2) * (walk(n_code) + 65 * correct(k))

with `index(Q) = O(Q log Q)`, `walk` linear in the code length and `correct` the erasure correction of one codeword. It adds over the run and does not depend on the prover's running time (derived, in the shape of ePrint 2023/1646, Theorem 1).

One accumulation has straight-line knowledge error at most `(Q + log l + log n + 4) / 2^lambda` plus a Merkle term and a sponge term, both `O(Q^2 / q^4)` at capacity 4 (read, ePrint 2025/753, equation (17); `capCollision_le` is the library's capacity bound). Over a run this record takes the union bound, the number of certificates times that. A direct round-by-round count should give one such term for the whole run (guess, from ePrint 2023/1646, Theorem 1).

### 4. The interval

The certificate covers the whole pending set and not the refreshed accumulator.

- **Opening only the accumulator leaves the light folds to rewinding.** The children give an opening of the slot at depth 64. The 64 fresh witnesses folded before it, and the one folded at the previous refresh, are still behind 65 challenges. Their extraction costs 2^65 prover runs for each interval, so a run of n folds costs about `(n / 65) * 2^65` runs (derived). That adds across intervals and is useless inside one.
- **The accumulator does not contain the fresh witnesses.** A slot at depth 64 holds coefficients within 9,841, under 14 bits each. Sixty-five ternary witnesses on the same lanes hold 65 digits each (derived). So they must be hashed themselves.
- **They are hashed late, in one tree.** A commitment made at each step would need its own `t` openings at the refresh, 64 trees where one suffices (derived). One tree at the refresh costs the same as opening the children would.
- **A late commitment cannot use the folds' sum-checks.** Those drew their points before the tree existed. So the certificate proves the CCS again on the hashed assignments. Once it does, it needs nothing from the lattice side.

### 5. Cost in the refresh circuit

One Poseidon2 call costs 150 columns. A column takes 41 lanes, so a key of 2^19 ring elements holds 818,400 columns and leaves 3,552 calls beside today's refresh circuit (computed). The verifier opens two trees of 16 ternary levels, 39 calls a query.

| Coding bound | Bits | Queries t | Calls | Columns added | Refresh circuit | Column exponent | Key |
|---|---:|---:|---:|---:|---:|---:|---|
| Unique decoding, rate 1/16 | 120 | 132 | 5,318 | 797,700 | about 1,173,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/16 | 100 | 110 | 4,460 | 669,000 | about 1,045,000 | 20 | 2^20 elements |
| Unique decoding, rate 1/4 | 120 | 177 | 6,365 | 954,750 | about 1,330,000 | 21 | 2^20 elements |
| Johnson radius, rate 1/16 | 120 | 63 | 2,627 | 394,050 | about 770,000 | 20 | 2^19 elements |

All four rows are computed, with two inputs that are not. The transcript's 170 calls and the 90,000 columns of field arithmetic are guesses. The Johnson row needs mutual correlated agreement of Reed-Solomon codes up to the Johnson radius. WARP states it as a conjecture (read, ePrint 2025/753, Section 2.9). ePrint 2025/2110 outlines a proof (abstract only read). The agreement up to capacity is false (read, ePrint 2025/2046, abstract), so no row uses it.

- **It fits 2^25 rows.** It does not fit today's key at proved bounds. The refresh circuit quadruples and the key doubles to 2^20 ring elements. Module-SIS at that width is not estimated here.
- **The challenge field must grow for 120 bits.** WARP needs `|F| >= 2^lambda * l * n / 2` in the unique decoding regime (read, ePrint 2025/753, equation (12)). Over `E = F_q^2` that gives at most 98 bits, and over a degree-4 extension 226 (computed). The certificate draws its challenges from a degree-4 extension. The fold's own challenges stay in `E`.
- **The prover.** One certificate hashes 13.6 million calls for the light slot and 109 million for the refresh slot (computed), encodes 65 codewords without a fast transform, and runs WARP's prover. The refresh step also commits a witness four times as wide. None of this is measured.
- **The final proof.** The decider needs each slot's accumulated witness over the degree-4 extension: about 4 MiB for the light slot and 32 MiB for the refresh slot at 2^20 columns (computed). It re-encodes them and rebuilds two trees.
- **The light circuit** gains one call for the pending digest, and both circuits share the larger column exponent (DR-020, section 1).

### 6. Variants

| | Commits by hash | In the circuit | Extractor for n folds | Proves | Verdict |
|---|---|---|---|---|---|
| A | The 9 children, hashed whole by the circuit | 629,146 calls, 94 million columns (computed) | `(n / 65) * 2^65` runs | An exact opening of each refreshed accumulator | Does not fit, and does not cover the light folds |
| O | The 9 children in a code, opened at the sum-check point | About the same as R | `(n / 65) * 2^65` runs | The same opening | Fits like R, misses the goal |
| B | Every Ajtai witness of the interval, 73 coefficient vectors | About the same as R | Additive | Openings of every commitment. The CCS then follows from the folds by a forking reduction to Module-SIS, with a square-root loss (derived) | 2.45 billion coefficients, 36.5 GiB at rate 1/2 for each refresh (computed). Not practical |
| R | The 65 step assignments as field columns | 5,318 calls, 797,700 columns at 120 bits | Additive, `T(n)` above | The CCS of every step, in the ideal model, with the transfer of section 7 assumed | **Recommended as the target** |
| L | The same | 1 or 2 calls a step. The accumulation proofs go to the final verifier | Additive, `T(n)` above | The same, with no transfer assumed | **Recommended first.** Proof grows by 0.34 MB a refresh, 5.3 kB a step (computed) |

L and R share the certificate, the extractor and the theorem of section 7. L fits today's circuits and key. R is succinct. Build L, prove its theorem, then decide on R with measured numbers.

## Security argument

**Assumptions, all of them.**

1. **Ideal permutation.** Poseidon2 is a uniform permutation of `F_q^16`, queried forwards and backwards, with at most Q queries (TRUST's existing assumption for the sponge).
2. **Coding bound.** Mutual correlated agreement of the Reed-Solomon code within the unique decoding radius, with error `n / |F|`. This is a theorem (read as cited in ePrint 2025/753, Section 2.9, from ePrint 2020/654; not read at the source).
3. **WARP's analysis.** Round-by-round knowledge soundness of its two reductions, and its compilation with Merkle trees and the duplex sponge (ePrint 2025/753, Theorems 5.8, 9.1 and 10.3). Read in statement, not checked in proof. It is a 2025 preprint.
4. **One permutation for two oracles.** WARP's theorem has a random function for the tree and a permutation for the transcript. Here both are DR-008's sponge on one permutation under different tags. That the tags separate them, with a loss of `O(Q^2 / q^4)`, is derived here and not proved.
5. **Collision resistance of the state hash as a function.** The pending digest and the state hash are computed by the circuits, so the argument cannot treat them as an oracle. Two inputs with one hash count as a valid extraction, as in the present theorems.
6. **For R only: the transfer.** Section 7.

No assumption concerns Module-SIS, and none asserts an extractor.

**Statement for L (derived).** Fix both step circuits and the application. Over a uniform permutation and the prover's coins, the probability that the final verifier accepts a claim of n folds and the extractor's output is neither the witnesses of a valid run nor two inputs with one state hash is at most the number of certificates times the error of section 3.

**Sketch.** The decider accepts each slot's last hash accumulator. Walk each slot's accumulations backwards. At each, WARP's straight-line extractor returns 65 assignments that satisfy the CCS at their public inputs and an old accumulator that the decider would accept, or the bad event of its round-by-round analysis has occurred. Every fresh instance of the run is in exactly one pending set, so every step has a satisfying assignment at its public input. The pending digests bind those public inputs to the state hashes, and each assignment contains the previous state and its hash. Chaining them gives the run or a collision.

## 7. The model gap

The step circuits evaluate Poseidon2 as rows. The argument needs the permutation to be an oracle whose queries the extractor sees. No circuit computes an oracle, so no statement about the deployed recursive scheme holds in the ideal model (read, ePrint 2024/728).

- **L has the ordinary gap.** Its certificates are checked outside every circuit. Its theorem is about a scheme whose certificate oracle is ideal and independent of the function the circuits compute. Deployment uses Poseidon2 for both, under different tags. This is the random-oracle methodology, with the caveat that the proved statements mention the function that instantiates the oracle.
- **R has the recursion gap.** What is proved in the ideal model is the theorem for R's trace-carrying idealization: every permutation call that a refresh circuit makes to check a certificate is exported with the proof, and the final verifier checks each against the oracle (the construction of ePrint 2023/1646, Section 6.3). That scheme is not succinct. The heuristic step is the claim that the deployed R, which exports nothing, is no easier to attack than its idealization. It cannot be proved, and it is the claim every deployed recursive hash-based system makes.

What the route buys over the present state: the unproved premise changes from "every fold has an additive extractor", which no known technique supports, to "the ideal-model extractor, which is additive, transfers to Poseidon2". For L the premise disappears.

## What this supersedes

- **`two_slot_additive_fold_knowledge`.** L's theorem does not take it. R's takes the transfer of section 7 in its place.
- **`knowledgeSound_of_additive_fold`.** Replaced by the theorem of the Lean target. Its induction, `additive_chain`, is the shape R's conditional theorem reuses.
- **`two_slot_fold_tree_coverage`.** Not discharged. It asks for rewinding trees of the lattice fold. The long-run theorem stops needing it.
- **`two_slot_trace_coverage`.** Not discharged and not dischargeable by this route as stated. Its prover is a machine on a seed and a tape with no oracle, and its reader is the earlier coin-based one. A straight-line extractor needs an oracle model. The Lean target states coverage again over the certificate reader in the permutation model, where it is provable.
- **The lattice fold.** Not removed. With the certificate it carries no part of the long-run theorem. It still gives the tree extraction of one fold under Module-SIS with no ideal model. Whether to keep it is the owner's decision, listed under Open.

## The Lean target

The model is the library's: `OracleComp` over `PermQuery`, a uniform permutation counted over all permutations, `PermEscapes` and `card_permEscapes_le` for bad events, `capCollision_le` for capacities and `backTrack_after` for reading a sponge's input from a trace. The oracle is not programmed anywhere, and no theorem here needs it to be.

Shape of the theorem for L, in words. For `X` a two-slot instance with a certificate log, sound step circuits, a cap of at most 64, and a prover that is an oracle computation with at most Q queries whose output is a claim of at most n folds and a final proof: the share of permutations and coins on which the verifier accepts and the reader's output from the trace is not a valid extraction is at most `certs n * accError Q + collisionError Q`. The reader is one fixed function of the trace and the proof. Its cost is stated as a count of trace lookups and field operations, linear in the number of certificates.

Units, in dependency order. Each ends in `lake build --wfail`.

1. **Merkle tree on the sponge.** Commit, open and check as oracle computations with ternary nodes, and their query counts.
2. **Tree reader.** From a trace and a root, the unique tree outside capacity collisions, and the bound on a verified opening that the reader's tree does not contain.
3. **Codes.** Linear codes with distance and erasure correction, the Reed-Solomon instance over `F_q`, interleaving. Mutual correlated agreement enters as a named hypothesis with its citation.
4. **The CCS as an equation system on columns.** That an assignment satisfying it gives what `StepSound` asks of a lane witness.
5. **The accumulation relation and both reductions**, with completeness.
6. **Round-by-round knowledge soundness** of the reductions under unit 3's hypothesis. This is the largest unit and a formalization of a recent paper.
7. **Compilation in the permutation model**: straight-line knowledge soundness of one accumulation, with the error of section 3.
8. **The certificate log**: pending digest, hash accumulators in the slot digest, the final verifier, and the theorem for L.
9. **R's idealization**: exported traces, its theorem, the transfer as a named proposition, and R's conditional theorem.
10. **The refresh circuit with the accumulation verifier**: rows, size, soundness and completeness, at the chosen parameters.
11. **Claims and status pages.**

Units 1 to 8 give L. Units 9 and 10 give R.

## Ways this could be wrong, for a reviewer

Ranked by how much would fall.

1. **The premise that the certificate should replace the fold's role.** If the owner needs the long-run guarantee to rest on Module-SIS, this design does not provide it, and variant B's numbers say the alternative is not practical. Attack the claim in section 4 that a late commitment cannot reuse the folds' sum-checks without a forking loss.
2. **WARP's theorem, and its use here.** A 2025 preprint, read in statement only. Check Theorem 9.1's field condition, the extension-field variant of its Appendix D, which this record did not read, and whether its relation takes a CCS of degree 7 with public inputs as used.
3. **One permutation for the tree and the transcript.** Assumption 4 is a new claim. A cross-tag collision or a backward query into a node could give a tree the reader cannot follow.
4. **The pending set.** That every fresh instance lies in exactly one pending set, including the instance folded at a refresh, the first interval, and the two sets left at the end of a run. An instance in no set is an unchecked step.
5. **Late commitment and the public inputs.** The public inputs are fixed by the pending digest before the tree. Check that nothing else the certificate proves depends on a value drawn before the tree existed.
6. **The transfer for R.** Uninstantiability results for the random-oracle methodology apply. The circuits evaluate the very function the proof treats as an oracle.
7. **The cost table.** The arithmetic and transcript counts are guesses. The sizes are for the refresh circuit of `TwoAccumulator.refresh_step_size_nine` with no application block. A real block moves the Johnson row over the key's limit.
8. **Encoding without a fast transform.** The prover's time for 65 codewords is unmeasured and could dominate a refresh.
9. **The union bound over certificates** may be loose by the number of certificates, or the tighter count may fail for accumulation.

## Open

- **Keep the lattice fold or drop it.** With the certificate it is a second, independent argument for bounded depth. Dropping it would make this a hash-accumulation IVC and is a different project.
- **Measure before R.** Poseidon2 calls a second, Reed-Solomon encoding over `F_q`, and the refresh step at a key of 2^20 elements.
- **Module-SIS at 2^20 elements** and κ = 17, if R goes ahead with proved bounds.
- **The decider's 32 MiB.** Whether the accumulated witness can go under the existing compression.
- **Johnson-radius parameters.** Read ePrint 2025/2110 in full before relying on the row that fits today's key.
- **A smaller cap.** Variant O at a cap of c costs `2^(c + 1)` runs an interval. At a cap near 8 it is a cheaper, weaker alternative that keeps Module-SIS load-bearing.
