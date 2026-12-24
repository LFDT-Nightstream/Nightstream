# DR-041: A hash certificate at each refresh for long two-slot runs

Status: **Proposed**, 2026-12-23, pending cryptographic review. Nothing here is implemented in Rust. Lean proves the long-run theorem for one variant, L, in which the final verifier checks every certificate. For variant R, whose refresh circuit verifies a certificate, Lean proves knowledge soundness of an ideal scheme and, for the deployed scheme, step-circuit soundness, completeness on Poseidon2, a bound on the calls of one final verification and a bound on the size of an accepted final proof. It proves no probability statement for the deployed scheme. The owner chose this route on 2026-12-23 ("lets go full D"), fixed the refresh at K = 9 balanced ternary children ("9 bits"), and fixed the certificate's column exponent at 19. The choice between variants L and R is open, and this record does not make it. The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Read" means the cited paper or file says it, at the section given. "Lean" means the named declaration in `formal/` proves it. "Computed" means `paper/checks/refresh_certificate_costs.py` prints or asserts it. "Estimate" means a computed or scaled figure that no Lean theorem covers. "Derived" means this record argues it and nothing checks it.

## Summary

The route was posed as a certificate that opens the refreshed accumulator, its K = 9 children, through a hash. That certificate does not give the goal. The certificate that does give it commits something else: the witnesses of 65 steps of one step circuit, as field values. It proves the step circuit on those values directly.

- **Variant L is proved and is not succinct.** The final proof carries every certificate, and the final verifier checks every one. Its work is linear in the run. Lean proves knowledge soundness and completeness of this verifier at v1's sizes (`v1_certified_knowledgeSound_firstFail_of`, `v1_certified_complete_run`).
- **L's theorem uses almost nothing from the lattice fold.** It is knowledge soundness of a hash-based batch proof of the run's steps, carried beside the lattice IVC. From the lattice side it reads one state-hash equation, the depth caps and the bound on the step count.
- **The security of L does not degrade with the number of certificates.** One certificate has 120 bits of work over advantage. A run has about 119 (computed): the proved error pays the step error once for each of the two circuit kinds and does not add over the certificates (Lean, `certified_knowledgeSound_trace_firstFail`). At 2^64 queries the proved bound is below 2^-54 for chains of up to 2^49 certificates a kind (Lean, `v1_certified_advantage_firstFail_of`). The number of certificates enters through the verifier's query count alone.
- **Variant R is proved for its ideal scheme only.** R verifies a certificate inside the refresh circuit, so the final proof holds no exported certificate, and neither the calls of one final verification nor the size of an accepted final proof depends on the run's length. Lean proves knowledge soundness of R's ideal scheme, whose refresh circuits have no verifier block and whose final verifier is given every exported certificate, below 2^-54 at 2^64 queries and at most 2^49 exported certificates a kind (Lean, `V1RIdealSound`). For the deployed scheme Lean proves no probability. It proves that the refresh circuit is sound, that the honest prover is accepted on Poseidon2, that one final verification makes at most 129,153,736 permutation calls with nine children, and that an accepted final proof holds at most 419,573,410 field elements with nine children, about 3.126 GiB (Lean, `RDeployedSound`, `V1RComplete`, `V1RVerifierCalls`, `V1RProofSize`; the bytes computed). The call count is a query bound of the whole final verifier as one computation (Lean, `rAccepts_iff_verifierM`, `queryBound_verifierM`). It counts calls and not the work between them. Knowledge soundness of the deployed scheme is an open proposition that cannot be proved in the model (Lean, `two_slot_recursion_transfer`; section 8). It states that knowledge soundness outright with a free error. The ideal theorem is evidence for it and not a premise.

| | |
|---|---|
| Committed by one certificate | The witnesses of 65 steps of one circuit kind, each a vector of field columns, Reed-Solomon encoded and interleaved in one Merkle tree. Under L: 2^19 columns and 2^23 symbols. Under R: 2^21 columns and 2^25 symbols |
| Checked | One step of hash-based accumulation (WARP, ePrint 2025/753) of those 65 instances into a hash accumulator, one accumulator for each circuit kind |
| Extractor | Straight-line, a function of the permutation queries and the claim (Lean, `certExtractionOf`). Lean proves no bound on its running time |
| One certificate | Under L, extraction fails on at most `(N + 5634) * 2^-120` of the permutations at `N` adversary queries (Lean, `v1Compilers_sound`). Under R the share is `(N + 5922) * 2^-120` (Lean, `rCompiled_sound`). That is 120 bits of work over advantage, not an advantage of 2^-120 |
| A run under L | With at most 2^49 certificates a kind and at most 2^64 queries, failure on less than 2^-54 of the permutations (Lean, `v1_certified_advantage_firstFail_of`). The honest log is accepted at the bound `bound` exactly for runs of at most `66 * bound + floor((bound - 1) / 64)` steps: 1,064,964 at 16,132 and 70,883,737,599 at 2^30 (Lean, `v1_certified_complete_run`, `v1CertRun_values`) |
| L's final verifier | At most `2 * (5634 * bound + 21523360)` permutation calls: 5,634 a certificate and 21,523,360 for each of two deciders (Lean, `v1Compilers_certCalls`). That is 224,822,096 at 16,132 certificates a kind and 12,098,965,919,552 at 2^30 (Lean, `v1CertError_run`, `v1CertFirstError_headline`) |
| R, in the refresh circuit | 5,922 Poseidon2 calls (Lean, `rVerifyCalls`) and a verifier block of 1,053,694 columns (Lean, `rAccVerifier_sized`). The refresh circuit is 1,366,693 columns and 1,374,043 rows on a key of 2^20 ring elements and 2^26 rows (Lean, `rRefresh_sized`) |
| R's deployed final proof | One final verification makes at most 129,153,736 permutation calls with nine children and 129,153,838 with ten, on every claim (Lean, `V1RVerifierCalls`, `V1RVerifierCallsTen`): 129,152,006 for the certificate checks, 637 for the digests on the fixed sponge, and 1,093 or 1,195 for the last fold's verifier. The total is a query bound of one computation that is the whole final verifier (Lean, `rAccepts_iff_verifierM`). An accepted proof holds at most 419,573,410 field elements with nine children and 419,574,638 with ten (Lean, `V1RProofSize`, `V1RProofSizeTen`), about 3.126 GiB at 8 bytes an element (computed). Its certificate part is at most 285,338,912 (Lean, `rFinalElems`), of which the two deciders' witnesses are 285,212,672. It holds no exported certificate, at most one tail certificate a kind and at most 64 pending public inputs a kind |
| K | 9. The certificate does not touch the children, so K does not enter its cost |

## Problem

- **The earlier long-run theorem rests on an assumption that the known proof contradicts in spirit.** `knowledgeSound_of_additive_fold` takes `two_slot_additive_fold_knowledge`: every fold has an extractor that costs its prover plus a fixed overhead. The only known extractor of a fold rewinds its prover (`TwoAccumulator.refresh_tree_extract`, `TwoAccumulator.chain_extract`), and a rewinding extractor is not additive (read, ePrint 2012/095, Remark 6.3).
- **Rewinding multiplies, and from a large base.** The extraction of one fold is special soundness on a tree. One step's tree has `2^38 * 3 * 9^25` leaves, about 2^118.83 (read, `SPEC.md`, `/knowledge_errors/step_tree_size`, for v1's step. `LightTree` in `formal/ProtogaLattice/Proofs/IVC/Scheme/TwoSlotFoldKnowledge.lean` has the same arities, and `RefreshTree` has more). A tree of a run has such a tree below each leaf of the fold before it, so the leaf counts multiply (derived). Two folds need 2^237.7 accepting transcripts, and the 65 folds between two cuts need 2^7,724 (computed).
- **An extractor can only read what the verifier forces the prover to hash.** A fold puts the commitment `A z` into the transcript, not `z`. Nothing in a query log gives `z` back from `A z` (derived).

## What others do

- **Straight-line extraction makes recursion additive.** A proof-carrying-data scheme built from an argument with a straight-line extractor has the argument's error, and its extraction time is the number of nodes times one extraction (read, ePrint 2023/1646, Theorem 1). This holds for a relativized argument, one that proves statements about its own oracle.
- **No such argument exists for a random oracle.** Relativized succinct arguments in the random-oracle model do not exist (read, ePrint 2024/728, abstract and Section 1.1). Valiant's first construction used a model in which the hash is sometimes an oracle and sometimes a circuit, and the standard model does not suffice under mild conditions (read, ePrint 2022/542, abstract).
- **What deployed recursive hash systems rely on.** Idealize the scheme as one whose proofs carry their oracle traces in the clear, which the verifier checks against the oracle. That scheme is not succinct, has a proof, and is conjectured to capture the deployed one (read, ePrint 2023/1646, Sections 1.1.2 and 6.3, Construction 6.8).
- **Hash-based accumulation.** WARP accumulates instances of polynomial equation systems, which include CCS, with a Merkle tree over any linear code. Its accumulation verifier opens `(1 + l2) t` Merkle paths for `l2` old accumulators, its decider is linear, its extractor is straight-line by erasure correction, and depth is unbounded (read, ePrint 2025/753, Theorems 1, 9.1 and 10.3, Table 1). Its theorem is in a model with two independent oracles: a random function for the Merkle tree and an ideal permutation for the duplex sponge of ePrint 2025/536 (read, ePrint 2025/753, Section 10.2).
- **A model instead of a mechanism.** In the open-and-sign random-oracle model a query carries the opening of each commitment and the oracle signs its answer. HyperNova then has a straight-line extractor for polynomial depth with no change to the protocol (read, ePrint 2025/1663, abstract and Section 1.1). The price is a model that is harder to instantiate. The certificate below makes the prover hash for real what that model assumes.

## Decision

Route D: a hash certificate for every 65 steps of a circuit kind, at K = 9 children and column exponent 19. Sections 1 to 3 describe the certificate as Lean defines it. Section 7 gives the two variants that use it.

**Why 19.** A certificate commits a step's whole assignment, one field value a column, so the code's message length must hold the larger step circuit. The refresh circuit at K = 9 has 285,568 columns (Lean, `TwoAccumulator.refresh_step_size_nine`). `2^18 = 262,144 < 285,568 <= 2^19 = 524,288` (computed), so 19 is the least exponent that fits. The layout with its public columns and inputs places the application block from column 302,317, also within 2^19 (Lean, `V1TwoSlotRefreshStepSize`). An earlier Lean instance was padded to exponent 21. The owner moved it to 19.

### 1. What is committed

A fresh instance of a step circuit is a CCS over `F_q` with a public input `x` and an assignment `v` of field values to its columns (`SPEC.md`, section 2.1). The public input is the step's input state hash and its output state hash, 4 elements each (Lean, `v1Steps_verifyCalls`).

Each circuit kind, light and refresh, has its own chain of certificates. A certificate holds 65 steps of its kind (Lean, `Certificate`, `CertLog`). For one certificate the prover commits the 65 assignments:

1. Each assignment has `k = 2^19` columns, for both kinds. Lean commits the light circuit at the same exponent as the refresh circuit (`v1Compilers`), since both circuits share one CCS layout (read, DR-020, section 1).
2. Encode each with a Reed-Solomon code `C` over `F_q` of rate 1/16, on the `n = 2^23` points `2^j`, which are distinct (Lean, `v1StepPoints_injective`, `v1StepCode`). The field has no large power-of-two subgroup: `q - 1 = 2^2 * 11 * 137 * 547 * 5594472617641` (computed). So the code cannot be folded as FRI folds it, and encoding goes by Bluestein's method (derived).
3. Build one Merkle tree of arity 3 and height 15, the least height with `3^h >= 2^23` (Lean, `v1Compiled_freshLeaves`, `v1TreeHeight_least`). Leaf `j` is the sponge hash of the 65 symbols at position `j`, 6 permutation calls. A node hashes three children of 4 elements each, one call at rate 12 (Lean, `v1Compiled_pathCalls`). The tree has `3^15` leaves, and the leaves past the word's end hold zero rows (Lean, `SpongeTree.commitM`). The sponge is DR-008's duplex, with a capacity tag for the leaves and one for the nodes of each tree (`V1Tags`).

The 65 codewords of one certificate take 4.06 GiB (computed).

**When a certificate is made.** The honest prover packs each kind's steps 65 a certificate in the order of the run, and fills the last set by repeating its last member (Lean, `packed`, `certified_complete`). At v1's cap of 64 the schedule has period 4,225 from step 65: 4,160 light steps and 65 refresh steps (Lean, `stepKind_v1`, `kindCount_refresh_v1`). So a light certificate fills once for each refresh of the light slot, and a refresh certificate fills once a period (derived from those counts). The theorems do not depend on this timing. The verifier accepts any log in which every step is covered.

The children are not committed by hash. Section 4 says why.

### 2. How the commitment is bound

It is not bound to the Ajtai commitment. The certificate proves the CCS on the hashed assignments directly.

Each chain carries a **hash accumulator**: a Merkle root of one codeword over the challenge field, an evaluation claim on it, and a claim of the folded equation system, as WARP's accumulation relation (read, ePrint 2025/753, Definition 5.7 and Construction 10.4. Lean, `fieldsAccRelation`).

A certificate is one WARP accumulation step with `l1 = 65` fresh instances and `l2 = 1` old accumulator. The verifier reads the 65 public inputs, the new root and the old accumulator, runs the two sum-checks of Construction 9.4, and opens `t = 132` leaves of the tree of the fresh words and 132 leaves of the old accumulator's tree. It does not open the new accumulator's tree: its decision reads no symbol of the new word (Lean, `StepAccepts`). It does not read the CCS matrices. The decider reads them once, at the end of the run, on the accumulated witness.

**How a certificate is tied to the run** (Lean, `CertLog.Binds`). The log lists the public input of every step in order. The final verifier checks four things that need no permutation call: the log has as many steps as the claim, each step's output state hash is the next step's input state hash, the last step's output is what the last fresh instance of the lattice IVC carries, and each step's public input sits in a named certificate at a named place. An earlier draft of this record proposed a running "pending digest" of the public inputs. It is not used: the public inputs already chain through the state hash, and L's verifier reads all of them.

Three cases that the earlier draft left open are fixed in the Lean definition (`Spec/IVC/Scheme/TwoSlotCertificate.lean`):

- **The last step's instance** is a step like any other, and the log must cover it.
- **A set of fewer than 65 steps** is filled by repeating one of its members. No count of real instances is bound, because coverage is checked for each step.
- **The first accumulator** of a chain is part of the log and is not checked. Soundness walks back from the decider and never reads it.

**Padding to powers of two.** Theorem 9.1 takes `l`, `n`, the number of rows and `1 + s + t` as powers of two, where `s` counts out-of-domain samples. Remark 9.3 lifts this with dummy claims (read, ePrint 2025/753, Theorem 9.1 and Remark 9.3). The 66 instances pad to 128. Inside unique decoding there are no out-of-domain samples, so with `t = 132` the step takes `s = 123` dummy evaluation claims and `1 + 123 + 132 = 2^8` (Lean, `v1ShiftPadding`).

**Two fields.** The witnesses and their codewords are over `F_q`. The challenges, and each hash accumulator's codeword, are over an extension `K`. This split rests on Appendix D of ePrint 2025/753, which is a sketch and states no theorem for the adapted scheme (read). Lean proves the theorem for it: fresh words over `F_q`, challenges and accumulator words over `K`, and an extractor that returns fresh witnesses over `F_q` (`step_restore_sound`, `Extracts`). The sketch omits one step, that a codeword of the extension code within the distance of a lifted word is itself the lift of a codeword (`LinearCode.eq_liftWord_of_hammingDist_lt`). Agreement is needed for the extension code, with challenges in `K` (`ReedSolomon.mutualCorrelatedAgreement_words_extend`).

An extractor gets the exact assignments, not close ones. The Merkle tree fixes a word within the unique decoding radius of one codeword, and erasure correction returns that codeword's message (read, ePrint 2025/753, Section 2.7).

#### Parameters at v1

Every row is a Lean definition or theorem in `formal/tests/V1/`, and the script asserts the same numbers.

| Quantity | Value | Lean |
|---|---|---|
| Base field | `q = 2^64 - 59` | `Params.v1Modulus` |
| Challenge field `K` | `q^4` elements: any field with linear coordinates of length 4 over `F_q` | `card_v1Challenge` |
| Code | Reed-Solomon of rate 1/16, message length `2^19`, length `2^23`, extended to `K` | `v1StepCode` |
| Distance and radius | 7,864,321 and 3,932,160, the largest `e` with `2 e` below the distance | `v1StepRadii` |
| System | `2^25` equations of degree at most 7, for each step circuit | `v1StepSystemDegree` |
| Claims | `l1 = 65` fresh, `l2 = 1` old, among `2^7` | `v1StepParams` |
| Opened positions | `t = 132`, the least `t` whose miss `((n - e - 1) / n)^t` is at most 2^-120 | `v1ShiftHalf`, `v1ShiftBiased` |
| Degree of a round of the first sum-check | 33, which is `1 + max(23 + 1, 25 + 7)` | `v1SumCheckTerms`, `v1FirstRoundDegree` |
| Trees | arity 3, height 15, digests of 4 elements | `v1Compiled`, `v1TreeHeight_least` |
| First squeeze | 6,532 field elements over 545 blocks | `v1Compiled_headSize`, `v1Blocks` |
| Squeeze after the first sum-check | 164 field elements over 14 blocks | `v1Compiled_midSize`, `v1Blocks` |
| A path | 21 calls in the fresh tree, 16 in the accumulator's tree | `v1Compiled_pathCalls` |
| Verifier's permutation calls | at most `(69 kappa + 467) / 12 + 5550` rounded down, for `kappa` public input elements, on every proof. 5,634 at the 8 public elements of a step circuit | `v1Compiled_verify_queryBound`, `v1VerifyCalls_state` |
| Decider's permutation calls | 21,523,360 for each chain: `3^15` leaf hashes and `(3^15 - 1) / 2` node hashes | `v1Compilers_decideCalls` |
| Schedule | period 4,225 from step 65 at the cap of 64 | `stepKind_v1` |

The first squeeze is long because each of the 65 fresh instances draws its own zero-check point of 25 coordinates in `K`.

### 3. The extractor

It follows WARP's. For each certificate it rebuilds the prover's moves from the query trace, reads the trees, and corrects erasures in each of the 65 columns (read, ePrint 2025/753, proof of Theorem 10.3). From each assignment it reads the step's state and application witness.

In Lean the extractor is built from three functions, with no search and no rewinding.

- **The tree reader follows digests.** A node's digest is the first 4 elements of the rate of a permutation output. For a digest, the reader finds the pair in the trace whose output has it, then follows the calls back to the tree's tag in the capacity to recover what was hashed (`readVec`, `SpongeTree.readTree`). It is right on a trace with neither of two events: a fresh answer whose capacity is already known (`capEsc`), or a fresh answer whose rate has the digest of a known output (`digEsc`). `treeEsc` is their union.
- **The step's extractor** is Construction 9.5 (`stepExtract`). It corrects erasures in every row on the positions where the new accumulator's codeword has the symbol of the fold, then decodes. At v1 the corrector is interpolation through the first `k` kept symbols (`v1StepCorrector`, `ReedSolomon.correct`).
- **The run's extractor** applies the step's extractor to each certificate of a chain from the last to the first (`extractChain`), reads each step's input and output from its assignment, and walks the run backwards from the claimed final state (`certExtraction`). `certExtractionOf` is the same function with every permutation answer taken from the trace. It is given the trace and the claim and nothing else, and the two agree on an accepted claim (`certExtraction_eq_certExtractionOf`).

**No efficiency bound is proved.** The extractor is a definition that Lean compiles: `stepExtract`, `extractChain`, `certExtraction` and `certExtractionOf` use no classical choice, and `basePart` is a fixed coordinate of the challenge field's coordinates. Only its parameters may be non-constructive: the erasure corrector, the base code's decoder, the compiled steps and the field operations of `K`. At v1 the compiled steps are still marked noncomputable, so the v1 instance is not compiler-checked end to end. Lean proves that the extractor is a fixed function of the trace and the claim, and proves nothing about its running time. The cost bound is the open proposition `OpenCost.two_slot_certificate_extractor`. The paper bounds the extraction time of one accumulation by an expression that is quadratic in the adversary's queries (read, ePrint 2025/753, equation (18)). This record takes no figure from that bound.

**What "120 bits" means.** It is a ratio of work to advantage. No statement here gives an advantage of 2^-120.

- **One step as an interactive game** (Lean, `step_restore_sound`, `v1_step_restore_sound`). Against a prover that asks for at most `n` challenges of the step's state-restoration game and then names a path, extraction fails with probability at most `n * 2^-120`. Hypotheses at v1: `K` has `q^4` elements and the system has degree at most 7. A draw of that game is not a permutation query.
- **One certificate over one permutation** (Lean, `compiled_sound`, `v1_compiled_sound`). Every adversary of at most `N` forward and backward permutation queries outputs a statement, a new accumulator and an accepted proof from which extraction fails on at most a `soundError` share of the permutations, evaluated at `N` plus the verifier's own calls. At v1 `soundError` at `N` queries is at most `N * 2^-120` for `N <= 2^123` (`v1SoundError_le_work`) and is above that at `2^124` (`v1SoundError_exceeds`). The one hypothesis at v1 is the system's degree, at most 7, which holds of both step circuits (`v1Compilers_sound`).

| Permutation queries `N` | `soundError` at v1 | The script's value of the bound `N * v1SoundRate N` |
|---:|---|---|
| 2^56 | below 2^-64 | 2^-64.45 |
| 2^64 | below 2^-56 | 2^-56.45 |
| 2^80 | below 2^-40 | 2^-40.45 |

The middle column is Lean (`v1SoundError_tolerates`). The last column is computed from Lean's definition of `v1SoundRate`, which bounds `soundError` (`v1SoundError_le`). The largest term is the squeeze that yields the 132 positions: at 2^64 queries it is between 2^-57 and `3/4 * 2^-56` (`v1SqueezeTerms`). The others at 2^64 queries are below 2^-117 for the first squeeze and 2^-126 for a round (`v1SqueezeTerms`), and below 2^-124 for the tree and sponge escapes (`v1EscTerm`).

**The union over certificates costs bits, and the long-run bound does not take it.** A union bound adds one certificate's error for every certificate of both chains, each charged all the queries (Lean, `certError`, `v1CertError`). For chains of at most `bound` certificates and `N` queries in all, the verifier's included, that sum is

    2 * bound * (N + 5634) * 2^-120 + 4 * ((N^2 + 8 N) / (q^4 - 1) + N (N - 1) / q^4)

At `bound = 16,132` and 2^64 adversary queries the sum is below 2^-41 and above 2^-42 (Lean, `v1CertError_run`). That would be about 105 bits of work over advantage, against 120 for one certificate: 32,264 certificates are charged, a factor of 2^14.98 (computed).

The proved long-run bound avoids the sum (Lean, `certified_knowledgeSound_trace_firstFail`, `certFirstError`). One adversary against the step runs the log adversary, the final check and the compiled verifier on each certificate of a chain, and outputs the first certificate that fails (Lean, `CompiledStep.firstFail`, `card_exists_failsOn_le`; ePrint 2023/1646, Theorem 1). Which certificate fails is a function of the answers it received, so the output costs no query. Each kind's step error is paid once, at 5,634 more queries for each certificate. In closed form (Lean, `v1CertFirstError`, `v1Compilers_certFirstError_le`) the bound is

    2 * (N + 5634 * bound + 5634) * 2^-120 + 4 * ((N^2 + 8 N) / (q^4 - 1) + N (N - 1) / q^4)

At 2^64 adversary queries this is above 2^-55 at every bound, below 2^-55 + 2^-90 at `bound = 16,132`, below 2^-55 + 2^-74 at 2^30, below 2^-54 at 2^49, and above 2^-54 at 2^50 (Lean, `v1CertFirstError_run`, `v1CertFirstError_headline`, `v1CertFirstError_long`). That is about 119 bits of work over advantage: the factor 2 is the two circuit kinds (computed). The number of certificates enters through the query count alone.

- **What the reduction judges.** The failure of every certificate is judged on one trace: that of the log adversary, the final check and the verifications (Lean, `checkedLog`, `card_exists_failsOn_le`). The theorem's event is not on that trace. It is the extractor's failure on the trace of the adversary followed by the final check, as before.
- **The two forms at small bounds.** From two certificates a chain and 5,634 queries on, the proved form is at most the sum (Lean, `v1CertFirstError_le_certError`). At a bound of zero or one certificate the sum is smaller (Lean, `v1CertError_lt_certFirstError`). Lean keeps the theorem with the sum in the library (`certified_knowledgeSound_trace`). No claim and no v1 target states it.

### 4. The interval

The certificate covers the steps' assignments and not the refreshed accumulator.

- **Opening only the accumulator leaves the light folds to rewinding.** The children give an opening of the slot at depth 64. The fresh witnesses folded before it are still behind 65 folds. By the count under Problem, their extraction takes a tree of about 2^7,724 transcripts for each interval (computed). No cap makes this affordable. At a cap of 8 an interval has 9 folds and its tree has 2^1,069 leaves (computed).
- **The accumulator does not contain the fresh witnesses.** A slot at depth 64 holds coefficients within 9,841, under 14 bits each. Sixty-five ternary witnesses on the same lanes hold 65 digits each (derived). So they must be hashed themselves.
- **They are hashed late, in one tree.** A commitment made at each step would need its own `t` openings: 65 trees where one suffices (derived).
- **A late commitment cannot use the folds' sum-checks.** Those drew their points before the tree existed. So the certificate proves the CCS again on the hashed assignments. Once it does, it needs nothing from the lattice side.

### 5. Cost in the refresh circuit, variant R

**The Lean instance.** R's circuits are Lean objects since 2026-12-24, with nine children on a key of 2^20 ring elements, 2^26 rows and 2^21 columns. The certificate's code has message length 2^21 and length 2^25, 132 shift queries and trees of height 16.

| | Columns | Rows | Lean |
|---|---:|---:|---|
| Light circuit, deployed and ideal | 120,188 | 120,270 | `rLight_sized`, `idealSides_light` |
| Verifier block | 1,053,694 | 1,059,742 | `rAccVerifier_sized` |
| Deployed refresh circuit | 1,366,693 | 1,374,043 | `rRefresh_sized` |
| Ideal refresh circuit | 312,999 | 314,301 | `idealRefresh_sized` |

- **The compiled verifier makes 5,922 calls**: 774 for the transcript, and for each of 132 queries a path of 22 calls in the fresh tree and one of 17 in the accumulator's (Lean, `rVerifyCalls`, `rTranscriptCalls`, `rPathCalls`).
- **The field arithmetic is 93,322 columns** (Lean, `rArith`), against the guess of 90,000 below.
- **The deployed refresh circuit fits.** After 79,146 input columns its columns end at 1,445,839. With the constant and the 8 public columns that is 1,445,848, which leaves 190,953 of the 1,636,801 field columns that a key of 2^20 ring elements holds at 41 lanes a column. Its rows with the 8 link rows are 1,374,051 of 2^26 (Lean, `rRefresh_inputs`, `rRefresh_end`, `rRefresh_fits`, `laneCapacity_r`). The application's block takes its columns and rows from that room.
- **The ideal refresh circuit** ends at column 330,801 after 17,802 input columns (Lean, `idealRefresh_inputs`, `idealRefresh_end`, `idealRefresh_fits`). It is the deployed circuit without the verifier block and with 61,344 fewer input columns: the certificate's 62,360 are gone and the opening of the exported statement adds 1,016 (Lean, `rCert_width`, `idealOpen_width`, `rRefresh_inputs`, `idealRefresh_saves`).
- **The light circuit grows by 965 columns** over the two-slot light circuit at the same dimensions (Lean, `rLight_growth`).
- **Ten children.** The sizes and the fit are proved: the deployed refresh circuit ends at column 1,465,645 with 1,392,635 rows and leaves 171,147 columns, and the ideal one ends at 350,607 with 332,893 rows (Lean, `rRefresh_end_ten`, `idealRefresh_end_ten`, `rRefresh_fits_ten`). The scheme's theorems are stated with ten children too (Lean, `V1RIdealSoundTen`, `V1RIdealCompleteTen`, `V1RIdealNonVacuousTen`, `RDeployedSoundTen`, `RDeployedCompleteTen`, `V1RCompleteTen`, `V1RBridgeTen`, `V1RCompleteNonVacuousTen`), and so are the prover as a function and the honest adversary (Lean, `V1RCompleteExplicitTen`, `V1RIdealCompleteExplicitTen`, `V1RIdealExplicitNonVacuousTen`, `V1RCompleteExplicitNonVacuousTen`, `V1RIdealHonestTen`, `V1RIdealHonestExtractsTen`).
- **The points are powers of 2.** `q - 1` is 4 modulo 8, so `F_q` has no subgroup of order 2^25, and the code's 2^25 points are `1, 2, 4, …` (Lean, `rModulus_twoAdicity`, `rStepCode`). No theorem gives a fast encoder.

**The estimates made before the instance.** The rest of this section was written before the Lean instance and is kept as dated. Every row below is an estimate. The rows evaluate the formula of `CompiledStep.verifyCalls` at 2^25 rows and add one guessed input, the field arithmetic. The first row's 5,901 calls and circuit of about 1,261,000 columns are 5,922 calls and 1,366,693 columns in the instance, which has 2^26 rows.

One Poseidon2 call costs 150 columns. A column takes 41 lanes, so a key of 2^19 ring elements holds 818,400 columns and leaves 3,552 calls beside today's refresh circuit (computed). R's enlarged circuit needs a longer code than L's, so its verifier opens paths of 16 levels, 39 calls a query.

| Coding bound | lambda | Queries t | Calls | Columns added | Refresh circuit | Column exponent | Key |
|---|---:|---:|---:|---:|---:|---:|---|
| Unique decoding, rate 1/16 | 120 | 132 | 5,901 | 885,150 | about 1,261,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/16 | 100 | 110 | 5,041 | 756,150 | about 1,132,000 | 21 | 2^20 elements |
| Unique decoding, rate 1/4 | 120 | 177 | 7,303 | 1,095,450 | about 1,471,000 | 21 | 2^20 elements |
| Johnson radius, rate 1/16 | 120 | 63 | 3,203 | 480,450 | about 856,000 | 20 | 2^20 elements |

`lambda` is the paper's parameter in `t >= lambda / -log2(1 - delta)`. It is bits of work over advantage for one certificate, as section 3 says. An earlier revision had a fifth row at `lambda = 135` and `t = 148`, sized to hold 120 bits over 32,264 certificates under a bound that added over them. That loss is gone for L: its proved bound does not add over certificates (Lean, `certified_knowledgeSound_trace_firstFail`), and the row is removed. No theorem states this of R.

- **The guessed input** is 90,000 columns of field arithmetic. Theorem 10.3's operation count bounds it only up to the constant of an `O()`. For the first row it is between 63,556 and 122,976 columns at constant 1 and 4 columns a product in the extension (computed). The script prints the range for each row.
- **The Johnson row does not fit today's key.** It is 37,618 columns over the limit of 818,400. It would fit only if the arithmetic stayed under 52,382 columns, against the low count of 37,924 at constant 1 and the guess of 90,000 (computed). The row also omits the out-of-domain samples that list decoding needs.
- **The Johnson row needs a conjecture.** It needs mutual correlated agreement of Reed-Solomon codes up to the Johnson radius. WARP states it as a conjecture (read, ePrint 2025/753, Section 2.9). ePrint 2025/2110 outlines a proof (abstract only read). The agreement up to capacity is false (read, ePrint 2025/2046, abstract), so no row uses it.
- **At proved coding bounds R does not fit today's key.** The refresh circuit quadruples and the key doubles to 2^20 ring elements.
- **Every light step runs at the larger size.** Both circuits share one CCS layout at one size (read, DR-020, section 1). So in R every step, light or refresh, commits against the key of 2^20 ring elements and runs its sum-checks over one more variable.
- **R's equations double with the key.** L's systems have 2^25 equations and R's have 2^26. At 2^26 the first row counts 5,922 calls and rounds of degree 34 (computed), which is the Lean instance's count (Lean, `rVerifyCalls`, `RSizes`).
- **Module-SIS under the doubled key.** At rank 17 and the refresh node's norm 18,465,792, doubling the key from 2^19 to 2^20 ring elements lowers the project's estimate from 149.50 to 143.96 bits in ADPS16's classical model, from 135.68 to 130.65 in its quantum model, and from 175.73 to 170.42 in the default model (computed with `sis_l2` of `paper/checks/msis_cost.py`). That is about 5.5 bits lost. All three stay above 120.
- **The challenge field must have degree 4.** WARP needs `|F| >= 2^lambda * l * n / 2` in the unique decoding regime (read, ePrint 2025/753, equation (12)). With `l = 128` and `n = 2^23`, `E = F_q^2` gives at most 99 bits and a degree-4 extension 227 (computed). The certificate draws its challenges from a degree-4 extension. The fold's own challenges stay in `E`.
- **Committed sizes.** 8.12 GiB of codewords a certificate at the Johnson row and 16.25 GiB at the first row, against 4.06 GiB in L (computed).

### 6. Prover time, an estimate

These figures are single-thread estimates scaled from a micro-benchmark. They are not measurements of an implementation of the certificate, and no such implementation exists.

The benchmark is a C program that is not in this repository. It timed a permutation of Poseidon2's shape over `q`, with random constants, at 2.0 microseconds a call, and a radix-2 transform of 2^22 points over a 62-bit prime at 0.088 s. Three runs on an Apple M5 Max gave 1.983 to 1.990 microseconds and 0.086 to 0.092 s, at a load average of 5 on 18 cores. The encoding model is a guess: six transforms of `2 n` points a codeword, for a Bluestein convolution over three 62-bit primes. The estimate leaves out WARP's sum-check prover, the reduction of the convolution back to `F_q`, and memory effects.

The prover builds two trees at a certificate: one over the 65 fresh codewords and one over the new accumulator's codeword.

| One certificate of L | Calls, fresh tree | Calls, new accumulator's tree | Hashing | Encoding | Together |
|---|---:|---:|---:|---:|---:|
| Trees as Lean defines them, `3^15` leaves | 93,267,895 | 21,523,360 | 230 s | 150 s | 379 s |
| With the all-zero subtrees skipped | 54,525,982 | 12,582,937 | 134 s | 150 s | 284 s |

The first row counts calls by the formula of `SpongeTree.rootCalls`. The second row is an estimate of a root computation that Lean does not define. A certificate comes once in 65 steps of its kind, about 5.8 s a step on one thread, or 4.4 s with the skip. Hashing leaves and encoding codewords are independent across leaves and codewords, so threads should divide both (derived).

L's final verifier makes at most 224,822,096 calls at the bound of 16,132 certificates a kind (Lean, `v1CertError_run`), about 450 s of hashing on one thread by the same timing. On the honest log of a run of 1,064,964 steps it makes 135,359,810 calls, about 271 s (computed). At the bound of 2^30 certificates a kind it makes at most 12,098,965,919,552 calls (Lean, `v1CertFirstError_headline`), about 280 days of hashing on one thread (computed). The 70,883,737,599 steps that bound covers would take the honest prover about 13,000 years on one thread at 5.8 s a step (estimate).

### 7. Variants

| | Commits by hash | In the circuit | Extractor for n steps | Proves | Verdict |
|---|---|---|---|---|---|
| A | The 9 children, hashed whole by the circuit | 629,146 calls, 94 million columns (computed) | Rewinding, a tree of 2^7,724 transcripts an interval | An exact opening of each refreshed accumulator | Does not fit, and does not cover the light folds |
| O | The 9 children in a code, opened at the sum-check point | About the same as R | The same rewinding | The same opening | Misses the goal |
| B | Every Ajtai witness of the interval, 73 vectors of ternary digits | Not specified | Additive | Openings of every commitment. The CCS then follows from the folds by a forking reduction to Module-SIS, with a square-root loss (derived) | Not chosen, for the two reasons below |
| R | The 65 step assignments as field columns | 5,922 calls and 1,053,694 columns (Lean, `rVerifyCalls`, `rAccVerifier_sized`) | Straight-line, for the ideal scheme | The CCS of every step for the ideal scheme, in the random permutation model (Lean, `V1RIdealSound`). No probability for the deployed scheme | A final proof that holds no exported certificate, of at most 419,573,410 field elements with nine children at any number of steps (Lean, `V1RProofSize`). Knowledge soundness of the deployed scheme is the open proposition of section 8 |
| L | The same | Nothing. The certificates go to the final verifier | Straight-line | The CCS of every step, in the random permutation model (Lean) | Proved. Proof and verifier linear in the run |

**Variant B.** A field element packs 40 balanced ternary digits, since `3^40 < q`. The 2.45 billion digits of an interval are 61.2 million field elements, and the codeword is 0.91 GiB at rate 1/2 or 7.30 GiB at rate 1/16 (computed). Size does not rule B out. Two things do. Its theorem keeps a forking reduction and that reduction's loss. And nothing here specifies how a certificate would bind the hashed digits to the Ajtai commitment `A z`, which is a linear check against a key of 17 by 2^19 ring elements.

#### Variant L

The final proof carries the certificate log: the public input of every step and both chains of certificates, with the accumulated witness of each chain for its decider. The final verifier (Lean, `CertAccepts`) accepts when four things hold:

1. the two-slot verifier accepts with its final check on both lattice accumulators,
2. each chain has at most `bound` certificates, every certificate verifies, and the decider accepts the chain's last accumulator,
3. the log binds to the claim (`CertLog.Binds`, section 2),
4. the step count is below `q`.

**Its size, computed.** The openings of one certificate are 326,304 bytes, 5.02 kB a step. v1's step proof is 5,952 bytes (read, `vectors/params/v1.json`, `/sizes/proof_bytes`). A run of 1,064,964 steps carries 5.54 GB of certificates and 68 MB of public inputs. Each decider reads an accumulated message of 16 MiB over `K`, whose codeword is 256 MiB.

**It is not succinct.** The proof and the verifier's work grow with the run, by 5,634 permutation calls for every 65 steps of a kind, on top of 43,046,720 calls for the two deciders.

#### Variant R

The refresh circuit verifies a certificate, and the final proof holds no exported certificate. Lean defines two schemes over one state (`VariantR`, `VariantR.state`).

**The side state.** The running instance carries, for each circuit kind, a pending digest of the public inputs that no certificate holds yet, the digest of the kind's hash accumulator once it has one, and an export digest of the statements that the kind's refresh steps certified (`RState`). The state hash absorbs all of it (`VariantR.stateHash`). A refresh fold certifies the pending steps of one kind and exports the certificate's statement: the pending digest it certified, the old accumulator's digest and the new accumulator's digest (`VariantR.stmt`).

**The deployed scheme.** The refresh circuit holds the verifier of one compiled step and shows that some certificate with the exported statement verifies on Poseidon2 (`VariantR.Certified`). The final verifier (`VariantR.RAccepts`) accepts when four things hold:

1. the two-slot verifier accepts with its final check on both lattice accumulators,
2. for each kind the compiled verifier accepts the tail certificate, if there is one, and the decider accepts the kind's last accumulator,
3. the final proof opens the pending and accumulator digests of the last running instance (`Final.Opens`), and each kind's pending list has at most `cap` public inputs (`Final.Short`),
4. the step count is below `q`.

It reads no exported certificate and no opening of an export digest.

**The ideal scheme.** The refresh circuit hashes an opening of the exported statement and checks no certificate. The final verifier (`VariantR.IdealAccepts`) is given each kind's exported certificates in full, checks that their statements open the kind's export digest, and runs the compiled verifier on each of at most `bound` of them. It bounds each pending list by the cap as the deployed verifier does. This adapts ePrint 2023/1646, Section 6.3 (read). Its work grows with the run.

**Decisions taken in the Lean construction.**

- **One export digest for each kind.** The side state keeps the two kinds' exports apart, and the export hash absorbs the kind (`RState`, `VariantR.expHash`).
- **A refresh exports digests, not the certificate.** A certificate is 62,360 input columns of the refresh circuit (Lean, `rCert_width`). Hashing it whole at rate 12 would take 5,197 more Poseidon2 calls, 779,550 columns, against the 190,953 that the circuit leaves (computed; no Lean theorem states the hashing count). So the export hash absorbs 18 elements: a flag, the kind, the digest before and the statement's three digests. The deployed and the ideal scheme then have one state and one state hash, and the certificate itself is in the refresh circuit's witness and in no digest.
- **An empty digest is a hash output.** The digest of the empty list is the hash of the flag 0 and not a free constant (`VariantR.pendHash`, `VariantR.expHash`, `VariantR.init`). The flag keeps the empty input apart from an input of zeros.
- **One compiled step on the system with no equation.** The verifier block has no enable, so the refresh circuit needs an accepted certificate at the base step too. The block reads a kind's equation system through its dummy claim alone, and both kinds' systems have the dummy claim of the system with no equation (Lean, `acceptsOn_onSystem`, `rSystems_dummy`). So the block is built on that system before either step circuit exists (`rBaseSystem`, `rVerifierStep`), and an accepted certificate on every function comes from the compiled step's completeness on it (Lean, `rDefaultCert_verified`). The default certificate is not circular.
- **One compiled step and one set of tags serve both kinds.** A consequence of the item above: a certificate that the refresh circuit accepts for one kind it accepts for the other. The theorems do not need the separation, because the chains and the deciders are per kind. This is a design fact to keep in mind if the two kinds' systems ever get different dummy claims.
- **The ideal circuits differ from the deployed ones in the refresh update alone.** The refresh update takes its trailing block as a parameter (`refreshCoreFC`). The deployed circuit has the verifier block there and the ideal one has nothing (`refreshMidFC`, `idealMidFC`). The light circuits are the same (Lean, `idealSides_light`).

**What "constant size" means here.** Independent of the run's length, with the numbers below. It does not mean small.

- **The calls of one final verification.** At most 129,153,736 permutation calls with nine children and 129,153,838 with ten, on every claim (Lean, `V1RVerifierCalls`, `V1RVerifierCallsTen`, `rVerifierCalls_values`). The certificate checks are at most 129,152,006, of which each decider is 64,570,081 (Lean, `rClaimCalls`, `rCompiled_decideCalls`). The digests on the fixed sponge are at most 637, for every final proof whose pending lists are within the cap: the state hash with both lattice accumulators' digests, both pending chains and one hash accumulator's digest a kind (Lean, `rDigestCalls`, `queryBound_digestsM`). The verifier reads the fixed sponge through those digests and the last fold's verifier alone (Lean, `rAccepts_iff_with`). The last fold's verifier calls the fixed sponge at most 1,093 times with nine children and 1,195 with ten, on every fold proof and every two digests of 4 elements (Lean, `foldM`, `queryBound_foldM`, `rFoldCalls`). That number is the refresh fold's transcript, and a light fold's is 180 (Lean, `refreshStepCalls`, `stackStepCalls`). The fold verifier decodes a proof into its typed fields before any call, so a proof of another length than its kind's, or one that does not decode, is rejected with no call of the transcript. All three parts are query bounds of computations, and so is the total: the whole deployed final verifier is one computation, `VariantR.verifierM`, whose queries are the calls of both permutations, and on every function O and every claim `RAccepts` holds exactly when the proposition it returns holds (Lean, `rAccepts_iff_verifierM`, `queryBound_verifierM`). It returns a proposition and not a Boolean: the lattice final check and the match of the proof with the digests read neither permutation and are not run as a program. The bound counts calls and not the work between them, and the key is not counted.
- **The size of an accepted final proof.** At most 419,573,410 field elements with nine children and 419,574,638 with ten, whatever the number of steps (Lean, `V1RProofSize`, `V1RProofSizeTen`, `proofElems_le_of_rAccepts`). That is 3.126 GiB at 8 bytes an element (computed). The certificate part is at most 285,338,912 elements, 2.126 GiB (Lean, `rFinalElems`; the bytes computed): for each kind at most 64 pending public inputs of 8 elements, one tail certificate of 62,360, and one accumulator of 248 with its witness of 142,606,336, a word on 2^25 points and a message of 2^21 entries over the challenge field. The lattice part holds both slot witnesses, 134,217,728 elements. The verifier reads all of it.
- **What the size counts.** The bound is for accepted claims. It holds because both final verifiers reject a pending list longer than the cap (`Final.Short`) and the compiled verifier rejects a path that does not have its tree's height. An accumulator and its witness are counted through injective encodings (`CompiledStep.encAcc`, `VariantR.encWord`). A certificate is counted field by field of its type, a path step as its sibling digests. The lattice part is counted through the two-slot scheme's own encodings in 8-byte words. No encoding of the whole proof is given, so the number counts elements and is not the length of a serialization.

**The choice, as it stands.**

- L has a Lean theorem in the random permutation model, with a proof and a verifier that are linear in the run. It fits today's circuits and key.
- R's deployed scheme has a final proof that holds no exported certificate, on a key of 2^20 ring elements. An accepted proof is at most 419,573,410 field elements with nine children, about 3.126 GiB, at any number of steps (Lean, `V1RProofSize`; the bytes computed). Its theorem is for the ideal scheme, which is not succinct. Knowledge soundness of the deployed scheme is an open proposition that cannot be proved in the model.
- Neither gives a proof of fixed size with a proved probability statement, and this record knows no variant that does.

If the owner accepts a proof that grows with the run, L is ready to implement. If the proof must not grow, R is the only candidate here, and the decision is whether to accept the open proposition on its deployed scheme. The choice is the owner's and is open.

## Security argument

This section states what Lean proves for variant L, with its hypotheses, and what it does not prove. The statements for variant R follow the ones for L.

**The model.** Poseidon2 on the 16-element state is one uniform permutation, fixed for the whole run and queried forwards and backwards. A probability is the share of the permutations on which an event holds. The adversary is any computation that makes at most a stated number of queries. Its running time is not bounded. The Merkle trees and the transcript share that one permutation, each under its own capacity tag. The v1 theorems hold for every choice of the five tags (`V1Tags`). WARP's own theorem samples two independent oracles and gives no theorem for one (read, ePrint 2025/753, Section 10.2, footnote 11). Lean's theorem is for one.

**The state hash is not the oracle.** The step circuits compute the state hash as rows, so the theorems treat it as a fixed function. A collision of it is a permitted outcome of the extraction, stated below.

**No coding assumption.** Mutual correlated agreement of the Reed-Solomon code within the unique decoding radius is a theorem. For the Reed-Solomon code of dimension `k` on `n` distinct points of any finite field, the generator that sends `gamma` to `(1 - gamma, gamma)`, and `e` disagreements with `2 e < n - k + 1`, at most `n` challenges have the event of WARP's Definition 3.15, so the error is `n / |F|` (`ReedSolomon.mutualCorrelatedAgreement_words`). `ReedSolomon.mutualCorrelatedAgreement_words_extend` gives it for the extension code with challenges in `K`, and `Params.v1ReedSolomonAgreement` at v1's points for every finite extension of `F_q`. The proof formalises ePrint 2020/654, Theorem 4.1 (`lineAgreement_words`) and WHIR's Lemma 4.10 (ePrint 2024/1586, `mutualCorrelatedAgreement_pairGen_of_lineAgreement`). It differs from the printed sources in two places.

- **The closed end of the range.** The bound holds at `2 e = n - k`, which WHIR's Corollary 4.11 leaves out. v1's radius 3,932,160 is that case, since `n - k = 7,864,320`.
- **`max`, not `min`.** WHIR's Lemma 4.10 prints the bound `min {1 - delta_C / 2, B}`. Its proof and Corollary 4.11 use the larger of the two, and the Lean count is `max B e` (`card_agreementFails_pairGen_le_of_lineAgreement`).

At a third of the distance, radius 2,621,440, 222 positions would be the least that bring the miss to 2^-120 (`v1ShiftThird`). That fallback is not needed.

**No assumption concerns Module-SIS, and none asserts an extractor.**

**The statement for variant L, in general** (Lean, `certified_knowledgeSound_trace_firstFail`). Hypotheses:

- both step circuits are sound for their layouts (`StepSound`), and each layout reads slot depths below `q` (`StepRanged`),
- each kind's compiled step is on that kind's CCS as an equation system (`Compiles`) and is sound within some error `err` (`SoundWithin`),
- the cap is below `q`, and `q <= 2^64`,
- there is at least one old accumulator, the tree capacities lie in a set `roots`, the digests fit the rate, and the rate, the digests and the squeeze sizes are positive,
- the adversary makes at most `Q` permutation queries.

Conclusion: for every `bound`, the share of the permutations on which the final verifier accepts the adversary's claim at that bound and `certExtractionOf`, on the trace of the adversary's queries followed by the verifier's, is not valid in range, is at most `certFirstError` at `Q + certCalls` queries: each kind's step error once, taken at `bound` times the compiled verifier's calls more queries, and the tree escapes. The run may have any number of steps. `certified_knowledgeSound_inRange_firstFail` is the same statement for the extractor that is given the permutation.

**What a valid extraction is** (Lean, `InRangeValid`). Either the witnesses of a valid run of the computation from `z_0` to `z_n`, or a `SpongeCollision`. A `SpongeCollision` is two hash inputs, with iterations and slot depths below `q`, that have one state hash, and a `Duplex.HashCollision` between them: two different lists of field elements on which one fixed sponge hash gives one output. Either the state sponge collides on the absorbed elements of the two inputs, or the digest sponge collides on the absorbed elements of the two accumulators of one slot. The theorem does not rule such a collision out. The range conditions matter: the state hash reads counters as elements of `F_q`, so without them two inputs that differ by a multiple of `q` in a counter would count as a collision without being one. `q <= 2^64` is used to show that the digest's input is injective (`digestInput_injective`).

**The statement at v1** (Lean, `V1CertifiedKnowledgeSoundFirstFail`, `v1_certified_advantage_firstFail_of`). With nine children, 2^19 columns, the code of length 2^23, a challenge field with coordinates of length 4 over `F_q`, and any tree capacities, the hypotheses left are two: the application block's rows, placed from row 286,860, end within 2^25, and the adversary's query bound. The error is `v1CertFirstError bound (n + v1CertCalls bound)`, the closed form of section 3. At `bound <= 2^49` and `n <= 2^64` it is below 2^-54. The same holds with ten children, from row 305,452.

**Completeness** (Lean, `certified_complete`, `v1_certified_complete_run`). Under the hypotheses of the two-slot IVC's completeness (`LaneTwoSlotIVC.complete`), with compiled steps on one base code whose trees hold the words, for every valid run of fewer than `q` steps there is an honest log, each kind's steps packed 65 a certificate, that the final verifier accepts at every bound that is at least the longer chain's certificate count. At v1 that count is at most `bound` exactly for runs of at most `v1CertRun bound = 66 * bound + floor((bound - 1) / 64)` steps (`v1_certCounts_le_iff`), and the final verifier accepts the honest prover's claim with the honest log at `bound` exactly for those runs (`V1CertifiedCompleteRun`). At 16,132 that is 1,064,964 steps: such a run has 1,048,580 light steps in 16,132 certificates and 16,384 refresh steps in 253 (computed). At 2^30 it is 70,883,737,599 steps (`v1CertRun_values`). A longer run needs a larger bound, and the bound enters the error through the verifier's calls alone. At v1 the hypothesis is that the application block fits its spans. `V1CertifiedRunFirstFail` states completeness and the 2^-54 bound together for the same compiled steps, layouts and bound. It is closed at 2^30 certificates a kind (`v1CertifiedRunFirstFail`) and proved at every bound up to 2^49 (`v1_certified_run_firstFail`). The reason for 2^30 is the verifier's cost, which is linear in the bound: at 2^30 the error is within 2^-74 of its floor of 2^-55 and the covered run would take the honest prover about 13,000 years on one thread (estimate, section 6), while at 2^49 the final verifier would make more than 2^62 calls (`v1CertFirstError_headline`).

**What the conclusion uses from the lattice fold.** Nothing beyond the hash equation that the last fresh instance carries and the range checks: the step count below `q`, both depths within the cap, and `i + 1 < q` in each step circuit. It uses no fold's extractor, no opening of a lattice accumulator and no Module-SIS solution. So variant L's long-run theorem is knowledge soundness of a hash-based batch proof that runs beside the lattice IVC. The lattice IVC still runs, and its verifier is a conjunct of `CertAccepts`, but the long-run guarantee does not come from it.

**How the proof goes.** The decider accepts each chain's last hash accumulator. Walking each chain backwards, at each certificate the step's extractor returns 65 assignments that satisfy the system at their public inputs and an old accumulator that the decider would accept, unless that certificate's step fails or a tree escape has occurred (`extractChain_sat`, `certChain_sound`). Every step of the log is covered by a certificate, so every step has a satisfying assignment at its public input. The public inputs chain through the state hashes, and the last one is bound to the claim. Reading each assignment's state and walking back from `z_n` gives the run or a collision (`certExtraction_inRange`).

**Not proved.**

- **Any probability for the deployed scheme of variant R.** The statements for variant R below say what is proved of it.
- **An efficiency bound for the extractor.** Section 3.
- **Anything outside the random permutation model with one fixed permutation.** There is no statement for Poseidon2 itself, and none for a model in which the state hash is also an oracle.
- **Collision resistance of the state hash.** A `SpongeCollision` is a valid outcome, and the fixed state and digest sponges cost the adversary no queries. So the 2^-54 figure bounds the share of permutations on which the extractor fails. It is not a bound on accepting a false claim. That needs also an efficient extractor and collision resistance of those sponges, the open proposition `OpenSecurity.two_slot_sponge_collision`. Given a bound ε on the share where the extractor returns a collision, the share where the verifier accepts and the extractor returns no valid history is below 2^-54 + ε (`certified_history_trace_firstFail`, `v1_certified_history_firstFail_of`). Lean does not derive that ε from the open proposition.

An earlier revision listed here a long-run bound that does not add over certificates. It is proved: `certified_knowledgeSound_trace_firstFail`, with the error `certFirstError` of section 3.

**The model for variant R's ideal scheme.** There are two permutations. The certificates' transcripts and trees call a uniform permutation σ, which the adversary queries forwards and backwards. The step circuits, the state hash and the pending, accumulator and export digests use the fixed Poseidon2 sponge, which costs the adversary no query. The deployed scheme uses one permutation for both, so this model is not the deployed scheme's.

**The statement for the ideal scheme, in general** (Lean, `VariantR.ideal_knowledgeSound_trace`). Both step circuits are sound for layouts that read depths below `q`, with nothing asked of the statement that a refresh circuit exports. Each kind's compiled step is on that kind's equation system and sound within an error. The cap is below `q` and `q ≤ 2^64`. Against an adversary of at most `Q` queries to σ, the ideal final verifier accepts a claim whose extraction is not valid on at most an `idealError` share of the permutations, at `Q` plus the verifier's own calls. The error has each kind's step error once. A valid extraction is the witnesses of a valid run from `z_0` to `z_n` or a collision of a fixed sponge on two different element lists (`VariantR.IdealValid`): of the state sponge or a lattice accumulator's digest sponge between inputs in range, or of the pending, accumulator or export sponge.

**The statement at R's sizes** (Lean, `V1RIdealSound`, `rIdealError_values`). The step circuits are the ideal ones, and no hypothesis is left on a step circuit or a compiled step. With nine children, for an adversary of at most 2^64 queries and at most 2^49 exported certificates a kind, the verifier accepts while the extractor returns neither a valid run nor a collision on less than a 2^-54 share of the permutations. The bound is above 2^-55 at every export bound and above 2^-54 at 2^50 a kind. The verifier's own calls are inside the error: at 2^49 a kind they are 6,667,579,248,451,171,334, between 2^62 and 2^63. A bound of 2^49 a kind covers the runs of at most 65 · 2^49 steps (Lean, `refreshCount_run`), which is not every run below `q`. Given a bound ε on the share where the extractor returns a collision, the share where the verifier accepts and the extractor returns no valid run is below 2^-54 + ε. Lean derives that ε from nothing.

**Completeness of the ideal scheme** (Lean, `V1RIdealComplete`, `V1RIdealNonVacuous`). On every function on the sponge's states, the ideal final verifier accepts the honest prover's claim with its certificates for every valid run of fewer than `q` steps, at every bound of at least each kind's number of refresh folds. For every permutation and every `n ≤ 65 · 2^49` there is a valid run of `n` steps of the reference application for which it accepts the honest prover's claim at the bound 2^49, so the acceptance event of the soundness statement is not empty.

**An honest adversary within the query bound** (Lean, `V1RIdealHonest`, `V1RIdealHonestExtracts`, `V1RIdealHonestTen`, `V1RIdealHonestExtractsTen`). With nine children, and with ten for `V1RIdealSoundTen`, there is a computation of the type that `V1RIdealSound` quantifies over that makes at most 6,548,100,254,164 queries, below 2^43, and returns on every permutation the claim of the honest prover as a function for one valid run of 66 steps. The ideal final verifier accepts it on every permutation at the bound 2^49. Its proof holds one exported certificate of the light kind and none of the refresh kind: the run has one refresh fold, the first of the light chain, and passes no later refresh. `V1RIdealSound` applied to it says that on all but a share below 2^-54 of the permutations the extractor returns a valid run or a collision of a fixed sponge. The computation is shown to exist and is not written out (Lean, `Computes`, `Computes.forward`). Its bound recomputes a commitment for each challenge and each path, at most 96,231,021,892 calls a certificate (Lean, `rProveCalls`). It is not the cost of an efficient prover.

**What the honest prover's commitments cost, and what is proved from below.** The computation that this prover's count uses, `SpongeTree.commitM`, hashes every leaf and every node of a tree once: 279,803,686 calls for a certificate's fresh commitment and 64,570,081 for its accumulator's, 344,373,767 together (Lean, `rCommitCalls`). At that count 2^64 calls hold 2^35 such pairs and not 2^36 (computed). The figure counts this prover's `commitM` and nothing else.

- **It is not a lower bound.** The earlier hope, that every computation of a commitment makes as many calls, is false. Equal leaves need one hash, and the commitment to the zero word of any length is computed within 22 calls in the fresh tree and 17 in an accumulator's tree (Lean, `V1RCommitZero`).
- **What is proved from below** (Lean, `V1RCommitLower`, from `SpongeTree.le_of_computes_commits`). A computation that returns, on every function on the sponge's states, the commitments to `k` words of `n ≤ 3^16` rows makes at least `k · n` calls, when the rows of all the words differ: in their first 12 elements in the fresh tree, and as whole rows of 4 elements in an accumulator's tree. It also takes that the tree's leaf tag differs from its node tag. `V1Tags` leaves the tags free and does not give that, so the two inequalities are hypotheses. The bound is one call a row. The later calls of a row's hash and the nodes' calls are not in it.
- **Its reach.** Within 2^64 calls a computation returns at most 2^39 such commitments to words of 2^25 rows (Lean, `rCommitReach`, the arithmetic that `k · 2^25 ≤ 2^64` gives `k ≤ 2^39`).
- **Nothing is proved about the number of certificates of an accepted claim.** No theorem bounds from below the calls of a computation whose claim a final verifier accepts, on every permutation or on a share of them, and no theorem says that the words of a certificate meet the hypothesis on rows.
- **The 2^49 a kind is a bound on adversaries.** `V1RIdealSound` covers every computation of at most 2^64 queries that exports up to 2^49 certificates a kind. That is the range of the bound. It is not a number that a prover is shown to reach, and no theorem says that none can. The honest prover written here stays far below it by its own count.

**What is proved of the deployed scheme.** No probability. Six statements. Step-circuit soundness, the two completeness statements and the last statement are at Poseidon2 as a fixed function. The call count is of computations, on every answer of the permutation, and the size holds on every function on the sponge's states.

- **Step-circuit soundness** (Lean, `RDeployedSound`). A satisfying assignment of a kind's circuit reads as an input and output that the circuit binds. Past the base step, the statement that a refresh circuit exports has a certificate that the compiled verifier accepts on Poseidon2.
- **Completeness** (Lean, `RDeployedComplete`, `V1RComplete`, `V1RCompleteNonVacuous`). For a block that fits, the deployed final verifier accepts the honest prover's claim of every valid run of fewer than `q` steps. For every `n < q` the reference application has such a run.
- **Completeness for the prover as a function** (Lean, `V1RCompleteExplicit`, `V1RCompleteExplicitNonVacuous`, `V1RCompleteExplicitTen`, `V1RCompleteExplicitNonVacuousTen`). The same with nine children and with ten for the prover `rProveAt`, which picks no certificate among those that exist.
- **The calls of one final verification** (Lean, `V1RVerifierCalls`, `V1RVerifierCallsTen`). At most 129,153,736 with nine children and 129,153,838 with ten, on every claim, whatever its number of steps. It is a query bound of one computation that is the whole final verifier, and so are its parts: the certificate checks' 129,152,006, the digests' 637 and the last fold's verifier's 1,093 or 1,195 (section 7).
- **The size of an accepted final proof** (Lean, `V1RProofSize`, `V1RProofSizeTen`). At most 419,573,410 field elements with nine children and 419,574,638 with ten, a count of elements with no encoding of the whole proof (section 7).
- **The certificate-checking verifier over the deployed systems** (Lean, `V1RBridge`). It accepts a deployed claim with certificates exactly when the deployed final verifier accepts the claim and the certificates are within the bound, verify on Poseidon2 and open the export digests.

The certificates of the last statement are given. The deployed final verifier never reads the exports, and no theorem turns an accepted deployed claim into them. A deployed claim that is accepted with no such certificates is outside every theorem here. The last statement's event is also not the event of `V1RIdealSound`: the deployed and the ideal refresh circuit are different circuits with different equation systems, and Poseidon2 is one function and not a sampled σ.

**The honest prover is a function and not a program.** In `V1RComplete` and `V1RIdealComplete` the honest certificates are chosen among the accepted ones that exist (`VariantR.certifier`, from `compiled_complete`), and so is the opening that an ideal refresh circuit holds (`rIdealLayout`). With nine children and with ten Lean also states both for provers that choose nothing (Lean, `V1RCompleteExplicit`, `V1RIdealCompleteExplicit`, `V1RCompleteExplicitTen`, `V1RIdealCompleteExplicitTen`, over `r_complete_poseidon_explicit` and `ideal_complete_explicit`). Each certificate is the output of `CompiledStep.prove` through `VariantR.honestCertifier`, and the final proofs are `rProveAt` and `rProveIdealAt`, which are `rProve` and `rProveIdeal` with nine children. An audit, `#audit_explicit`, checks that the data of both provers reaches no constant of this package that picks a witness of an existence statement or decides a proposition by the excluded middle, and it refuses the earlier provers. The audit has no exception. The step's code is built from the extension encoder alone (Lean, `LinearCode.extendOnCube`, `extendOnCube_eq`, `rProver_encoder`), and the audit refuses `LinearCode.extend`, which the step no longer holds. The audit does not enter Mathlib or the toolchain. These provers are not marked computable, and no theorem gives an executable prover or its running time.

**What the ideal theorem uses from the lattice fold.** Nothing more than L's does. `V1RIdealSound` has no hypothesis on a fold's extractor, on the commitment key or on Module-SIS, and its outcome has no Module-SIS branch. Its security comes from the hash certificates.

**Open for variant R**, and assumed by no theorem: knowledge soundness of the deployed scheme up to collisions of its fixed sponges (`OpenSecurity.two_slot_recursion_transfer`, section 8), collision resistance of the fixed sponges (`OpenSecurity.two_slot_ideal_sponge_collision`), the ideal extractor's running time (`OpenCost.two_slot_ideal_extractor`), and the separation of the certificates' five tags from each other and from the tags of the scheme's other hashes (`OpenSecurity.two_slot_tag_separation`). The first two sample a 32-byte seed that is in the parameter words of every tag. The five tags are free in every theorem.

## 8. The model gap

The step circuits evaluate Poseidon2 as rows. The argument needs the permutation to be an oracle whose queries the extractor sees. No circuit computes an oracle, so no knowledge-soundness statement about a recursive scheme that verifies its own certificates can be stated in the ideal model (read, ePrint 2024/728).

- **L has the ordinary gap.** Its certificates are checked outside every circuit. Its theorem is about a scheme whose certificate permutation is ideal and independent of the function the circuits compute for the state hash. Deployment uses Poseidon2 for both, under different tags. This is the random-oracle methodology, with the caveat that the proved statements mention the function that instantiates the oracle.
- **R has the recursion gap.** What the ideal model can give is the theorem for R's trace-carrying idealization: every permutation call that a refresh circuit makes to check a certificate is exported with the proof, and the final verifier checks each against the oracle (the construction of ePrint 2023/1646, Section 6.3). That scheme is not succinct. Lean's ideal scheme exports each certificate's statement through a digest and gives the certificates themselves to the final verifier, and its theorem is `V1RIdealSound`. The heuristic step is the claim that the deployed R, whose final verifier reads no export, is no easier to attack than its idealization. It cannot be proved in the model, because the deployed refresh circuit computes the permutation, and it is the claim every deployed recursive hash-based system makes. Lean does not state that comparison. The open proposition `OpenSecurity.two_slot_recursion_transfer` states the deployed scheme's knowledge soundness outright, and the ideal theorem is evidence for it and not a premise. It takes a family of instances whose parameter words hold a seed, so the seed is in every tag of a fixed sponge, with step circuits sound on Poseidon2 and compiled steps sound within their error. Fixed before the adversary are the family, the encodings of claims, a bound on the claim's steps, both machine profiles and Poseidon2. Sampled are a uniform 32-byte seed and the tapes. Every machine within a profile that outputs a claim has an extractor within a second profile, and the probability that the deployed final verifier accepts a claim of at most the bound's steps on Poseidon2 while the extractor returns neither a valid run nor a collision of a fixed sponge at the seed's tags is at most ε. The error ε is free and tied to no bound of the ideal scheme. An earlier statement fixed the instance and was met with no error by a machine that holds one collision. The proposition is assumed by no theorem. The ideal and the deployed scheme have different refresh circuits and so different equation systems, and the ideal theorem is about the first.

What the route buys: for L the unproved premise "every fold has an additive extractor" is gone, at the price of a proof that is linear in the run. For R that premise changes to "the deployed scheme is knowledge sound on Poseidon2 up to collisions of its sponges", the open proposition above, for which the ideal theorem is evidence.

## What this supersedes

- **`two_slot_additive_fold_knowledge`.** The theorems for variant L do not take it. `knowledgeSound_of_additive_fold`, which takes it, is still in the library, for the two-slot scheme without a certificate log. The two are theorems about different verifiers.
- **`two_slot_fold_tree_coverage` and `two_slot_trace_coverage`.** Not discharged. Variant L's theorem does not need them.
- **The lattice fold.** Not removed. With the certificate it carries no part of the long-run theorem. What it has is special soundness of one fold on a tree, under Module-SIS and with no ideal model (`light_tree_extract`, `refresh_tree_extract`). That tree has about 2^118.8 leaves. An extractor that builds it by rewinding runs the prover at least that many times, so a reduction to Module-SIS through it says nothing concrete at a 120-bit target (derived). v1's one-step statement goes through DR-030's binding route instead, with fewer than 365 expected prover calls (read, `SPEC.md`, section 3). This record did not check whether that route carries to the two-slot folds. Whether to keep the fold is the owner's decision, listed under Open.

## The Lean target

The model is the library's: `OracleComp` over `PermQuery`, a uniform permutation counted over all permutations, `PermEscapes` and `card_permEscapes_le` for bad events, `capCollision_le` for capacities and `backTrack_after` for reading a sponge's input from a trace. The oracle is not programmed anywhere.

Units, in dependency order, with their state.

1. **Merkle tree on the sponge.** Done (`Spec/Transcript/HashTree/Tree.lean`).
2. **Tree reader.** Done (`SpongeTree.readTree`, `SpongeTree.extract_adversary_ne_le`).
3. **Codes.** Done. Linear codes with distance and erasure correction, the Reed-Solomon instance over `F_q`, interleaving, the extension code, and agreement as a theorem (`ReedSolomon.mutualCorrelatedAgreement_words`).
4. **The CCS as an equation system on columns.** Done (`toSystem_sat_iff`, `satC_pubZC_iff`, `FqCCS.toSystem_degree_le`).
5. **The accumulation relation and the step**, with completeness, over a base field and an extension. Done (`fieldsAccRelation`, `stepGame_complete`).
6. **Knowledge soundness of the interactive step.** Done (`step_restore_sound`).
7. **Compilation in the permutation model.** Done (`compiled_sound`, at the error `soundError`).
8. **The certificate log**: the final verifier of variant L, its soundness and its completeness. Done (`CertAccepts`, `certified_knowledgeSound_trace_firstFail`, `certified_complete`).
9. **R's idealization**: the ideal scheme, its theorem and the deployed scheme's knowledge soundness as a named open proposition. Done (`VariantR.ideal_knowledgeSound_trace`, `V1RIdealSound`, `OpenSecurity.two_slot_recursion_transfer`). No theorem is conditional on that proposition.
10. **The refresh circuit with the accumulation verifier**: rows, size, soundness and completeness. Done (`rstep_sound`, `rstep_complete`, `rRefresh_sized`, `RDeployedSound`, `RDeployedComplete`), with the deployed scheme's completeness and call count (`V1RComplete`).
11. **Claims and status pages.** The claims are in `Claims.TwoAccumulator` (`accumulation_step_sound`, `compiled_step_sound`, `certificate_knowledge_sound`, `certificate_history_sound`, `certificate_log_complete`). The v1 status targets are `V1CertifiedRunFirstFail` and `V1CertifiedKnowledgeSoundFirstFail`, each proved for nine and for ten children, with `V1CertifiedCompleteAt`, `V1CertifiedCompleteRun`, `V1CompiledSound` and `V1StepRestoreSound`. `V1CertifiedRunFirstFailNonVacuous` shows that the joint statement's hypotheses can be met and that some claim is accepted under every permutation. Variant R's claims are `variant_r_ideal_knowledge_sound`, `variant_r_ideal_history_sound`, `variant_r_ideal_complete`, `variant_r_complete`, `variant_r_complete_explicit`, `variant_r_ideal_complete_explicit`, `variant_r_honest_queries`, `variant_r_final_calls`, `variant_r_digest_calls`, `variant_r_accepts_iff_digests`, `variant_r_verifier_calls`, `variant_r_accepts_iff_verifier`, `variant_r_proof_size`, `variant_r_certified_accepts_iff`, `variant_r_step_sound` and `variant_r_ideal_step_sound`. Its status targets are `V1RIdealSound`, `V1RIdealComplete`, `V1RIdealNonVacuous`, `RDeployedSound`, `RDeployedComplete`, `V1RComplete`, `V1RBridge`, `V1RCompleteNonVacuous`, `V1RCompleteExplicit`, `V1RIdealCompleteExplicit`, `V1RIdealExplicitNonVacuous`, `V1RCompleteExplicitNonVacuous`, `V1RIdealHonest` and `V1RIdealHonestExtracts`, each with nine children and with ten under the same name with `Ten`, and `V1RVerifierCalls`, `V1RVerifierCallsTen`, `V1RProofSize`, `V1RProofSizeTen`, `V1RCommitLower` and `V1RCommitZero`.

Units 1 to 8 give L. Units 9 and 10 give R's ideal theorem and the deployed scheme's circuits, completeness and the call count of its compiled verifiers and deciders. They do not give a probability statement for the deployed scheme.

## What Lean proves, and what it does not

Each line names a declaration that backs it.

**Proved.**

- **Tree and reader.** The ternary tree on the sponge, the reader as a function of the trace (`SpongeTree.readTree`), and the bound on its failure over a uniform permutation with forward and backward queries (`SpongeTree.extract_adversary_ne_le`). A word read under a root does not change as the trace grows (`readWord_append_eq`).
- **Codes.** Distance and erasure correction by interpolation for the Reed-Solomon code on distinct points (`ReedSolomon.hasDist_words`, `ReedSolomon.isErasureCorrector_correct`), and the extension code over `K` (`ReedSolomon.words_extend`, `LinearCode.eq_liftWord_of_hammingDist_lt`).
- **Agreement.** `ReedSolomon.mutualCorrelatedAgreement_words` and `Params.v1ReedSolomonAgreement`.
- **Relations.** The CCS as a system of equations (`toSystem_sat_iff`), the accumulation relation over two fields (`fieldsAccRelation`) and the decider (`decider_iff`).
- **The step as a game.** `stepGame`, with the density of every bad set bounded (`stepGame_densityLe`), the honest prover winning (`stepGame_complete`), and knowledge soundness (`step_restore_sound`, `v1_step_restore_sound`).
- **The compiled step.** Proof format, transcript and verifier over one permutation (`CompiledStep`), completeness (`compiled_complete`), a bound on the verifier's calls that holds for every proof (`verify_queryBound`), and knowledge soundness (`compiled_sound`, `v1_compiled_sound`). The proof goes through three lemmas that an earlier version of this record listed as open: a query's blocks name at most one stage of the transcript (`Named.unique`), a failure puts a draw of the accepted proof's own path in its bad set (`hits_stepPos`), and such a draw makes some stage's squeeze bad (`exists_stage_bad_of_stepHits`). Together: a failure with no escape visits one of three squeeze events (`fails_visits`).
- **The certificate log under variant L.** Soundness with no factor in the number of certificates (`card_exists_failsOn_le`, `certified_knowledgeSound_firstFail`, `certified_knowledgeSound_inRange_firstFail`, `certified_knowledgeSound_trace_firstFail`), completeness from the honest prover (`certified_complete`), and both at v1 (`v1_certified_knowledgeSound_firstFail_of`, `v1_certified_advantage_firstFail_of`, `v1_certified_complete_run`, `v1CertifiedRunFirstFail`).

- **Variant R's ideal scheme.** Knowledge soundness with no factor in the number of certificates (`VariantR.ideal_knowledgeSound_trace`, `VariantR.ideal_history_trace`), over the ideal step circuits (`idealStep_sound`, `idealStep_ranged`), and completeness on every function (`idealScheme_complete`), all at R's sizes (`V1RIdealSound`, `V1RIdealComplete`, `V1RIdealNonVacuous`). With nine children and with ten, completeness for the prover as a function (`ideal_complete_explicit`, `V1RIdealCompleteExplicit`, `V1RIdealCompleteExplicitTen`) and an honest adversary within the query bound (`computes_proveIdealWith`, `V1RIdealHonest`, `V1RIdealHonestExtracts`, `V1RIdealHonestTen`, `V1RIdealHonestExtractsTen`). A lower bound on the calls of computing commitments whose rows all differ, and the zero word's commitment within 22 and 17 calls (`SpongeTree.le_of_computes_commits`, `V1RCommitLower`, `V1RCommitZero`).
- **Variant R's deployed scheme.** Soundness and completeness of both step circuits with a certificate verified on Poseidon2 (`rstep_sound`, `rstep_complete`, `RDeployedSound`, `RDeployedComplete`), their sizes and fit (`rRefresh_sized`, `rRefresh_fits`), completeness of the final verifier on Poseidon2 (`r_complete_poseidon`, `V1RComplete`) and for the prover as a function with nine children and with ten (`r_complete_poseidon_explicit`, `V1RCompleteExplicit`, `V1RCompleteExplicitTen`), the call count of one final verification as a query bound of the whole verifier as one computation (`claimCheckM_queryBound`, `queryBound_digestsM`, `queryBound_foldM`, `rAccepts_iff_verifierM`, `queryBound_verifierM`, `V1RVerifierCalls`, `V1RVerifierCallsTen`), the size of an accepted final proof (`proofElems_le_of_rAccepts`, `V1RProofSize`, `V1RProofSizeTen`), and what the certificate-checking verifier accepts of a deployed claim with given certificates (`idealAccepts_withExports_iff`, `V1RBridge`).

**Not proved.** The list at the end of "Security argument": any probability for the deployed scheme of variant R, an efficiency bound for the extractor, anything outside the random permutation model with one fixed permutation, and collision resistance of the state hash.

## Defects found and fixed during the proof

Each was a defect of the verifier as first written in Lean. An implementation must make the same checks.

1. **A misshapen proof could make the compiled verifier hash paths of any length.** A proof carries its authentication paths as lists, so their lengths are the prover's choice, and the soundness count needs a bound on the verifier's calls. The verifier now checks `Proof.Shaped` first: it accepts only a proof whose paths have the trees' heights, and compares the lengths before any path is hashed (`AcceptsOn`, `trace_verify_of_not_shaped`, `verify_queryBound`).
2. **The final verifier did not bound the step count below `q`.** The state hash reads the step count as an element of `F_q`, so a claim of `n + q` steps carried the hash of a claim of `n`. The bound is now the fourth conjunct of `CertAccepts`.
3. **The root-recomputing decider needs a tree with at least `2^nu` leaves**, for words of length `2^nu`. Otherwise a symbol past the tree's last leaf would not be under the root. The decider now rejects such a tree before any call (`CompiledStep.decideM`, `trace_decideM`).

## Findings on the cited paper

For a reviewer of ePrint 2025/753. What the paper says was read in the version dated June 17, 2026. What the project does is backed by the Lean named.

1. **The composition theorem and the non-interactive theorem have no proof in the paper.** The four reductions, Lemmas 5.11, 6.6, 7.3 and 8.4, are proved. Theorem 9.1, their composition, has a proof of one sentence. Theorem 10.3, non-interactive knowledge soundness, cites three works, none of which states the theorem needed, and its bound, equation (17), is derived nowhere. The project proves its own: `step_restore_sound` for the composition and `compiled_sound` for the compilation.
2. **Construction 10.4 absorbs in two orders.** Its prover absorbs the root with the fresh targets and then squeezes the zero-check points. Its verifier absorbs the root, squeezes, and then absorbs the targets. The two derive different challenges, so the construction is not complete as written. The interactive protocol sends the targets before the points are drawn, and the project follows that order (`stepGame`, `transcriptOps`, `compiled_complete`).
3. **The verifier does not open the new word's tree.** Its decision reads no symbol of the new word (`StepAccepts`). The new word reaches the verifier only as a root that the transcript absorbs.
4. **A verifier must reject paths of the wrong length before it hashes.** Defect 1 above.
5. **Appendix D omits a lemma.** `LinearCode.eq_liftWord_of_hammingDist_lt`, in section 2. The appendix also does not say that agreement is needed for the extension code.
6. **The bias of a sampled position is counted.** The paper sets it aside as negligible. A position is one field element reduced modulo `2^23`. The project bounds the density of the bad set under that biased draw, a factor `(1 + 2^23 / q)^132` on the miss (`v1MidDensity`, `v1MidDensity_bounds`).
7. **The sources of the coding bound** are corrected in two places, in the security argument: WHIR's Lemma 4.10 and Corollary 4.11.
8. **One permutation serves the trees and the transcript.** The paper's theorem takes two independent oracles. `compiled_sound` is for one.

## Ways this could be wrong, for a reviewer

Ranked by how much would fall.

1. **The premise that the certificate should replace the fold's role.** If the owner needs the long-run guarantee to rest on Module-SIS, this design does not provide it. Variant B is the alternative, and its size does not rule it out. Attack the two reasons section 7 gives against it, and the claim in section 4 that a late commitment cannot reuse the folds' sum-checks without a forking loss.
2. **The Lean statement may not say what this record says.** The theorems are checked by Lean. This record's reading of them is not. Read `CertAccepts`, `InRangeValid`, `SpongeCollision` and `certExtractionOf` against the prose here.
3. **The model.** One uniform permutation stands for Poseidon2, and the state hash is a fixed function beside it. Uninstantiability results for the random-oracle methodology apply.
4. **Coverage.** That every step of an accepted claim lies in a certificate, including the last step and the partial sets at the end of a run. Lean checks it (`CertLog.Binds`). An implementation that drops one conjunct leaves a step unchecked.
5. **The collision outcome.** A `SpongeCollision` counts as a valid extraction. If the state hash or the digest hash has cheap collisions between inputs in range, the theorem says nothing.
6. **The open proposition for R.** The deployed circuits evaluate the very function the ideal theorem treats as an oracle, and the ideal theorem is about other circuits. Read `two_slot_recursion_transfer` against section 8: it is the whole of the deployed scheme's security claim and nothing proves it. Check that it is well posed: what the sampled seed keys, that no instance puts a seed in its parameter words yet, and that its error is tied to nothing.
7. **The reading of R's theorems.** `V1RIdealSound` is easy to misread as a statement about the deployed scheme. Read `VariantR.IdealAccepts`, `VariantR.RAccepts`, `VariantR.IdealValid` and `V1RBridge` against the prose here. The estimates in section 5 are superseded by the Lean instance above them.
8. **Prover time.** Section 6 is an estimate from a micro-benchmark and a guessed encoding model. A real encoder without a fast transform over `F_q` could cost several times more.
9. **What 132 positions buy.** One certificate's bound is below 2^-56 at 2^64 permutation queries, and the run's is below 2^-54 for chains of up to 2^49 certificates a kind. If the owner needs a small fixed advantage against 2^64 queries or more, 132 positions do not give it.
10. **The extraction time.** No bound is proved. The paper's is quadratic in the queries for each certificate.

## Open

- **Choose between L and R.** The owner's decision. L is proved and linear in the run. Its bound loses about one bit against one certificate's, for the two circuit kinds, and nothing more over the run. R's final proof holds no exported certificate and is at most 419,573,410 field elements with nine children (Lean, `V1RProofSize`). Its ideal scheme is proved, and its deployed scheme rests on the open proposition.
- **Whether to skip the padding when a root is recomputed.** The decider and the prover hash `3^15 = 14,348,907` leaves for a word of `2^23 = 8,388,608` symbols. A root computation that skips the all-zero subtrees would take about 12.6 million calls a chain in place of 21.5 million (estimate, computed by the script, no Lean definition). It would change `decideM` and its call count, and the proofs that read the decider's trace.
- **Review by the protocol's cryptographers.** This record and the Lean statements it cites have not had it.
- **Keep the lattice fold or drop it.** With the certificate it carries no part of the long-run theorem. Dropping it would make this a hash-accumulation IVC and is a different project.
- **The light kind at a smaller exponent.** The light circuit's 118,864 columns would fit `2^17`. Lean commits both kinds at `2^19`. Whether a separate, smaller code for the light chain is worth a second layout is not examined.
- **The decider's witnesses.** A message of 16 MiB and a word of 256 MiB for each chain. Whether they can go under the existing compression.
- **Variant B's binding.** A certificate that ties hashed digits to `A z`, and the exact loss of its forking reduction.
- **Before R.** Its circuits are defined and proved (section 5). Still to do: measure Poseidon2 calls a second and Reed-Solomon encoding over `F_q` on 2^25 points that are not a subgroup, and check the step's error at a key of 2^20 elements. v1's step stays within 2^-120 up to a key of 2^21 (read, `SPEC.md`, section 3). That is not checked for the two-slot circuits.
- **Johnson-radius parameters.** The row does not fit today's key at the guessed arithmetic. Read ePrint 2025/2110 in full, and count the out-of-domain samples, before relying on it at any key.

## Revision history

- **First draft and review, 2026-12-23.** An independent review the same day corrected the rewinding count to 2^7,724 transcripts an interval, repriced variant B at 0.91 GiB, priced the loss over a run, and replaced a recommendation of L by the open choice between L and R.
- **Rewrite against the finished Lean proofs, 2026-12-23.** The earlier text was written before the non-interactive theorem and the certificate log were proved, at a code of length 2^25. This revision changes the following.
  1. Sizes are at column exponent 19: message length 2^19, code length 2^23, tree height 15, radius 3,932,160.
  2. The compiled step's soundness and the long-run theorem for L are cited as theorems. The target proposition and the error expression that the earlier text named no longer exist in Lean.
  3. The verifier's calls are 5,634 a certificate, not 5,953. The earlier count took 17 public input elements, the commitment rank. A step circuit has 8, two state hashes of 4.
  4. One certificate's bound holds up to 2^123 queries, not 2^80.
  5. The run's bound is the proved one: below 2^-41 at 2^64 queries and 16,132 certificates a kind. The earlier text computed 2^-42 from 16,137 certificates counted by slot. Lean charges both chains at the bound, 32,264 certificates.
  6. Certificates are grouped by circuit kind and tied to the run by the chained public inputs. The pending digest is dropped. The three cases the earlier text listed as unspecified are fixed.
  7. The decider costs 21,523,360 calls a chain, not the 12.6 million the earlier script counted for a code of length 2^23. The script took a tree of `2^23` leaves. Lean's tree has `3^15`, and the padding is hashed.
  8. Both kinds are committed at 2^19 columns. The earlier text put the light slot at 2^17.
  9. A collision outcome is a collision of a fixed sponge hash between inputs in range, not any two inputs with one state hash.
  10. The rows for R are recomputed at 8 public elements and marked as estimates. The rows sized for 2^30 folds are removed.
  11. The three verifier defects found during the proof are listed.
- **The bound that does not add over certificates, 2026-12-24.** The long-run theorem cited for L is `certified_knowledgeSound_trace_firstFail`. This revision changes the following.
  1. The run's bound is below 2^-54 at 2^64 queries for chains of up to 2^49 certificates a kind. The earlier figure was 2^-41 at 16,132 certificates a kind, from a sum over 32,264 certificates.
  2. Completeness is stated at every chain bound: the honest log is accepted at `bound` exactly for runs of at most `66 * bound + floor((bound - 1) / 64)` steps. The joint statement is closed at 2^30 certificates a kind.
  3. The v1 statements of the summed bound are removed from Lean. The library theorem (`certified_knowledgeSound_trace`) and the comparison figure (`v1CertError_run`) stay.
  4. The open item on a bound that does not add over certificates is closed. The row for R at 148 positions and the open item on more positions for long runs are removed: they priced a loss that the proved bound does not have.
- **Variant R in Lean, 2026-12-24.** The earlier text said that Lean had no statement about R. This revision changes the following.
  1. R has an ideal scheme with a proved theorem: below 2^-54 at 2^64 queries and at most 2^49 exported certificates a kind (`V1RIdealSound`). The earlier text expected a theorem conditional on the transfer. There is none: the transfer is an open proposition that no theorem assumes (`two_slot_recursion_transfer`).
  2. For the deployed scheme the record lists what is proved, none of it a probability: step-circuit soundness, completeness on Poseidon2, the calls of the final verifier's compiled verifiers and deciders, and the bridge at given certificates.
  3. The sizes are the Lean instance's. The compiled verifier makes 5,922 calls, not 5,901: the instance has 2^26 rows. The verifier block is 1,053,694 columns against the estimate of 885,150 plus a guess of 90,000, and the refresh circuit is 1,366,693 columns against about 1,261,000. The field arithmetic is 93,322 columns against the guess.
  4. A refresh exports three digests and not the certificate. Hashing a certificate whole would take 5,197 calls (computed).
  5. "Constant-size" is replaced by figures: 285,212,672 field elements of decider witnesses and 129,152,006 calls. The next entry corrects what they are figures of.
  6. The decisions taken in the Lean construction are listed under "Variant R" in section 7.
- **Review of the statements for variant R, 2026-12-24.** An isolated review found the open propositions degenerate and several sentences stronger than the Lean. This revision changes the following.
  1. `two_slot_recursion_transfer` and `two_slot_ideal_sponge_collision` sample a 32-byte seed that is in the parameter words of every tag and read a machine's output by a fixed code. For a fixed instance a machine that holds one collision met the first with no error and broke the second with certainty. The first also bounds the claim's steps and assumes the compiled steps sound within their error.
  2. The record no longer says that the deployed scheme inherits anything. The open proposition states its knowledge soundness outright, and the ideal theorem is evidence.
  3. The figure of 129,152,006 calls is of the compiled verifiers and the deciders. The final verifier's sponge hashes are not counted by any theorem.
  4. No theorem states the final proof's size. The 285,212,672 field elements are arithmetic on the sizes of the two decider witnesses.
  5. The separation of the certificates' tags is listed as open (`two_slot_tag_separation`).
  6. The ten-children targets are cited, the summary table labels L's and R's sizes, and the non-vacuity targets are described as accepted claims with no query-bounded prover.
- **The verifier's calls, the proof's size and the prover as a function, 2026-12-24.** The earlier text said that no theorem bounds the final verifier's sponge hashes or states the final proof's size, that the pending list has no bound by type, and that the honest prover is chosen and not query-bounded. This revision changes the following.
  1. Both final verifiers reject a pending list longer than the cap (`Final.Short`).
  2. One deployed final verification makes at most 129,153,736 calls with nine children and 129,153,838 with ten (`V1RVerifierCalls`, `V1RVerifierCallsTen`). The certificate checks and the digests are query bounds of computations. The last fold's transcript is the call count of the step circuits' operation list and is not yet a bound on the specification's fold verifier.
  3. An accepted final proof holds at most 419,573,410 field elements with nine children and 419,574,638 with ten (`V1RProofSize`, `V1RProofSizeTen`). The earlier figure of 285,212,672 is the two deciders' witnesses alone. The certificate part is at most 285,338,912 and the rest is the lattice part. No encoding of the whole proof is given.
  4. With nine children completeness is stated for provers that choose nothing (`V1RCompleteExplicit`, `V1RIdealCompleteExplicit`), checked by an audit with one named exception, the decoder inside `LinearCode.extend`.
  5. The non-vacuity targets name the run and the honest claim. `V1RIdealHonest` gives an adversary within the query bound for a run of 66 steps with one exported certificate, and `V1RIdealHonestExtracts` applies the ideal theorem to it.
  6. The honest prover's calls are theorems: at most 96,231,021,892 a certificate by recomputing every commitment (`rProveCalls`), and 344,373,767 for the two commitments (`rCommitCalls`). The count of 2^35 certificates within 2^64 calls is arithmetic on this prover's count and no bound over all provers.
- **The counted verifier, ten children, the audit and the prover's cost, 2026-12-24.** The entry above left four limitations. This revision closes three and corrects the fourth.
  1. The whole deployed final verifier is one counted computation (`VariantR.verifierM`). `RAccepts` holds on a claim exactly when the proposition it returns holds, and it makes at most 129,153,736 calls with nine children and 129,153,838 with ten (`rAccepts_iff_verifierM`, `queryBound_verifierM`, `V1RVerifierCalls`, `V1RVerifierCallsTen`). The entry above said that the last fold's 1,093 or 1,195 calls were counted on the step circuits' operation list and were not yet a bound on the specification's fold verifier. They are now a query bound of that verifier (`queryBound_foldM`). The numbers did not change.
  2. The prover as a function and the honest adversary are stated with ten children (`V1RCompleteExplicitTen`, `V1RIdealCompleteExplicitTen`, `V1RIdealExplicitNonVacuousTen`, `V1RCompleteExplicitNonVacuousTen`, `V1RIdealHonestTen`, `V1RIdealHonestExtractsTen`). The record no longer says that with ten children the certificates are chosen.
  3. The audit of the prover as a function has no exception. The step's code is built from the extension encoder alone (`LinearCode.extendOnCube`), and the audit refuses `LinearCode.extend`. The prover is still a function and not a program.
  4. The lower bound that the entry above left open is false as it was hoped: the commitment to the zero word is computed within 22 calls in the fresh tree and 17 in an accumulator's (`V1RCommitZero`). What is proved is that a computation of the commitments to `k` words of `n` rows that all differ in their first 12 elements makes at least `k · n` calls, when the tree's leaf tag differs from its node tag (`V1RCommitLower`). So 2^64 calls return at most 2^39 such commitments of 2^25 rows (`rCommitReach`). The figure of 2^35 and not 2^36 counts this prover's `commitM` alone.
  5. Nothing is proved about the number of certificates of an accepted claim. The 2^49 a kind of the ideal theorem is a bound on adversaries, and the honest prover written here stays far below it by its own count.
  6. The claims page has two more claims, `variant_r_verifier_calls` and `variant_r_accepts_iff_verifier`.
