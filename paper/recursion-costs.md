# Recursion costs: ProtogaLattice, v1 and SuperNeo

2026-10-21, updated 2026-10-23 for DR-010's step and DR-012's ring, 2026-10-27 for DR-010's one-element witness layout and DR-012's ring Φ_43, and 2026-10-28 for DR-015's merged step, v1's step since then; 2026-11-01 for DR-018's augmented circuit; 2026-11-13 for DR-022's field, ring and Poseidon2; 2026-11-14 for DR-023's challenge decoder, DR-024's 14 refresh children and DR-025's Poseidon2 instance, and for DR-026's instance, row and largest size; 2026-11-15, when the script stopped pricing DR-010's step; 2026-11-18 for DR-027's stacked step, v1's step from then, and for DR-028's one size, `2^20`; 2026-11-20 for DR-031's κ = 16; 2026-11-22 for DR-030's step on the lane cube, v1's step since then, at `2^21` and κ = 17; 2026-11-23 for DR-033's key of `2^19` ring elements (item 5). A re-review of the paper's claim that it needs less hashing and less sum-check than SuperNeo, with estimates of one fold step inside a recursive verifier circuit. The numbers come from `paper/checks/recursion_costs.py`, which asserts them. The finding on the paper is ERR-PGL-017 (`paper/errata.md`). An independent review checked the first version of this note; its findings are applied.

"Read" means a cited source says it. "Computed" means the script computes it from the formulas below. "Inferred" means this note derives it. "Measured" means a run on a machine, dated.

v1 is DR-030's step on the lane cube. It is DR-027's stacked step with the CCS's rows on the witness's lanes, on DR-015's merged sum-check, over DR-022's field and ring: `q = 2^64 − 59`, `F_q[X]/(X^64 + 1)`, `κ = 17` (DR-030), challenges of `C` in `[−2, 2]^64`, `E = F_q[u]/(u² − 2)`, and Poseidon2 with `x^7` in 8 full and 22 partial rounds, SuperNeo's instance (DR-026), a CCS of degree 7 with 4 matrices whose `2^25` rows are the lanes of a witness of `2^19` ring elements (DR-026, DR-030, DR-033), and a challenge of `C` read from 5 squeezed elements by SuperNeo's decoder (DR-023). Figures marked as DR-027's are the stacked step's at `2^20` and κ = 16, v1's step from 2026-11-18 to 2026-11-22. They were computed on 2026-11-20, and the scripts of commit `00b523b` print them. Figures marked as history are DR-010's step's, v1's before DR-015. They were computed on 2026-10-28 at that step's shape, Goldilocks with DR-012's ring Φ_43 (`N = 42`, `κ = 29`), an R1CS of `2^23` rows, and Plonky3's Poseidon2 at 600 R1CS constraints per permutation. The scripts priced that step until 2026-11-15 and no longer do. The scripts of commit `39621a4` print that step's row and the table of finding 6. Figures marked as DR-015's are that step's at v1's present field and ring and a CCS of `2^22` rows, v1's step until 2026-11-18. The scripts of commit `9425161` print them.

## Short answer

- **Less hashing: yes.** Per fold in a recursive circuit, v1 needs 4.4 to 7.7 times fewer Poseidon2 permutations than SuperNeo (computed). 4.4 is against SuperNeo's cheapest setup. DR-027's stacked step needed 5.5 to 9.7 times fewer, with 404 permutations against v1's 507 (computed, DR-027's). 94 of the 103 more are the two accumulator digests, of 1,978 elements against 1,412, and 492 of those 566 more elements are DR-030's dense multipliers (computed). DR-015's step needed 3.4 to 6.0 times fewer (computed, DR-015's). DR-010's step, before DR-015, needed 1.8 to 3.2 times fewer, against 4.3 to 7.6 for v1 at the same ring (computed then, history).
  - The saving comes from v1 having no per-fold decomposition and one small accumulator. Both rest on the bounded depth of 64 folds.
  - It does not come from fewer sum-check rounds or fewer challenge requests, which is how the paper explains it.
- **Less sum-check: no.** Since DR-015 v1 runs one sum-check per fold. Since DR-030 it has 25 rounds over the witness's `2^25` lanes, and it batches Π_NC, Π_CCS over the CCS's `2^25` rows, one a lane (DR-030), and the accumulator's claim. Every round has degree 8, for the CCS's degree 7. SuperNeo batches its constraints, norm checks and evaluation claims the same way, 25 rounds of degree 4 at the same witness size (read, computed). DR-027's stacked step ran 26 rounds at `2^20`, the 6 coefficient rounds of degree 4 (computed, DR-027's). DR-010's step ran two sum-checks, 52 rounds in all at its `2^23` rows (history).
- **The proof is smaller than printed.** A v1 fold sends 5,952 bytes, Π_CCS's readings included, against the paper's 8.13 KB. That is 0.69 times this note's reconstruction of the printed proof (computed). DR-027's stacked step sent 5,696 bytes, 0.66 times (computed, DR-027's). DR-015's step sent 15,488 bytes, 1.80 times, with its claims whole (computed, DR-015's). v1's ring element has 64 coefficients, the paper's 32.
  - Against Cyclo's reported 31.8 KB at a `2^27`-entry witness, four times v1's `2^25` lanes, v1 is 5.3 times smaller, beyond the paper's 4 times (inferred, 31,800 bytes at 1,000 bytes per KB over 5,952).
  - Against SuperNeo at `k = 11` it is 16.2 times smaller without SuperNeo's digit commitments, as the paper's tables count, and 30.4 times smaller with them. At `k = 13` the ratios are 18.9 and 35.7 (computed).

## What the paper claims

- **The abstract (line 15).** Sum-check schemes have large verifier circuits "partially because of the many random oracle invocations".
- **Line 22.** ProtogaLattice has a 4× shorter proof, 8.13 KB, "less random oracle evaluations" and a smaller verifier circuit.
- **Line 73.** Sum-check leads to large transcripts and many oracle calls, about 100 for LatticeFold+.
- **Table 2 (lines 130–132).** 6.52 KB and about 30 rounds for ProtogaLattice, against about 100 KB and more than 60 rounds for SuperNeo.

## What the protocols do per fold

Each fold folds one fresh instance (`k = 1`).

**ProtogaLattice (v1, DR-030's step on the lane cube over DR-022's ring `X^64 + 1`, `N = 64` coefficients, `κ = 17`).**
- **The merged sum-check (DR-015, DR-030).** It squeezes `α ∈ E^25`, `β_lo ∈ E^6` and `γ`, then runs `ℓ = 6 + 19 = 25` rounds over the witness's lanes, the 6 coefficient rounds first. Every round sends a degree-8 polynomial as 8 elements of `E`, since the CCS's rows live on the lanes. One polynomial batches Π_NC on the fresh witness (DR-003), Π_CCS on the CCS's `2^25` rows, one a lane (DR-026, DR-030), and the accumulator's claim at its carried point.
- **The stacked claims (DR-027).** Each instance sends the 6 values in `E` of its readings, the verifier squeezes `λ⃗ ∈ E^3`, and each instance sends one claim `Ŷ` of 2 ring elements, where DR-015's step sent 10.
- **The fold (DR-001 at degree 1).** It folds the 2 stacked rows at the sum-check's point, of degree 1. It squeezes four challenges of `C` (`σ`, `δ`, `α_f` and `c`), each from 5 field elements, the base-5 digits of their combination (DR-008, DR-023). It receives `F` (`t = 1` ring element) and no `g`.
- **The verifier** runs the final check on the values, checks `λ⃗` on each instance's values, rebuilds the input accumulator's multipliers from its generators and its vectors `K`, computes the output's `K`, and computes the output accumulator. That takes 52 products of two ring elements, 21 of them the fold's, and 1,677 products in `E` (computed; `merged_costs.py` itemizes them). DR-027's stacked verifier took 35 and 810 (computed, DR-027's), and DR-015's 64 and 1,181 (computed, DR-015's).
- **The accumulator** is one commitment (17 ring elements), the carried point `r` (25 elements of `E`, 50 field elements), the generators `λ⃗` and `μ_0` (4 elements of `E`, 8 field elements), the matrix claims' multipliers `K` (4 vectors of 64 elements of `E`, 512 field elements), the claim `Ŷ` (2), `β` (1), `e` and `u`. That is 22 ring elements in 1,408 field elements, the point in 50 and the multipliers in 520, 1,978 field elements (computed; Lean `V1LaneSizes`). The multipliers are dense, since the claims are read through `ct` on the lane cube (DR-030, section 3). DR-027's stacked step held them by their generators, 1,412 field elements at `2^20` and κ = 16 (computed, DR-027's). DR-015's held 10 ring elements of claims and 4 of `β`, 2,220 field elements (computed, DR-015's). DR-010's step held two folded points in `x` instead, 134 ring elements or 5,628 field elements (computed then, history).

**SuperNeo (read, Sections 7.3 to 7.5, at Section 8.1's parameters: `d = 64`, `κ = 15`, `log₂ m = 33`, `b = 2`, `T = 128`, R1CS with `t = 3`).**
- **Π_CCS.** It squeezes `α ∈ K^{log m}` and `γ`, then runs one sum-check of `log m` rounds. The sum-check has degree 4, from `eq · NC` at `b = 2`, and covers the constraints, the norm checks and the carried evaluation claims at once. Then the prover sends `y'_i` and `y'_{i,j}` for all `1 + k` claims, as elements of `R_K`.
- **Π_RLC.** It squeezes `1 + k` challenges of `C` and combines `1 + k` commitments of 15 ring elements each.
- **Π_DEC.** It sends `k` digit commitments and their evaluations.
- **The number of digits.** Definition 22 needs `(K + k)·T·(b − 1) < B = 2^k`. Section 8.1's `k = 13` covers up to `K = 50` fresh instances; at `K = 1`, `k = 11` is enough (computed).
- **Where the accumulator is cut.** An IVC can cut SuperNeo's fold in two places:
  - after Π_DEC, where the accumulator is `k` digit claims;
  - after Π_RLC, where the accumulator is one claim of norm `B`, 1,538 field elements, and the next step starts with Π_DEC and absorbs its messages once.
  - The second is the cheaper for SuperNeo.

## The estimates

These are per fold, with DR-008's duplex applied to every scheme (computed). The duplex is Poseidon2 over `q = 2^64 − 59`, width 16, rate 12, `x^7` with 8 full and 22 partial rounds. That is 150 S-boxes, and DR-032's row, SuperNeo's `a·b − c + s^7`, takes one row per S-box, so 150 rows per permutation.

| Scheme | Sum-check rounds | Proof (bytes) | Accumulator (field elements) | Hashed | Permutations | Hashing (rows) | Other (constraints) |
|---|---|---|---|---|---|---|---|
| ProtogaLattice as printed (reconstructed) | 30 | 8,592 | 2,622 | 8,055 | 689 | 103,350 | 12,355 |
| v1 (DR-030) | 25 | 5,952 | 1,978 | 5,797 | 507 | 76,050 | 11,635 |
| SuperNeo, `k = 13`, cut after Π_DEC | 33 | 212,544 | 19,202 | 46,805 | 3,921 | 588,150 | 52,240 |
| SuperNeo, `k = 11`, cut after Π_DEC | 33 | 180,800 | 16,258 | 39,893 | 3,342 | 501,300 | 44,862 |
| SuperNeo, `k = 11`, cut after Π_RLC | 33 | 180,800 | 1,538 | 26,645 | 2,240 | 336,000 | 44,862 |
| SuperNeo, `k = 11`, Π_RLC, `log₂ m = 30` | 30 | 180,608 | 1,532 | 26,609 | 2,235 | 335,250 | 44,808 |

What the columns mean:
- "Hashed" counts the field elements the step absorbs, plus the accumulator twice. The circuit hashes the input and output accumulators for its public input (DR-008).
- "Hashing" is the permutations times 150 rows.
- "Other" counts R1CS constraints, each one row of `F'` (DR-018's augmented circuit, below):
  - ring products, at `2N − 1` constraints for two variable ring elements, 127 in v1's ring and in SuperNeo's degree-64 ring and 63 in the paper's `X^32 + 1`;
  - `N` constraints for a ring element times a scalar;
  - 3 constraints per product in `E`;
  - the sum-check verifiers' work in `E`.

About the rows:
- SuperNeo's proof column includes Π_DEC's digit commitments. Without them it is 112,704 bytes at `k = 13` and 96,320 at `k = 11`.
- The "as printed" row reconstructs the paper's own accounting from Table 4 at `d = 2`, Appendix C's eq. (7), and `x_RP` as a point and one value. It gives 8.39 KiB, while Table 5 prints 8.13 KB; we have not found the difference. Table 2's 6.52 KB is about the fold message alone, 26 ring elements or 6.5 KiB (inferred).
- The printed row and SuperNeo price a challenge of `C` at 2 squeezed elements, a packed sample. v1 prices DR-023's decoder, 5 elements per challenge. Before DR-023 v1 read 64 elements per challenge.
- DR-027's stacked step had 26 rounds, 5,696 bytes, 1,412 field elements, 4,569 hashed elements and 404 permutations, 60,600 rows of hashing and 8,283 other constraints (computed, DR-027's).
- DR-015's step had 28 rounds, 15,488 bytes, 2,220 field elements, 7,537 hashed elements and 651 permutations, 97,650 rows of hashing and 13,079 other constraints (computed, DR-015's).
- DR-010's step, before DR-015, had 52 rounds, 14,384 bytes, 5,628 field elements, 14,281 hashed elements and 1,229 permutations, 737,400 constraints of hashing and 12,694 others (computed then, history). v1 at the same ring had 29 rounds, 8,240 bytes, 1,810 field elements and 518 permutations (computed then).

## Findings

1. **v1 hashes 4.4 to 7.7 times less than SuperNeo** (computed). Hashing is 87% of v1's counted circuit rows, so it decides the comparison.
   - **SuperNeo's cost** is its decomposition. Every fold produces `k` digit claims, each with its own commitment and evaluations, 16,192 field elements at `k = 11`. It also absorbs `y'` for `1 + k` claims, 6,144 elements.
   - **Where SuperNeo pays it.** Cut after Π_DEC, the digits are the accumulator and are hashed twice per step. Cut after Π_RLC, they are absorbed once, which gives the 4.4.
   - **v1** has one commitment and no decomposition. Since DR-015 its accumulator carries one point instead of two folded points, and since DR-027 one stacked claim of 2 ring elements at it instead of 10 ring elements of claims. Since DR-030 it also carries the matrix claims' dense multipliers, 512 field elements. It is 1,978 elements, hashed twice, 68% of the elements v1 hashes (computed). DR-027's stacked step's was 1,412 elements, 62% (computed, DR-027's).
   - **Witness size.** With SuperNeo's `κ` and `k` held fixed, the ratio barely moves with the witness size, 4.41 at `log₂ m = 30` against 4.42 at 33 (computed).
2. **The sum-check is not smaller.** Since DR-030 v1 runs one sum-check of 25 rounds per fold, all of degree 8, 6 over the coefficients and 19 over the positions (computed). SuperNeo runs 25 at the same witness size, `2^25` entries, one sum-check of degree 4. For SuperNeo that assumes its constraint count is at most the witness length, since `m` covers both. v1 needs the same, a CCS of at most `2^25` rows, one a lane (DR-030). DR-027's stacked step ran 26 rounds at `2^20`, 6 of degree 4 and 20 of degree 8 (computed, DR-027's). DR-010's step ran 52 rounds, 23 of degree 3 in Π_CCS and 29 of degree 4 in Π_NC (history).
   - Table 2's "~30" for ProtogaLattice matches Π_NC's rounds; Table 4 adds the fold's 3 (inferred). The paper has no Π_CCS. It folds constraints over `R_q`, and for circuits over `F_q` that embedding is not sound (ERR-PGL-018). v1's merged sum-check has Π_NC's 25 rounds, with Π_CCS and the accumulator's claim batched into them.
   - Table 2's "> 60" for SuperNeo does not follow from SuperNeo's protocol. It is one sum-check of 33 rounds at its parameters, then three one-message steps, `y'`, `ρ` and Π_DEC (read).
   - Counting `α`'s elements as separate oracle calls would give about 66 for SuperNeo. The same count gives about 56 for Π_NC alone (inferred).
3. **What the oracle-call claim means.**
   - **As requests or rounds,** the claim does not hold. A squeeze of `n` elements costs `⌈n/12⌉` permutations at most, and absorbing costs one permutation per 12 elements (DR-008). v1 squeezes 140 field elements per fold, 20 of them for its four challenges of `C` and 6 for `λ⃗`, and SuperNeo 158 with packed challenges (computed).
   - **As permutations,** it is true, 507 against 2,240 to 3,921 (computed). The difference comes from the data each scheme hashes, not from the number of requests.
4. **The saving rests on bounded depth.** v1 avoids SuperNeo's per-fold decomposition because an accumulator takes at most 64 folds (DR-002). That is Cyclo's trade too. SuperNeo decomposes at every fold and has unbounded depth. The paper's unbounded depth relies on PGL-Boot, which has no composition argument (ERR-PGL-016) and is deferred in v1.
   - At bounded depth, the fair comparison is with Cyclo. v1's proof is 5,952 bytes against Cyclo's reported 31.8 KB at a `2^27`-entry witness (read, Cyclo's Table 1), four times v1's witness in lanes. Cyclo's hashing is not modelled here.
   - Against SuperNeo, v1 trades unbounded depth for its 4.4 to 7.7.
5. **The printed sizes miss two costs.**
   - The fold's degree is `log m + 1`, 26 at Table 3 and 24 at DR-010's step, not 2 (ERR-PGL-014).
   - With the Neo embedding, `ŷ` is 2 ring elements and `x_RP` is 50 ring elements (DR-003), not a point and one value.
   - **At Table 5's size** a corrected fold sends 15,232 bytes, 1.77 times the reconstruction (computed).
   - **DR-010's step** sent 14,384 bytes with a 5,628-element accumulator, 1.67 and 2.15 times the reconstruction (computed then, history).
   - **v1 since DR-015** avoids both costs. Its accumulator carries its point instead of folding it, so the fold has degree 1, and the claims are ring elements at that point. Since DR-027 each instance sends its readings' values and one stacked claim of 2 ring elements. Since DR-030 it sends 5,952 bytes with a 1,978-element accumulator at `2^19` (DR-033), 0.69 and 0.75 times the reconstruction, Π_CCS's readings included (computed). DR-027's stacked step sent 5,696 bytes with a 1,412-element accumulator, 0.66 and 0.54 times (computed, DR-027's). DR-015's step sent 15,488 bytes with a 2,220-element accumulator, 1.80 and 0.85 times (computed, DR-015's). v1 also differs in its ring, `N = 64` against the paper's 32, and in its rank, `κ = 17` against 54 (DR-022, DR-030).
6. **DR-006's block tensors (B) traded a smaller proof for a dearer recursion,** at DR-010's step (history). DR-015's fold folds no point, so (B) does not apply to v1. Blocking the range rows alone saved nothing there. Since DR-010's one-element layout their degree, 24, was the claim rows' (computed from the degrees). Blocking both kinds of rows, the script of 2026-10-27 priced every block size per fold, at DR-012's ring (computed then):

   | Block bits | Fold degree | `x` (ring elements) | Proof (bytes) | Accumulator (field elements) | Permutations | Verifier R1CS |
   |---|---|---|---|---|---|---|
   | 1 (DR-010's step) | 24 | 100 | 14,384 | 5,628 | 1,229 | 750,094 |
   | 2 | 13 | 192 | 10,688 | 9,492 | 1,834 | 1,115,336 |
   | 3 | 9 | 248 | 9,344 | 11,844 | 2,212 | 1,343,932 |
   | 4 | 7 | 360 | 8,672 | 16,548 | 2,989 | 1,814,684 |
   | 6 | 5 | 904 | 8,000 | 39,396 | 6,790 | 4,118,628 |
   | 8 | 4 | 2,568 | 7,664 | 109,284 | 18,435 | 11,177,852 |

   Every figure below is of that date and shape (computed then).
   - Every block size cost the recursive verifier more than it saved in proof. 2-bit blocks cut the proof by 26% and raised the verifier's constraints 1.49 times. 6-bit blocks cut it by 44% and raised them 5.49 times. From 4-bit blocks on, a fold took more permutations than SuperNeo's 2,240 cut after Π_RLC. 3-bit blocks took 2,212.
   - The cause is `x`. It carries each block's tensor, `2^b` elements of `E`, as full ring elements once folded, and the circuit hashes the accumulator twice per step.
   - DR-014's run package barely moved. At 64 steps it shrank by 236,544 to 430,080 bytes out of 2,820,116,488, at most 0.015%, since the final witness was 2,818,572,288 of them. DR-018's Phase 8 deleted the run package.
   - The step's knowledge error stayed that step's `2^−120.11`. The fold's term, `d/|C|`, was far below Π_NC's.
   - Moving the claim rows to a shared point as well, DR-006's (C) in merged form, is DR-015, v1's step from 2026-10-28 to 2026-11-18. At DR-012's ring it had 8,240 bytes, 1,810 field elements and 518 permutations, below every row of this table in the accumulator and the permutations (computed then). At v1's present field and ring and `2^22` rows it had 15,488 bytes, 2,220 field elements and 651 permutations. DR-027's stacked step, v1's from 2026-11-18, had 5,696, 1,540 and 436 at `2^20` and κ = 18, and 5,696, 1,412 and 404 at κ = 16 (computed then). DR-030's step on the lane cube, v1's since 2026-11-22, has 5,952, 1,978 and 507 at `2^19` and κ = 17 (computed).
   - DR-022 and DR-023 priced the table again at their shapes, and DR-006's Status has the figures of each date. This note no longer states DR-026's repricing at degree 7 and `2^22` rows, which the script dropped on 2026-11-15.

## DR-018's augmented circuit

Added 2026-11-01 as DR-018's Phase 0, which chose the shape of the constraint system before any circuit was written. DR-019 replaced Phase 0's choice by the row `a·b·b = c` on 2026-11-10, and DR-026 gave that row its fourth form on 2026-11-14. DR-032 replaced it by SuperNeo's row `a·b − c + s^7` on 2026-11-23, with DR-026's form `s^7`. `F'`'s counts are Lean's since. From DR-027 `F'` was the stacked step's in one slot (`StackFPrimeV1`), and since DR-030 it is the lane step's (`LaneFPrimeV1`). This section stays as Phase 0's estimate, recomputed at DR-022's field and ring, DR-023's decoder, DR-026's Poseidon2, row and sizes, DR-030's step on the lane cube, DR-032's row and DR-033's key of `2^19` ring elements. The script prices `F'`, the step circuit of HyperNova's Construction 2 over v1's step, without the application `F`, at every step size `m = 2^hi` from `2^16` to v1's `2^19` (computed):

- **The step's verifier at that size.** The transcript, the two accumulator digests, and the ring and `E` products, as in the table above. The sum-check has `6 + hi` rounds and the accumulator carries `6 + hi` coordinates, so both shrink with the step. The transcript also absorbs the public state, one more permutation at `2^19`.
- **The two state hashes** `h_i` and `h_{i+1}` of `(pp, i, z_0, z_i, acc/digest)`, at a state `z` of one element. Each takes one permutation; the accumulator's digest is the one the transcript absorbs.
- **The challenges of `C`.** Each of the four is DR-023's decoder on 5 squeezed elements. That is five canonical 64-bit decompositions, 67 rows each as in SuperNeo's `CanonicalU64` for Goldilocks, then 109 base-3 digits of the quotient, two rows each, three rows per coefficient to keep it in `[−2, 2]` (DR-032), and for each of SuperNeo's 7 moduli one row of the identity and 7 base-3 digits of its check quotient, two rows each. That makes 850 rows per challenge, 3,400 in all, Lean's count too (`drawFC_sized`). A challenge in `E` is two squeezed elements as they are.
- **DR-014's public term** `P_l(ρ)`, at the sum-check's whole point. One `eq` per cell of a public column, `2w = 8` cells.
- **HyperNova's base case.** Whether `i = 0`, then `U_{i+1}` is empty or the fold, `z_i = z_0`, and otherwise `u_i`'s output state is `h_i`.

On the lane cube the CCS's rows are the step's `2^(6 + hi)` lanes, far more than `F'` uses. v1's layout puts every column but the constant one on its own ring element, so the step's size is set by the columns. They are the rows, since each row outputs one new value, plus the advice, which is `pp`'s digest, `i`, `z_0`, `z_i`, `U_i`, `u_i` and `π_i`. What is left of `2^hi` is the room for `F`.

The script prices one shape, v1's row `a·b − c + s^7` (DR-032), with `s = 4` matrices and degree 7. An S-box `x^7` takes 1 row, a permutation 150. Every round sends 8 elements of `E` (computed). The rows are the hashing, the challenges of `C`, the ring and `E` products, and the base case.

| `hi` | Permutations | Hashing | Challenges of `C` | Ring and `E` products | Base case | Rows | Columns | Room for `F` | Proof (bytes) | Accumulator | Witness | Step error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 503 | 75,450 | 3,400 | 12,001 | 1,979 | 92,830 | 96,602 | none, −31,066 | 5,568 | 1,972 | 32 MiB | `2^−120.29` |
| 17 | 505 | 75,750 | 3,400 | 12,079 | 1,981 | 93,210 | 97,000 | 34,072 | 5,696 | 1,974 | 64 MiB | `2^−120.23` |
| 18 | 508 | 76,200 | 3,400 | 12,157 | 1,983 | 93,740 | 97,548 | 164,596 | 5,824 | 1,976 | 128 MiB | `2^−120.17` |
| 19 | 510 | 76,500 | 3,400 | 12,235 | 1,985 | 94,120 | 97,946 | 426,342 | 5,952 | 1,978 | 256 MiB | `2^−120.12` |

The step error is `v1_security.py`'s exact knowledge error of the interactive step at that shape. DR-027's stacked step's `F'` took 76,734 columns at `2^20` in this estimate (computed, DR-027's). DR-015's step's took 120,998 columns at `2^20` and 121,746 at `2^22` (computed, DR-015's).

**Findings.**

1. **The estimate needs a step of `2^17`.** At `2^16` `F'` is short by 31,066 columns. At `2^17` it takes 97,000 and leaves 34,072 for `F`, and at `2^18` it takes 97,548 and leaves 164,596 (computed). Hashing is 81% of its rows at `2^18` (computed). At v1's `2^19` `F'` hashes 510 times, the step's 507, one more for the public state in the transcript and the two state hashes, and leaves 426,342 columns for `F` (computed). Lean's `F'` in one slot is larger than this estimate. It has 94,374 columns by 94,445 rows at `2^19` (Lean `laneFPrime_v1_sized`), and its inputs 3,843 columns (Lean `laneInSlot_width_v1`), 98,217 in all. A block starts at column 98,226 and has 426,062 columns of room (Lean `v1_laneFirstColumn`, `LaneFPrimeV1`; read from `vectors/lane_package/fprime_v1.json`). DR-027's stacked `F'` had 88,562 rows and 88,491 columns at `2^20` and κ = 16, against the two-slot `F'`'s 135,363 and 135,291 (Lean then, `StackFPrimeSized`, `StackFPrimeV1`).
2. **One row per S-box.** A permutation is 150 rows, 76,200 rows of hashing at `2^18` (computed). The challenges of `C` are 3,400 rows, 4% of the rows at `2^18` (computed).
3. **The step keeps its 120 bits at every size up to v1's `2^19`** (computed). The error is `2^−120.17` at `2^18` and `2^−120.12` at `2^19`. At κ = 17 on v1's key of `2^19` ring elements the chain's bound, 16,777,216, gives 177.40 bits in the lattice estimator's default model and 137.27 in ADPS16 quantum core-SVP (computed, `msis_cost.py`).
4. **The prover is linear in the step** (measured 2026-11-01, before DR-022, over Goldilocks and DR-012's ring, with `crates/protogalattice/examples/memory/`, an R1CS chain run for two steps, one run per size, on one core of an Apple M5 Pro). A step takes 25.7 s at `2^17` and 104.2 s at `2^19`, and the run peaks at 131 and 508 MiB, about 1,015 bytes per witness element. At `2^21` a step takes 420.6 s and the run peaks at 1,744 MiB, 872 bytes per element. A 64-step run at `2^19` would take about 1.9 hours on one core (inferred). After the prover changes of 2026-11-02, on all cores of the same machine, a step takes 5.46 s at `2^19` and 22.01 s at `2^21` (measured by the prover session, before DR-022), so the 64-step run takes about 6 minutes (inferred). The chain has fewer cells per row than `F'`, whose Poseidon2 rows read up to 16 state values; `crates/DESIGN-HISTORY.md` measured 27% more time at 64 cells per row.
5. **The choice (history).** DR-018's Phase 0 chose R1CS on 2026-11-01, over Goldilocks with Plonky3's degree-7 S-box. DR-019 replaced it on 2026-11-10 by the row `a·b·b = c`, one row per S-box, and DR-022 moved the S-box to `x^3`. DR-026 moved it to SuperNeo's `x^7` on 2026-11-14 and gave the row the form `s^7`, so an S-box is still one row. DR-032 kept that form in SuperNeo's row `a·b − c + s^7` on 2026-11-23.

## Limits of the model

- **One hash for all schemes.** Every scheme is priced with DR-008's Poseidon2 over v1's `q`, so only the data differs. SuperNeo would use its own field and parameters.
- **Not counted per fold:** the step's own constraint system, the small public-input hash, the challenges' reduction from field elements to coefficients, and SuperNeo's range checks on the split public input. DR-018's `F'` counts the hash and the reduction for v1.
- **`F'`'s gadgets here are Phase 0's design estimates.** Lean's `LaneFPrimeV1` counts the circuit itself. The 67 rows of the canonical decomposition are SuperNeo's for Goldilocks, an estimate for `q = 2^64 − 59`; the rest follows from the formulas in the script. The application's state is one element; each further 6 elements add one permutation to each state hash.
- **SuperNeo's `κ`** comes from Section 8.1, which is sized for a `2^33`-entry witness. It is not re-derived for `k = 11` or for `2^30`; a smaller `B` or witness would only make the MSIS assumption easier.
- **Cyclo** appears only through its reported proof size.
- **Ring products** use the evaluation trick.

## What this means for v1

- For recursion, v1 is 4.4 to 7.7 times cheaper per fold than SuperNeo, at a depth of 64 folds per accumulator (computed).
- The accumulator, hashed twice per step, is 68% of the elements v1 hashes (computed). This note named two levers at DR-010's step, and v1 now has both:
  - A smaller accumulator, by moving all the claims to one shared point. DR-015 did this. At DR-012's ring it took the accumulator from 5,628 to 1,810 field elements and the permutations from 1,229 to 518 per fold (computed then). At v1's present field and ring and `2^22` rows DR-015's step had 2,220 and 651. DR-027's stacked claims took them to 1,540 and 436 at `2^20` and κ = 18, and to 1,412 and 404 at κ = 16 (computed then). DR-030's lane cube makes the multipliers dense, 520 field elements in place of 28, and takes them to 1,978 and 507 at `2^19` and κ = 17 (computed).
  - One row per Poseidon2 S-box. DR-032's row with DR-026's form `s^7` does this, and with DR-026's instance, `x^7` in 8 + 22 rounds, a permutation is 150 rows, 76,050 rows of hashing per fold (computed). On the row `a·b·b = c` the same S-boxes took two rows each, 300 per permutation (computed, DR-025).
