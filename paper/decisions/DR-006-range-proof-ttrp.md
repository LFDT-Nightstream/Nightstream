# DR-006: TTRP as v1's range proof

Status: **Accepted** for v1, 2026-10-21, by the user. v1 keeps Π_NC (DR-003) and does not adopt TTRP. Options (B) and (C) below are **deferred** as potential improvements. **Updated for DR-010 and DR-012**, 2026-10-23: the numbers are at v1's Goldilocks ring with DR-010's step, and (B) and (C) pay off only if they also cover DR-010's claim rows. **Updated for DR-010's one-element layout**, 2026-10-27: the witness is `2^23` ring elements, so the range rows have degree 24, the claim rows' degree, and the fold runs at 24; blocking the range rows alone now saves nothing. **Updated for DR-012's ring Φ_43**, 2026-10-27: every size below is at 42 coefficients and 336-byte ring elements. **Amended by DR-015**, 2026-10-28: option (C) is adopted in merged form. One sum-check runs Π_NC, Π_CCS and the accumulator's claims, the accumulator carries the sum-check's point, and the fold runs at degree 1 (DR-015). (B) stays deferred, and does not apply to v1's step, which folds no point. The findings and the tables below are at v1 before DR-015, DR-010's step with the fold at degree 24; the TTRP decision stands. Not confirmed with the paper's authors. **Amended by DR-022**, 2026-11-13: the findings and tables below stay at DR-012's ring. At DR-022's, `F_q[X]/(X^64 + 1)` splits into two slots `F_{q^32}`, so a slot element is 256 bytes and a ring element 512, and TTRP's projected dimension is `64 · 2^23 = 2^29` coefficients with no padding (inferred, from DR-022's splitting). v1's step sends `F` in 1,536 bytes, and its proof is 11,584 bytes, with an accumulator of 2,030 field elements and 593 permutations per fold (Lean `V1Sizes`, `V1ProofLen`; `recursion_costs.py`). `recursion_costs.py` priced (B) at the new field, at commit `0addc0c`. 4-bit or 6-bit blocks took 4,348 or 10,140 permutations per fold against that step's 1,665, 2.56 or 5.95 times the verifier's constraints, and 2-bit blocks 1.53 times for a 28% smaller proof (computed then). **Amended by DR-023**, 2026-11-14: a challenge of `C` squeezes 5 elements instead of 64 (DR-008), so v1's step hashes with 573 permutations per fold. At DR-010's step 4-bit or 6-bit blocks took 4,333 or 10,125 permutations per fold against 1,650, 2.57 or 6.00 times the verifier's constraints, and 2-bit blocks 1.54 times (computed then by `recursion_costs.py`, at commit `cbbe34e`). **Amended by DR-026**, 2026-11-14: v1's witness is at most `2^22` ring elements, `2^28` coefficients. v1's step sends `F` in 2,048 bytes, and its proof is 15,488 bytes, with an accumulator of 2,220 field elements and 651 permutations per fold (Lean `V1Sizes`, `V1ProofLen`; `recursion_costs.py`). The figures for option (B) above and below are at the shape of their date, a CCS of degree at most 3 at `2^23` rows. **Amended** 2026-11-15: `recursion_costs.py` no longer prices (B) or DR-010's step, since (B) does not apply to v1's step. Each figure for (B) in this record was computed at its date. The script of commit `39621a4` prints the table of 2026-10-27 at DR-012's ring, and the scripts of `0addc0c` and `cbbe34e` print DR-022's and DR-023's figures (checked 2026-11-15).

The record marks where its claims come from. "Read" means a cited paper says it: TTRP is `docs/Succinct-Shortness-Check-Under-a-Few-Kilobytes-via-Tensor-Train-Random-Projections_2026-2146.md` (ePrint 2026/2146), and Cyclo is `docs/Cyclo-Lightweight-Lattice-based-Folding-via-Partial-Range-Checks_2026-359.md`. "Computed" means `paper/checks/range_options.py` prints it. "Estimated" means arithmetic with constants left out. "Inferred" means this record derives it. "Lean" means a Lean target proves it.

## Problem

Under DR-003, Π_NC's output claim is `ŷ = Σ_j eq(r'_hi, j)·w_j`, and the fold carries `r'_hi` in `x_RP`. So the range rows have degree `log m + 1 = 24` at v1 (ERR-PGL-014, Lean `totalDegree_ncFRP_le`, `v1_shape`). Under DR-010 the fold also carries Π_CCS's claim rows, of degree `log n + 1 = 24` at v1, which have the same shape over Π_CCS's point `u`. At `k = 1` the fold sends 26 ring elements (8736 bytes), against 4 at degree 2. At `k = 2` it would send 325 instead of 6 (computed). TTRP, a shortness check by tensor-train random projections, is a candidate of lower degree. This record asks whether TTRP lowers the degree, and whether it beats Π_NC at v1.

## What TTRP does

Read in TTRP:

- The verifier samples `k` rows, each a tensor train of `μ` ternary cores of internal rank `c` (Definition 4, line 309). The prover sends the projection `y_0 ∈ Z_q^k` of `cf(vec(W))`, and the verifier checks `‖y_0‖_2 ≤ B̂` (Figure 1, line 446).
- A random `Γ` batches the `k` rows into `k'` ring claims. A degree-2 sum-check then reduces them to one evaluation claim `w_r = mle[vec(W)](r)` at a fresh point `r` with `log(mr)` coordinates, which is appended as a new constraint (line 493, Corollary 1 at line 495).
- The guarantee is approximate and in ℓ2. The extracted witness has norm up to `B̃ = slack·B`, with slack `2^7` or `2^10` in Table 4 (line 700).
- Completeness error is at most 1/2 (Theorem 4, line 427, a Markov bound per Remark 2, line 461), so the honest prover reruns with new challenges up to half the time.
- The prover sends `k` elements of `Z_q`, `k' + 1` ring elements and `2 log(mr)` elements of `F_{q^e}` (Lemma 6, line 519), where `F_{q^e}` is the CRT slot field of `R_q` (Corollary 1, line 495). That is about 3.9 KB in Table 1 (line 131).
- Table 4 fixes the projection error at `p ≈ 2^−90` (line 685).
- The paper says that in folding schemes its verifier circuit is much larger than Cyclo's, because of the cores (line 623).

At v1, `q ≡ 26 (mod 43)` has order 42, so `R_q` is one slot, `F_{q^42}`, and each of those sum-check elements takes 336 bytes (computed, consistent with DR-012, since Φ_43 is irreducible).

## Findings

**1. TTRP's output has the same shape as Π_NC's, so TTRP alone does not lower the fold degree.** Π^TTRP ends with `Σ_z eq(r, z)·W_z = w_r` (read, line 493). Folded with `r` in `x_RP`, that constraint has degree `log m + 1`, 24 at v1, exactly like DR-003's `f_RP` (inferred). TTRP's claim is already over `R_q`, so it would not need DR-003's embedding, but its degree is the same.

**2. Folding the projection rows directly lowers the degree, but puts the cores in the accumulator.** The `k'` claims `y' = Γ M w̄` are linear in `w` (after conjugation, line 493). Each entry of `M` is a product of one entry from each of the `μ` cores, so the coefficients have degree `μ` in the core entries and degree 1 in `Γ`. As rows of `f` they have degree `μ + 2`, or `μ + 1` without `Γ` at the price of sending `k` ring elements (inferred). This is one reading of "degree μ"; Open lists the other. But PGL-Fold folds `x_RP` linearly, so the accumulator would hold every core entry as a full ring element. The smallest projection matrix the script finds at v1 has `2^21.6` entries (computed), about 1 GiB as ring elements. Reusing one projection for every fold would take the cores out of `x_RP`. But TTRP's bounds hold for a vector fixed before the cores are drawn (read, Theorems 2 and 3). A prover that knows the matrix in advance can choose its witness to fit it (inferred).

**3. Used as a drop-in replacement, TTRP is larger and looser than Π_NC at v1, and much heavier for the verifier.** v1's fresh witnesses are ternary (`B = 1`, `b = 2` in Π_NC). TTRP lets Cyclo drop its decomposition and extension commitments (read, lines 121 and 615–617). That its cost does not grow with the witness bound is inferred. That advantage does not apply when `B = 1`.

| At v1 | Π_NC (DR-003) | TTRP |
|---|---|---|
| Proof per fresh input | 2528 bytes (Lean formula `Params.ncProofBits`, computed) | 18800 bytes at the paper's `k = 292` and `p ≈ 2^−90`. At `p ≤ 2^−120`: 18208 bytes with `2^28.3` core entries, or 22664 to 32216 bytes for the configurations with the smallest matrices, `2^21.6` to `2^22.6` entries (computed) |
| What it proves | every coefficient in `{−1, 0, 1}` (Lean `NCRingSound`) | ℓ2 norm at most slack times `B` |
| Extracted fresh bound | ℓ∞ at most 1 | ℓ2 at most `2^21.2` (slack `2^7`) or `2^24.2` (slack `2^10`) (computed) |
| Completeness | perfect (Lean `NCComplete`) | error up to 1/2 (read) |
| Soundness error | between `2^−121` and `2^−120` (`V1KnowledgeErrors`) | `2^−90` in Table 4. `2^−120` needs at least 206 rows; the limit as `c` grows is `120/log₂(3/2) ≈ 205` (computed) |
| Verifier samples per fold | 59 elements of `E`: `α`, `γ` and 29 sum-check challenges (inferred) | every core entry: `2^21.6` ternary values for the smallest matrix found, `2^28.3` for the smallest proof (computed) |
| Prover's projection | none; a degree-4 sum-check over `2^29` coefficient slots (inferred) | about `2^41` operations over `Z_q`, from Lemma 6's `O(k c m φ)` (estimated) |
| Fold degree | 24 | 24 (finding 1) |
| Lean | proved (DR-003) | nothing |

The looser bound is not free. v1's extraction and MSIS bounds are in ℓ∞ and use the exact fresh bound 1 (`Params.freshExt`, DR-004). With TTRP every one of them would be redone in ℓ2, and κ = 29 would need a new estimate (inferred).

**4. At v1's q, TTRP's overflow condition and its verifier's block structure rule out most of its parameter range.** Theorem 3 (line 403) needs `B < q/(2^{μ+1} √θ c^{μ−1} m)`, where `m` is the projected dimension, `42 · 2^23 ≈ 2^28.39` coefficients at v1. This is a sufficient condition, from a worst-case bound on the projection (line 413). The proof of Theorem 4 applies Theorem 3 at the extraction threshold `B̃` (read, lines 835–837). There the condition reads `B̂ < q/(2^{μ+1} c^{μ−1} 2^{28.39})`, with `B̂ = √(k (c/2)^{μ−1})·2^{14.20}` for a ternary witness (inferred). With `p ≤ 2^−120` and `c` from 2 to 40, all computed:

- `μ = 6` and `μ = 7` never fit.
- `μ = 5` fits only at slack `2^10`, with `c = 3` or `4` and `k` from 1227 to 1897.
- `μ = 4` needs `c ≤ 8` and `k ≥ 446`.
- `μ ≤ 3` fits easily.

Table 4's own `m = 2^24` row (`μ = 4`, `c = 10`, `k = 292`) fails, with `B̂ ≈ 2^21.77` against a limit of `2^20.64` (computed). The paper is not consistent here. Section 7.1 states a different no-overflow condition, `(B̃/B)² < q/2` (line 639), and the Table 4 search checks Theorem 2's probability bound (line 685).

The verifier's efficient evaluation also splits the TT into blocks of `ℓ = log d` bits: `ν/ℓ` spatial cores and `log φ/ℓ` coefficient cores (Lemma 6's proof, line 533). At v1 `ν = 23`, and with the 42 coefficients padded to 64 slots, as Π_NC pads them, `log φ = 6`. Blocks of `ℓ = 6` bits give `μ = 5`, the last of 5 bits, which fits only at slack `2^10` with `c = 3` or `4` (inferred for the block count; computed for the fit).

**5. Two other changes lower the degree and keep Π_NC.**

- **(B) Block tensors in `x_RP` (inferred).** Split the 23 coordinates of `r'_hi` into `β` blocks. The verifier computes the tensor `(eq(r'_block, u))_u` of each block, and `x_RP` carries these tensors instead of `r'_hi`. `eq(r'_hi, j)` is the product of one entry per block (the script checks this on a random instance), so `f_RP` has degree `β + 1`. Multiplication in `E` is bilinear over `F_q`, so storing each element of `E` as `ν = 2` coordinates adds no degree. For a fresh input `f_RP` takes the same value as DR-003's, so Π_NC's soundness and DR-003's embedding apply unchanged. DR-001's fold works for any polynomial `f_RP` and any `x_RP` that the verifier computes, as Lean's `stepComplete` and `stepSound` already state. DR-010's claim rows have the same form over Π_CCS's point `u` (23 coordinates), so the same blocking applies to them. Blocking only the range rows leaves the fold at the claim rows' degree 24. The cost is a larger `x` in the accumulator. Computed at v1, blocking both kinds of rows:

| Block bits | Blocks of `r'_hi` | Fold degree | Accumulator `x` (ring elements) | Fold message at `k = 1` | At `k = 2` |
|---|---|---|---|---|---|
| 1 (DR-010's step) | 23 | 24 | 100 | 26 ring elements, 8736 bytes | 325 |
| 3 | 8 | 9 | 248 | 11, 3696 bytes | 55 |
| 4 | 6 | 7 | 360 | 9, 3024 bytes | 36 |
| 6 | 4 | 5 | 904 | 7, 2352 bytes | 21 |
| 8 | 3 | 4 | 2568 | 6, 2016 bytes | 15 |

  Blocking the range rows alone saves nothing: their degree, 24, is already the claim rows' (computed). Before DR-010's one-element layout it saved one ring element, 432 bytes.

- **(C) A shared-point sum-check before the fold.** This is DR-003's open item. Cyclo does it (read, Cyclo Figure 3 step 4, lines 497–503), and so does SuperNeo's Π_CCS (read, DR-003). A sum-check moves the accumulator's range claim and the fresh one to one new point. The accumulator then carries its point instead of folding it, so `f_RP` has constant coefficients in that step and degree 1. The same step can move DR-010's claims. With both moved, the fold's degree is at most 2 (inferred), and it sends 4 ring elements, 1344 bytes, plus about 7040 bytes of sum-checks and new claims if they run over `E` as in DR-003 (estimated): 29 and 23 rounds of 2 elements, and the accumulator's and the fresh input's claims. Moving only the range claims keeps the degree at 24, costs about 2272 bytes and saves nothing. Over `R_q`'s slot, as Cyclo runs it (line 503), the sum-check elements are 21 times larger (336 bytes against 16, computed). It changes the accumulator relation and Corollary 1, so DR-001's composition needs a new step in Lean. At `k = 2` it sends 6 ring elements, against 15 or 21 for (B) with 8-bit or 6-bit blocks and 325 today (computed).

## Decision

v1 keeps Π_NC, as DR-003 specifies, at fold degree 24 until DR-015 (inside the merged sum-check, at fold degree 1, since), and does not adopt TTRP:

- It does not lower the degree (finding 1).
- The variant that does lower it is infeasible (finding 2).
- At v1's ternary witnesses it is larger, approximate and much heavier for the verifier (findings 3 and 4).

The degree of the range and claim rows costs 22 ring elements (7392 bytes) per fold at `k = 1`, out of 11264 bytes for the fold message and Π_NC together, 65.6%; the range rows alone add nothing, since their degree is the claim rows' (computed). A lower degree would also cut the honest prover's work and the binding extractor's `d + 1` rewinds (inferred).

v1 paid that cost until DR-015. Each fold sent 8736 bytes of fold message and 2528 bytes of Π_NC, after Π_CCS's 3120, and every step at this degree is proved in Lean (DR-003, `stepNC`, `StepNC`). Since DR-015 (2026-10-28) v1's fold has degree 1 and sends `F` only, 1,008 bytes, and a step's proof is 8,240 bytes (Lean `V1ProofLen`).

## Deferred improvements

The user chose on 2026-10-21 to keep v1 at degree 25 for now, the degree that is already proved (24 since DR-010's one-element layout), and to keep (B) and (C) as potential improvements.

- **(B) block tensors** is the smaller change. Applied to the range and claim rows, 4-bit or 6-bit blocks drop the fold degree to 7 or 5. That saves 5712 or 6384 bytes per fold (computed), and the accumulator's `x` grows from 100 to 360 or 904 ring elements. Applied to the range rows alone it saves nothing. Priced end to end at v1 before DR-015 (computed 2026-10-27 by `paper/checks/recursion_costs.py`; the script of commit `39621a4` prints this table, and the present script does not price it), the accumulator grows from 5,628 to 16,548 or 39,396 field elements, which the recursive verifier hashes twice per step: 2,989 or 6,790 Poseidon2 permutations per fold against that step's 1,229 and SuperNeo's 2,240, so 2.42 or 5.49 times the verifier's constraints. Even 2-bit blocks cost 1.49 times for a 26% smaller proof. The run package changes by at most 0.015%, and the step's knowledge error stays that step's `2^−120.11`. So (B) pays only where proof bytes matter more than recursion. No paper uses it; it is this record's proposal, and the paper's authors have not seen it. Since DR-015 v1's fold folds no point, so (B) has nothing to block in v1.
- **(C) a shared-point sum-check** is what the paper's Tables 4 and 5 implicitly assume: a linear `f_RP`, so the fold degree is `deg f` (read, Table 4's `d := deg f` and line 1054). It is Cyclo's design, and it is the cheaper of the two at `k = 2`. Under DR-010 it has to move the claim rows' point too. It changes the accumulator relation and needs the most new Lean. **Adopted by DR-015** (accepted 2026-10-28) in merged form: one sum-check moves both kinds of claims to one point, which the accumulator carries, so the fold has degree 1, below `deg f`, because Π_CCS checks `f`. It sends 3 ring elements of `F` at `k = 1`, and v1's step is 8,240 bytes with an accumulator of 1,810 field elements and 518 permutations per fold (Lean `V1Sizes`; `recursion_costs.py`). Run as a separate sum-check, (C) would miss DR-012's 120-bit target, at `2^−119.55` (DR-015, Alternatives).

## How to adopt them later

For either option, also update the size formulas in `formal/ProtogaLattice/Spec/Parameters/Profile.lean`, the executable fold and its test vectors, DR-002, and the Fiat–Shamir transcript order.

For (B):

- A blocked `f_RP` and `x_RP`, and the claim rows blocked the same way. Prove that at a fresh `x` the blocked polynomials take the values of `ncFRP` (`formal/ProtogaLattice/Proofs/Folding/Range/Coeff.lean`) and of DR-010's claim rows. This is the product of `eq` over the blocks. Also prove a `totalDegree` bound of `β + 1`.
- The composed step at the new degree, following `stepNC` in `formal/tests/V1/Corollary1.lean`, and the binding route's `V1Bind*` targets at that degree.
- `foldDegree` and `mRP` in the profile.

For (C), done by DR-015 on 2026-10-28 (DR-015, Verification):

- The shared-point sum-check's completeness and soundness, the accumulator relation that carries its own point, and a composed step with DR-001's fold (`MergedFrontEndComplete`, `MergedFrontEndTree`, `PointAccRelation`, `V1StepTreeSS`).
- The binding route's counting step for the new challenges (`MergedFrontEndCount`, `V1BindKnowledge`).

## If TTRP is reconsidered

Lean would need:

- Lemma 2, Lemma 4 and Theorem 2, the ℓ∞ concentration, which is a counting argument.
- Lemma 3's moments and Lemma 5, which need Cantelli's inequality, and Theorem 3's case split on overflow.
- Theorem 4 and Corollary 1, including the conjugation identity at line 493.
- The composition with DR-001's fold and the binding route.

## Open

- Which degree TTRP's `μ` sets in the fold. Finding 2 is one reading. The other is the block structure that Lemma 6's verifier uses: `r` split into blocks of `log d` bits (line 533). For Table 4's `m = 2^24` row, `d = 2^6` gives four blocks. That is (B)'s 6-bit row, of degree 5, and it works with Π_NC as well.
- Which overflow condition TTRP intends (finding 4).
- Table 4's Repr column does not match its stated formula `k d((μ − 2)c² + 2c)`. All six rows equal `k·d·μ·c²` exactly, so the table counts every core as `c × d × c`. This record uses the stated formula.
- `42 · 2^23 = 2^24 · 3 · 7` is not `d^μ` for a power of two `d` and any `μ` from 2 to 7. The script approximates with `d = (42 · 2^23)^{1/μ}`.
