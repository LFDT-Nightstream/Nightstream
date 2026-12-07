# DR-003: Π_NC's output as an R_q constraint, through the Neo embedding

Status: **Accepted** for v1 and approved for the Rust implementation by the user, 2026-10-21. Proposed 2026-10-20. **Amended by DR-012**, 2026-10-22, and again 2026-10-27: v1's ring is `F_q[X]/(Φ_43)`, so the twist `ê` is DR-012's and the layout pads 42 coefficients to 64 slots. From 2026-10-22 to 2026-10-27 the ring was `F_q[X]/(X^54 + X^27 + 1)`, with 54 coefficients. **Amended by DR-015**, 2026-10-28: v1 runs Π_NC inside one sum-check with Π_CCS and the accumulator's claims, its claim `ŷ` is a claim at that sum-check's point, and the accumulator carries the point instead of folding it, so item 3's rows have degree 1 in v1 and item 4's degree no longer applies to v1 (see "v1 since DR-015"). The Open item on moving the accumulator's claim to the new point closes. The analysis and sizes below stay at the paper's Table 3. Not confirmed with the paper's authors. **Amended by DR-022**, 2026-11-13: v1's ring is `F_q[X]/(X^64 + 1)` over `q = 2^64 − 59`, the ring this record's options assume. The twist `ê` is that ring's, `t_0 = c_0` and `t_h = −c_{64−h}` (`SPEC.md` section 2.4, `negaTwist`), and the 64 coefficients fill the 64 slots with no padding.

The record marks where its claims come from. "Read" means the cited paper says it. "Inferred" means this record derives it. "Lean" means a target in `formal/tests/Paper/RangeProof.lean` proves it.

## Problem

The fold's extractor recovers only relaxed openings (w̄, s) with ‖s·w̄‖ ≤ B. Definition 7's folding range proof makes a fresh witness tight again, and Corollary 1 depends on it. The paper instantiates the range proof with Neo's norm check Π_NC (Appendix C). Π_NC works over F_q and draws its challenges from E = F_{q^ν}. Its output is k evaluation claims y'_i = w̃_i(r') ∈ E about cf(w) ∈ F_q^{Nm}. PGL-Fold folds polynomial constraints over R_q. So the claims must become a polynomial map f_RP over R_q in (x_RP, w) before the fold can carry them. Line 1054 names two ways to do this and picks neither.

## What the paper fixes and what it leaves open

Read in the paper:

- Definition 7 (lines 334–342). Π_RP reduces Ξ_{f,n,B} to Ξ^fold_{(f,f_RP),n+n_RP,B,1} for completeness, and back from Ξ^fold_{(f,f_RP),n+n_RP,B,ϱ} for knowledge soundness. f_RP is a polynomial map R_q^{m_RP} → R_q^{n_RP}, and its input x_RP sits in the folded instance (Definition 6, lines 326–330).
- Corollary 1 (lines 366–378). The extractor removes the fresh witnesses' slack with Π_RP's extractor, and reconstructs the accumulator as w_0 = w* − Σ_j c_j w_j.
- Π_NC (lines 996–1024). The verifier samples α ∈ E^ℓ and γ ∈ E. A sumcheck on Q(X) = eq(X, α)·NC(X) with claim 0 ends at a random point r'. The prover sends y'_i, and the verifier checks v = eq(r', α)·Σ_i γ^{i−1} ∏_{a=−b+1}^{b−1} (y'_i − a).
- Line 1054. Π_NC applies to w := cf(w_R) ∈ F_q^{Nm}, with x_RP := (r', (y'_i)_i). The paper says f_RP has degree one, because the claims are linear in the witness. It offers the Neo embedding [NS26, Theorems 9–10], which it calls the additional reduction of knowledge of Section 4 (line 314), or an embedding of the extension field as a CRT slot of R_q.
- Table 3 (lines 731–751). log q ≈ 64, N = 32, d' = 4 CRT fields, m = 2^{24.4}, t = 25, k = 1, B = 1.

Read in SuperNeo (`docs/SuperNeo.pdf.md`):

- The coefficient map cf and the constant term ct (Definition 2, line 374).
- The matrix T with T_{i,j} = ct(X^{i+j}) is invertible (Lemma 5, line 543). For a = Emb(T^{−1}x), ct(a·Emb(y)) = ⟨x, y⟩ (Lemma 6, line 571).
- The constant term of a ring-level multilinear evaluation is the field-level evaluation (Theorem 10, line 629).
- In Π_CCS (line 788 on), the prover sends ring elements y'_i ∈ R_K, and the verifier reads ct(y'_i) as the field evaluation.

The paper leaves open which embedding to use, the concrete f_RP, the extension degree ν, and how the point r' enters a polynomial map over R_q.

## Options

Notation. w has m = 2^{ℓ_hi} ring elements of N = 2^{ℓ_lo} coefficients, so cf(w) lives on {0,1}^{ℓ_lo+ℓ_hi}. Table 3 gives ℓ_lo = 5 and ℓ_hi = 25. R_E = E[X]/(X^N + 1). The sumcheck point splits as r' = (r_lo, r_hi). Sizes use 256 bytes per ring element (N log q bits).

### (i) The Neo embedding

The field claim factors as w̃(r') = Σ_j eq(r_hi, j)·⟨eq(r_lo, ·), cf(w_j)⟩. For X^N + 1 the matrix T is its own inverse, so ⟨e, cf(a)⟩ = ct(ê·a) with ê = e_0 − Σ_{i=1}^{N−1} e_{N−i} X^i (inferred from Lemma 5; Lean proves the same identity for v1's ring with DR-012's twist). So the prover sends the ring element ŷ = Σ_j eq(r_hi, j)·w_j ∈ R_E in place of y', and the verifier derives y' = ct(ê(r_lo)·ŷ). SuperNeo's Π_CCS does the same in its steps 3 and 4 (read).

- f_RP. ŷ − Σ_j eq(r_hi, j)·w_j = 0 over R_E. Through an F_q-basis of E, R_E is R_q^ν as an R_q-module, so each claim is ν rows over R_q with coefficients in F_q (inferred).
- Degree. The rows have degree one in w and degree ℓ_hi in r_hi, because eq(r_hi, j) multiplies one factor per coordinate of r_hi. PGL-Fold folds x_RP together with w, so its degree d counts both. In Lean, `hfold_sound` bounds `totalDegree` over the variables `Fin mRP ⊕ Fin m`. So f_RP has degree ℓ_hi + 1, which is 26 at Table 3, and the paper's "degree one" counts w only (inferred).
- x_RP. It holds r_hi as ν·ℓ_hi constants of F_q and ŷ as ν ring elements. A fresh x_RP is 0.9 KB at ν = 2. The accumulator's x_RP becomes ν(ℓ_hi + 1) = 52 full ring elements once folded, 13.3 KB (inferred).
- Lean. The constant-term identity, its evaluation form, and the soundness of Π_NC with ring-valued answers are proved (Lean, see Verification). The split of R_E into ν rows over R_q, the Definition 7 packaging and the composition with Corollary 1 and DR-001's fold are now proved too (`formal/tests/V1/Corollary1.lean`).
- Cost. Π_NC's transcript is equation (7) with ŷ_i in place of y'_i. That is 1.9 KB at ν = 2, ℓ = 30 and k = 1, plus 0.5 KB for ŷ_1. The fold's degree rises to max(deg f, ℓ_hi + 1). By DR-001's count of t + binom(k+d, d) − 1 − k ring elements, the fold sends 50 ring elements instead of 26 at k = 1 (12.8 KB instead of 6.7 KB), 400 at k = 2 (102 KB), and 3675 at k = 3 (941 KB). All figures are inferred.

### (ii) The extension field as a CRT slot

Table 3's N = 32 and d' = 4 make each CRT slot of R_q a copy of F_{q^8}, so this option has ν = 8 (inferred). A slot map π_s : R_q → F_{q^8} is a ring homomorphism, so it turns R_q-linear claims into slot claims. Read that way, line 1054's constraint is ι_s(y') = Σ_j ι_s(eq(r_hi, j))·w_j, where ι_s puts an element of F_{q^8} in slot s (inferred).

- The gap. That constraint checks π_s(w_j), one evaluation of each ring element, not cf(w_j). Π_NC's claim is about cf(w), because the norm is a coefficient norm. For a random r_lo the functional ⟨eq(r_lo, ·), cf(w_j)⟩ does not factor through one slot. Writing it through all d' slots needs the Frobenius twists of the inverse NTT, which are the automorphisms X ↦ X^{q^i} of R_q. A polynomial map over R_q cannot apply them (inferred).
- A range check on slot values does not close the gap. In Z_5[X]/(X^2 + 1) the slots are a ↦ a(2) and a ↦ a(3). The element 3 + 4X has slot values 1 and 0, both in {−1, 0, 1}, but its coefficient 3 is −2. The element 1 + X has coefficients in range, but its slot value 3 is −2 (Lean, `SlotRangeNotNorm`).
- f_RP, degree and x_RP. If the slot constraint were enough, f_RP would have degree ℓ_hi + 1 as in (i). x_RP would hold ℓ_hi + 1 ring elements, since one slot holds one element of F_{q^8} (inferred).
- Lean. Slot maps are evaluations at roots of X^N + 1, and Mathlib has the Chinese remainder theorem for ideals (`Ideal.quotientInfRingEquivPiQuotient`). The step this option needs, a coefficient claim from one slot claim, does not hold for a random r_lo (inferred), so there is nothing to prove in this form.
- Cost. Π_NC over F_{q^8} takes 7.7 KB instead of 1.9 KB by equation (7) (inferred).

## Decision

Use option (i), the Neo embedding, in Definition 7's shape.

1. Π_NC runs on cf(w) ∈ F_q^{Nm} with challenges in E = F_{q^2}. The first ℓ_lo sumcheck variables index coefficients through a fixed bijection idx, and the last ℓ_hi index positions in w.
2. In step 3 the prover sends ŷ_i = Σ_j eq(r'_hi, j)·w_{i,j} ∈ R_E instead of y'_i. The verifier computes y'_i = ct(ê(r'_lo)·ŷ_i), where ê(r'_lo) twists the vector (eq(r'_lo, idx^{−1}(t)))_t, and runs step 4 unchanged.
3. The range proof outputs x_RP = (r'_hi, (ŷ_i)_i) and f_RP(x_RP, w) = (ŷ_i − Σ_j eq(r'_hi, j)·w_{i,j})_i. That is ν rows over R_q per claim, so m_RP = ν(ℓ_hi + 1) and n_RP = ν for one witness.
4. PGL-Fold with DR-001 folds f ∪ f_RP at degree d = max(deg f, ℓ_hi + 1).
5. In Corollary 1's extraction, binding gives one opening w̄ of t that satisfies f_RP on every path of Π_NC. Π_NC's soundness then puts every coefficient of w̄ in {−b+1, …, b−1}. With b = B + 1, the pair (t; w̄) lies in Ξ_{f,n,B}.

Option (i) is the only one with a complete argument, and Lean proves the identity behind it. Option (ii), read directly, checks slot values. Slot values do not determine the coefficient claim that Π_NC needs (inferred), and a slot-wise range check does not bound the coefficient norm (Lean). Option (i) also leaves Definition 7, Corollary 1 and DR-001's fold unchanged, and DR-001's Lean results hold for every degree d. Its price is the degree. At k = 1, Table 3's setting, that price is 24 extra ring elements per fold.

### v1 since DR-015

DR-015 (accepted 2026-10-28) keeps items 1, 2 and 5 and the embedding, and changes where Π_NC runs:

- Π_NC's polynomial `NC(w̃_1(X))` is one term of DR-015's sum-check, on the same cube, coefficient variables first through the same `idx`, with the point `α` and the batching `γ` shared with Π_CCS and the accumulator's claims.
- At the sum-check's point `r' = (r'_lo, r'_hi)` the prover sends `ŷ'_1 = Σ_j eq(r'_hi, j)·w_{1,j}` among the fresh claims, and the verifier derives `ỹ = ct(ê(r'_lo)·ŷ'_1)`, both as item 2 says (DR-015, section 2, item 5).
- The accumulator carries the point `r = r'_hi` and the claim at it, so item 3's rows, `ŷ − Σ_j eq(r, j)·w_j`, have `r` as a parameter and degree 1. DR-015's claim rows are these rows at `r` for the witness, and DR-010's at `r` for each matrix (Lean `PointAccRelation`). Item 4's degree `max(deg f, ℓ_hi + 1)` no longer applies to v1, whose fold has degree 1.

## Consequences

- PGL-Fold's degree becomes ℓ_hi + 1, 26 at Table 3. Tables 4 and 5 change, and the parameter milestone recomputes them.
- k = 1 stays cheap. For k ≥ 2 the fold grows like binom(k + ℓ_hi + 1, k), which needs the first open item before it is practical.
- Table 3's B = 1 is b = 2 in Π_NC.
- The prover and the verifier must use the same idx. The Lean results hold for every bijection, so binary order is a free choice.
- Line 1054's "f_RP has degree one" holds only for the degree in w.

## Verification

Lean proves decision items 1 and 2, item 3 as one claim over R_E and its split into ν rows over R_q (`NCRowSplit`, `formal/tests/V1/Phi43.lean`), and item 5. Π_NC through this embedding is a folding range proof in the sense of Definition 7 (`PhiNCFoldingRangeProof`), and Corollary 1's step over v1's ring, Π_NC on each fresh input and then DR-001's fold at degree at least `ℓ_hi + 1`, is complete and special-sound with tight fresh witnesses (`StepNC`). That was v1's step until DR-015; v1's step now runs Π_NC inside the merged sum-check, whose tree soundness gives the fresh witness's range (`MergedFrontEndTree`, `MergedFrontEndFresh`). The targets are in `formal/tests/Paper/RangeProof.lean`, with every theorem's axioms audited:

- `SumcheckComplete` and `SumcheckSound` cover the sumcheck over any commutative ring. The honest messages, in closed form, pass every check. Acceptance on every path in S^ℓ with D < |S| proves the claim.
- `NormIdentity` is equation (5) for every prime q and every b. The paper's hypothesis q > 2b − 1 is not needed.
- `ZeroCheck` and `GammaBatching` are the two grid steps inside Π_NC.
- `NCComplete`, `NCSound` and `NCSoundZMod` show Π_NC complete, and deterministically sound when 1 ≤ b, 2b < |S| and k ≤ |S|. On grids the bound does not involve ℓ.
- `ConstantTermIdentity` is ct(ĉ·a) = Σ_t c_t a_t in E[X]/(1 + X + ⋯ + X^{2m}), for deg a < 2m, with DR-012's twist ĉ.
- `NeoEmbeddingEval` shows that ct(ĉ(r_lo)·ŷ) is Π_NC's evaluation of cf(w) at (r_lo, r_hi), for every coefficient layout idx onto M ≥ 2m slots, zero-padded.
- `NCRingSound` covers decision items 1–3. If every path accepts and the ring claims of item 3 hold, every coefficient of every ring witness is in range.
- `SlotRangeNotNorm` shows that option (ii)'s slot-wise range check is neither sound nor complete for the coefficient norm.
- The executable rows that v1's fold checks are the claim rows at the carried point, the witness's among them, and Lean proves them equal to the specification's (`toRq_pointRowsC`). Until 2026-10-28 the executable `f_RP` rows of item 3, homogenized to the fold's degree, had their own agreement proofs; the port to DR-015 deleted them with DR-010's step.

Not proved: probabilistic soundness with C.3's 121-bit estimate, and every size in this record. Binding is no longer a hypothesis of the composed step: `StepSound` computes the binding break from the transcripts, and when it is zero the one opening the range proof needs follows.

## Open

- Whether the authors meant a different extra reduction of knowledge (line 314).
- Closed by DR-015 (2026-10-28): a sum-check that also moves the accumulator's evaluation claim to the new point, as SuperNeo's Π_CCS does for its CE inputs and Cyclo's Figure 3 does in its step 4. It keeps f_RP out of the fold's degree, at the price of a new accumulator relation and a composition other than Corollary 1's, which Lean proves (DR-015, Verification). DR-006 compared it with TTRP and with block tensors in `x_RP`.
- What the authors meant by the CRT-slot option.
- ν = 2 is settled by DR-012's 120-bit target: the step's knowledge error, Π_NC's rounds inside the merged sum-check included, is between 2^−121 and 2^−120 at v1 (`V1KnowledgeErrors`, `formal/tests/V1/Knowledge.lean`).
