import ProtogaLattice.Proofs.Transcript.Code.Proximity.Bivariate
import ProtogaLattice.Proofs.Transcript.Code.Proximity.Line

/-!
# Correlated agreement of Reed-Solomon codes within unique decoding

Ben-Sasson, Carmon, Ishai, Kopparty and Saraf, "Proximity Gaps for Reed-Solomon Codes", ePrint
2020/654, Theorem 4.1 (page 14, proof in Section 4.3), for the Reed-Solomon code of dimension
`k` on `n` distinct points of any field and `e` disagreements with `k + 2 e ≤ n`: if more than
`n` points `h₀ + α h₁` of a line of words are within `e` of the code, two codewords agree with
`h₀` and `h₁` off one set of at most `e` positions.

* `mul_eq_of_close`: the Berlekamp-Welch key equation (Lemma 4.2, item 2).
* `exists_locator`: `E ≠ 0` and `N` in `F[X][Y]` with `E(x_j, Y) (h₀ j + h₁ j Y) = N(x_j, Y)` at
  every point, by a count of dimensions.
* `exists_agree_of_card_gt`: the theorem at `n = k + 2 e`. Divide `E` and `N` by their common
  factor `g`. The quotients `E'`, `N'` keep the row equations `N'(X, α) = E'(X, α) P_α(X)` off
  the at most `deg_Y g` rows where `g` vanishes, and the column equations off at most `deg_X g`
  columns. `relPrime_count` on the columns gives `deg_Y E' ≤ deg_X E'`, and on `n + 1 − deg_Y g`
  rows it gives `deg_X E' = 0`. So `E'` is a constant, `E` divides `N`, and the quotient is the
  line of codewords.
* `lineAgreement_words`: the theorem for `k + 2 e ≤ n`, as `LineAgreement (words x k) e n`.
* `mutualCorrelatedAgreement_words`: mutual correlated agreement at error `n / |F|`.

The paper's proof takes a kernel over `F(Z)` by Cramer's rule and divides by the
Polishchuk-Spielman lemma, whose proof it defers to an appendix. Neither is used here.
-/

namespace ProtogaLattice.RoK.Code.ReedSolomon

open Polynomial Finset ProtogaLattice.RoK.Code.Proximity
open scoped Polynomial.Bivariate

variable {F : Type*} [Field F] [DecidableEq F] {n k : ℕ} {x : Fin n → F}

/-- **The Berlekamp-Welch key equation** (ePrint 2020/654, Lemma 4.2, item 2). If the word `w`
is within `e` of the evaluations of `P`, of degree below `k`, and `A(x_j) w_j = B(x_j)` at every
point for `A` of degree at most `m` and `B` of degree below `k + m`, with `k + m + e ≤ n`, then
`B = A P`. -/
theorem mul_eq_of_close (hx : Function.Injective x) {m e : ℕ} (hn : k + m + e ≤ n)
    {A B P : F[X]} (hA : A.degree < (m + 1 : ℕ)) (hB : B.degree < (k + m : ℕ))
    (hP : P.degree < k) {w : Fin n → F} (hw : #{j | w j ≠ P.eval (x j)} ≤ e)
    (h : ∀ j, A.eval (x j) * w j = B.eval (x j)) : B = A * P := by
  rw [← sub_eq_zero]
  have hsplit := card_filter_add_card_filter_not (s := (univ : Finset (Fin n)))
    fun j => w j = P.eval (x j)
  rw [card_univ, Fintype.card_fin] at hsplit
  simp only [ne_eq] at hw
  refine eq_zero_of_degree_lt_of_eval_index_eq_zero (univ.filter fun j => w j = P.eval (x j))
    hx.injOn ?_ fun j hj => ?_
  · have hAP : (A * P).degree < (k + m : ℕ) := by simpa using degree_mul_lt_pred hA hP
    exact ((degree_sub_le _ _).trans_lt (max_lt hB hAP)).trans_le (by exact_mod_cast (by omega))
  · rw [eval_sub, eval_mul, ← h j, (mem_filter.mp hj).2, sub_self]

omit [DecidableEq F] in
theorem degree_const_mul_le (a : F) (q : F[X]) : (C a * q).degree ≤ q.degree := by
  by_cases ha : a = 0
  · simp [ha]
  · rw [degree_C_mul ha]

omit [DecidableEq F] in
theorem degree_line_lt (a b : F) : (C a + C b * X : F[X]).degree < (2 : ℕ) :=
  (degree_add_le _ _).trans_lt (max_lt (degree_C_le.trans_lt (by norm_num))
    ((degree_C_mul_X_le _).trans_lt (by norm_num)))

omit [DecidableEq F] in
/-- **A locator for a line of words** (ePrint 2020/654, Section 4.3.1). For `n = k + 2 e` points
and two words `u`, `v` there are `E ≠ 0` and `N` in `F[X][Y]`, of degree at most `e` in each
variable for `E`, and below `k + e` in `X` and at most `e + 1` in `Y` for `N`, with
`E(x_j, Y) (u_j + v_j Y) = N(x_j, Y)` at every point. The proof counts dimensions: the
conditions number `n (e + 2)` and the coefficients `(e + 1)² + (e + 2)(k + e)`, one more. -/
theorem exists_locator (hx : Function.Injective x) {e : ℕ} (hn : n = k + 2 * e)
    (u v : Fin n → F) :
    ∃ E N : F[X][Y], E ≠ 0 ∧ E.natDegree ≤ e ∧ (Bivariate.swap E).natDegree ≤ e ∧
      N.natDegree ≤ e + 1 ∧ (Bivariate.swap N).degree < (k + e : ℕ) ∧
      ∀ j, (Bivariate.swap E).eval (C (x j)) * (C (u j) + C (v j) * X) =
        (Bivariate.swap N).eval (C (x j)) := by
  let T : ((Fin (e + 1) → Fin (e + 1) → F) × (Fin (e + 2) → Fin (k + e) → F)) →ₗ[F]
      (Fin n → Fin (e + 2) → F) :=
    { toFun := fun p j l =>
        ((Bivariate.swap (biv _ _ p.1)).eval (C (x j)) * (C (u j) + C (v j) * X) -
          (Bivariate.swap (biv _ _ p.2)).eval (C (x j))).coeff l
      map_add' := fun p p' => by
        funext j l
        simp only [Prod.fst_add, Prod.snd_add, map_add, eval_add, add_mul, coeff_add, coeff_sub,
          Pi.add_apply]
        ring
      map_smul' := fun r p => by
        funext j l
        simp only [Prod.smul_fst, Prod.smul_snd, map_smul, eval_smul, RingHom.id_apply,
          Pi.smul_apply, smul_eq_C_mul, smul_eq_mul]
        rw [mul_assoc, ← mul_sub, coeff_C_mul] }
  have hker : LinearMap.ker T ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt (by
    simp only [Module.finrank_prod, Module.finrank_pi_fintype, Module.finrank_self, sum_const,
      card_univ, Fintype.card_fin, smul_eq_mul, mul_one, hn]
    nlinarith)
  obtain ⟨p, hpker, hp0⟩ := (Submodule.ne_bot_iff _).mp hker
  have hcol : ∀ j, (Bivariate.swap (biv _ _ p.1)).eval (C (x j)) * (C (u j) + C (v j) * X) =
      (Bivariate.swap (biv _ _ p.2)).eval (C (x j)) := by
    intro j
    rw [← sub_eq_zero]
    refine eq_zero_of_coeff_fin (n := e + 2) ((degree_sub_le _ _).trans_lt (max_lt ?_ ?_))
      fun l => congrFun (congrFun (LinearMap.mem_ker.mp hpker) j) l
    · have h := degree_mul_lt_pred (degree_eval_C_swap_biv_lt p.1 (x j))
        (degree_line_lt (u j) (v j))
      rwa [show 2 + (e + 1) - 1 = e + 2 by omega] at h
    · exact degree_eval_C_swap_biv_lt p.2 (x j)
  have hNdeg : (Bivariate.swap (biv (e + 2) (k + e) p.2)).degree < (k + e : ℕ) := by
    rw [swap_biv]
    exact degree_biv_lt _
  have hle : ∀ {L M : ℕ} (c : Fin (L + 1) → Fin M → F), (biv (L + 1) M c).natDegree ≤ L := by
    intro L M c
    by_cases hc : biv (L + 1) M c = 0
    · simp [hc]
    · exact Nat.lt_succ_iff.mp ((natDegree_lt_iff_degree_lt hc).mpr (degree_biv_lt c))
  refine ⟨biv _ _ p.1, biv _ _ p.2, fun hE => hp0 ?_, hle _, ?_, hle _, hNdeg, hcol⟩
  · have hN : Bivariate.swap (biv (e + 2) (k + e) p.2) = 0 := by
      by_contra hne
      refine hne (eq_zero_of_eval_C_eq_zero hx univ ?_ fun j _ => ?_)
      · rw [card_univ, Fintype.card_fin]
        have := (natDegree_lt_iff_degree_lt hne).mpr hNdeg
        omega
      · rw [← hcol j, hE, map_zero, eval_zero, zero_mul]
    have hN' : biv (e + 2) (k + e) p.2 = 0 :=
      (Bivariate.swap (R := F)).injective (by simpa using hN)
    exact Prod.ext (biv_eq_zero hE) (biv_eq_zero hN')
  · rw [swap_biv]
    exact hle _

omit [Field F] [DecidableEq F] in
theorem le_of_column_count {e a m gX : ℕ} (hn : n = k + 2 * e) (hke : 0 < k + e)
    (hX : gX + m ≤ e)
    (h : (n - gX - m) * (2 + a - 1) + (n - gX - (k + e - 1 - gX)) * a ≤
      (n - gX) * (2 + a - 1)) : a ≤ m := by
  subst hn
  obtain ⟨t, ht⟩ : ∃ t, k + 2 * e - gX = m + t := ⟨k + 2 * e - gX - m, by omega⟩
  obtain ⟨s, hs⟩ : ∃ s, k + 2 * e - gX - (k + e - 1 - gX) = s + 1 ∧ (m ≤ s) :=
    ⟨k + 2 * e - gX - (k + e - 1 - gX) - 1, by omega⟩
  rw [hs.1, show 2 + a - 1 = a + 1 by omega, ht, Nat.add_sub_cancel_left] at h
  have h1 : (s + 1) * a ≤ m * (a + 1) := by
    have : (m + t) * (a + 1) = t * (a + 1) + m * (a + 1) := by ring
    omega
  by_contra hlt
  have h2 := Nat.mul_le_mul_right a hs.2
  have : (s + 1) * a = s * a + a := by ring
  have : m * (a + 1) = m * a + m := by ring
  omega

omit [Field F] [DecidableEq F] in
theorem eq_zero_of_row_count {e a m gZ gX : ℕ} (hn : n = k + 2 * e) (hZ : gZ + a ≤ e)
    (hX : gX + m ≤ e) (ham : a ≤ m)
    (h : (n + 1 - gZ - a) * (k + m - 1) + (n + 1 - gZ - (e + 1 - gZ)) * m ≤
      (n + 1 - gZ) * (k + m - 1)) : m = 0 := by
  subst hn
  by_contra hm
  obtain ⟨t, ht⟩ : ∃ t, k + 2 * e + 1 - gZ = a + t := ⟨k + 2 * e + 1 - gZ - a, by omega⟩
  obtain ⟨m0, rfl⟩ : ∃ m0, m = m0 + 1 := ⟨m - 1, by omega⟩
  rw [show k + 2 * e + 1 - gZ - (e + 1 - gZ) = k + e by omega, ht, Nat.add_sub_cancel_left,
    show k + (m0 + 1) - 1 = k + m0 by omega] at h
  have h3 : (k + e) * (m0 + 1) ≤ a * (k + m0) := by
    have : (a + t) * (k + m0) = t * (k + m0) + a * (k + m0) := by ring
    omega
  have h4 := Nat.mul_le_mul_right (k + m0) ham
  have h5 := Nat.mul_le_mul_right (m0 + 1) (show k + m0 + 1 ≤ k + e by omega)
  have : (k + m0 + 1) * (m0 + 1) = (m0 + 1) * (k + m0) + (m0 + 1) := by ring
  omega

/-- **Correlated agreement over lines within unique decoding, at `n = k + 2 e`** (ePrint
2020/654, Theorem 4.1). On `n` distinct points, if more than `n` points `h₀ + α h₁` of a line of
words are within `e` of the Reed-Solomon code of dimension `k`, then two codewords agree with
`h₀` and `h₁` off one set of at most `e` positions.

The proof follows Section 4.3 of the paper with two changes. The locator `E`, `N` comes from a
count of dimensions over `F` (`exists_locator`), not from a kernel over `F(Z)` and Cramer's
rule. The division of `N` by `E` comes from `relPrime_count` on rows and on columns, after the
common factor of `E` and `N` is divided out, not from the Polishchuk-Spielman lemma. -/
theorem exists_agree_of_card_gt (hx : Function.Injective x) {e : ℕ} (hn : n = k + 2 * e)
    (h₀ h₁ : Fin n → F) (A : Finset F)
    (hA : ∀ α ∈ A, ∃ c ∈ words x k, hammingDist (h₀ + α • h₁) c ≤ e) (hcard : n < #A) :
    ∃ u₀ ∈ words x k, ∃ u₁ ∈ words x k, #{j | h₀ j ≠ u₀ j ∨ h₁ j ≠ u₁ j} ≤ e := by
  classical
  rcases Nat.eq_zero_or_pos (k + e) with hke | hke
  · refine ⟨0, Submodule.zero_mem _, 0, Submodule.zero_mem _, (card_le_univ _).trans ?_⟩
    rw [Fintype.card_fin]
    omega
  have hA' : ∀ α ∈ A, ∃ P : F[X], P.degree < k ∧
      #{j | h₀ j + α * h₁ j ≠ P.eval (x j)} ≤ e := by
    intro α hα
    obtain ⟨c, hc, hd⟩ := hA α hα
    obtain ⟨P, hP, hPe⟩ := mem_words.mp hc
    refine ⟨P, hP, le_trans (le_of_eq ?_) hd⟩
    unfold hammingDist
    congr 1
    ext j
    simp [hPe]
  choose! P hPdeg hPclose using hA'
  obtain ⟨E, N, hE, hEZ, hEX, hNZ, hNX, hcol⟩ := exists_locator hx hn h₀ h₁
  have hrow : ∀ α ∈ A, N.eval (C α) = E.eval (C α) * P α := by
    intro α hα
    refine mul_eq_of_close hx (m := e) (by omega) ?_ ?_ (hPdeg α hα) (hPclose α hα) fun j => ?_
    · exact (degree_le_of_natDegree_le ((natDegree_eval_C_le α E).trans hEX)).trans_lt
        (by exact_mod_cast Nat.lt_succ_self e)
    · rw [eval_C_eq_map_swap]
      exact degree_map_le.trans_lt hNX
    · rw [← eval_eval_swap E (x j) α, ← eval_eval_swap N (x j) α, ← hcol j]
      simp only [eval_mul, eval_add, eval_C, eval_X]
      ring
  obtain ⟨E', N', g, hrel, hgE, hgN⟩ := UniqueFactorizationMonoid.exists_reduced_factors E hE N
  have hg : g ≠ 0 := by
    rintro rfl
    exact hE (by rw [← hgE, zero_mul])
  have hE' : E' ≠ 0 := by
    rintro rfl
    exact hE (by rw [← hgE, mul_zero])
  have hZ : g.natDegree + E'.natDegree ≤ e := by
    rw [← natDegree_mul hg hE', hgE]
    exact hEZ
  have hX : (Bivariate.swap g).natDegree + (Bivariate.swap E').natDegree ≤ e := by
    rw [← natDegree_mul (swap_ne_zero hg) (swap_ne_zero hE'), ← map_mul, hgE]
    exact hEX
  have hN'Z : N'.natDegree ≤ e + 1 - g.natDegree := by
    by_cases hN' : N' = 0
    · simp [hN']
    · have h := natDegree_mul hg hN'
      rw [hgN] at h
      omega
  have hN'X : (Bivariate.swap N').natDegree ≤ k + e - 1 - (Bivariate.swap g).natDegree := by
    by_cases hN' : N' = 0
    · simp [hN']
    · have h1 := natDegree_mul (swap_ne_zero hg) (swap_ne_zero hN')
      rw [← map_mul, hgN] at h1
      have hN0 : Bivariate.swap N ≠ 0 :=
        swap_ne_zero (by rw [← hgN]; exact mul_ne_zero hg hN')
      have h2 := (natDegree_lt_iff_degree_lt hN0).mpr hNX
      omega
  have hgrow : #(A.filter fun α => g.eval (C α) = 0) ≤ g.natDegree :=
    card_filter_eval_C_eq_zero_le (pt := id) Function.injective_id A hg
  have hsplitA := card_filter_add_card_filter_not (s := A) fun α => g.eval (C α) = 0
  obtain ⟨Tr, hTr, hTrcard⟩ := exists_subset_card_eq
    (s := A.filter fun α => ¬ g.eval (C α) = 0) (n := n + 1 - g.natDegree) (by omega)
  have hrow' : ∀ α ∈ Tr, N'.eval (C (id α)) = E'.eval (C (id α)) * P α := by
    intro α hα
    obtain ⟨hαA, hgα⟩ := mem_filter.mp (hTr hα)
    have h := hrow α hαA
    rw [← hgN, ← hgE, eval_mul, eval_mul, mul_assoc] at h
    exact mul_left_cancel₀ hgα h
  have hcountR := relPrime_count (pt := id) Function.injective_id Tr hrel hE' le_rfl hN'Z P
    (fun α hα => hPdeg α (mem_filter.mp (hTr hα)).1) hrow'
  have hgcol : #((univ : Finset (Fin n)).filter fun j => (Bivariate.swap g).eval (C (x j)) = 0) ≤
      (Bivariate.swap g).natDegree := card_filter_eval_C_eq_zero_le hx univ (swap_ne_zero hg)
  have hsplitJ := card_filter_add_card_filter_not (s := (univ : Finset (Fin n)))
    fun j => (Bivariate.swap g).eval (C (x j)) = 0
  rw [card_univ, Fintype.card_fin] at hsplitJ
  obtain ⟨Tc, hTc, hTccard⟩ := exists_subset_card_eq
    (s := (univ : Finset (Fin n)).filter fun j => ¬ (Bivariate.swap g).eval (C (x j)) = 0)
    (n := n - (Bivariate.swap g).natDegree) (by omega)
  have hcol' : ∀ j ∈ Tc, (Bivariate.swap N').eval (C (x j)) =
      (Bivariate.swap E').eval (C (x j)) * (C (h₀ j) + C (h₁ j) * X) := by
    intro j hj
    have hgj := (mem_filter.mp (hTc hj)).2
    have h := hcol j
    rw [← hgN, ← hgE, map_mul, map_mul, eval_mul, eval_mul, mul_assoc] at h
    exact (mul_left_cancel₀ hgj h).symm
  have hcountC := relPrime_count hx Tc (isRelPrime_swap hrel) (swap_ne_zero hE') le_rfl hN'X
    (fun j => C (h₀ j) + C (h₁ j) * X) (fun j _ => degree_line_lt _ _) hcol'
  rw [Bivariate.swap_swap_apply, hTccard] at hcountC
  rw [hTrcard] at hcountR
  have ham : E'.natDegree ≤ (Bivariate.swap E').natDegree :=
    le_of_column_count hn hke hX hcountC
  have hm0 : (Bivariate.swap E').natDegree = 0 := eq_zero_of_row_count hn hZ hX ham hcountR
  have ha0 : E'.natDegree = 0 := by omega
  have hEC := eq_C_of_natDegree_eq_zero ha0
  have hcoeff : (E'.coeff 0).natDegree = 0 := by
    rw [hEC, Bivariate.swap_C, natDegree_map_eq_of_injective C_injective] at hm0
    exact hm0
  have hEC' := eq_C_of_natDegree_eq_zero hcoeff
  have hc0 : (E'.coeff 0).coeff 0 ≠ 0 := by
    intro h0
    exact hE' (by rw [hEC, hEC', h0, C_0, C_0])
  have hunit : (C (C ((E'.coeff 0).coeff 0)) : F[X][Y]) * C (C ((E'.coeff 0).coeff 0)⁻¹) = 1 := by
    rw [← C_mul, ← C_mul, mul_inv_cancel₀ hc0, C_1, C_1]
  have hNG : N = E * (C (C ((E'.coeff 0).coeff 0)⁻¹) * N') := by
    rw [← hgN, ← hgE, hEC, hEC']
    simp only [coeff_C_zero]
    linear_combination (-(g * N')) * hunit
  have hSc : #((univ : Finset (Fin n)).filter fun j => (Bivariate.swap E).eval (C (x j)) = 0) ≤ e :=
    (card_filter_eval_C_eq_zero_le hx univ (swap_ne_zero hE)).trans hEX
  have hErow : #(A.filter fun α => E.eval (C α) = 0) ≤ e :=
    (card_filter_eval_C_eq_zero_le (pt := id) Function.injective_id A hE).trans hEZ
  have hsplitA' := card_filter_add_card_filter_not (s := A) fun α => E.eval (C α) = 0
  obtain ⟨α₁, hα₁, α₂, hα₂, hne⟩ :=
    one_lt_card.mp (by omega : 1 < #(A.filter fun α => ¬ E.eval (C α) = 0))
  have hval : ∀ α ∈ A.filter (fun α => ¬ E.eval (C α) = 0), ∀ j,
      (Bivariate.swap E).eval (C (x j)) ≠ 0 → (P α).eval (x j) = h₀ j + h₁ j * α := by
    intro α hα j hj
    obtain ⟨hαA, hEα⟩ := mem_filter.mp hα
    have h := hrow α hαA
    have hc := hcol j
    rw [hNG, eval_mul] at h
    rw [hNG, map_mul, eval_mul] at hc
    rw [← mul_left_cancel₀ hEα h, ← eval_eval_swap, ← mul_left_cancel₀ hj hc]
    simp
  have hsub : α₁ - α₂ ≠ 0 := sub_ne_zero.mpr hne
  have hU₁ : (C (α₁ - α₂)⁻¹ * (P α₁ - P α₂)).degree < k :=
    (degree_const_mul_le _ _).trans_lt ((degree_sub_le _ _).trans_lt
      (max_lt (hPdeg α₁ (mem_filter.mp hα₁).1) (hPdeg α₂ (mem_filter.mp hα₂).1)))
  have hU₀ : (P α₁ - C α₁ * (C (α₁ - α₂)⁻¹ * (P α₁ - P α₂))).degree < k :=
    (degree_sub_le _ _).trans_lt (max_lt (hPdeg α₁ (mem_filter.mp hα₁).1)
      ((degree_const_mul_le _ _).trans_lt hU₁))
  refine ⟨fun j => (P α₁ - C α₁ * (C (α₁ - α₂)⁻¹ * (P α₁ - P α₂))).eval (x j),
    mem_words.mpr ⟨_, hU₀, fun _ => rfl⟩,
    fun j => (C (α₁ - α₂)⁻¹ * (P α₁ - P α₂)).eval (x j), mem_words.mpr ⟨_, hU₁, fun _ => rfl⟩,
    (card_le_card fun j hj => ?_).trans hSc⟩
  rw [mem_filter] at hj ⊢
  refine ⟨mem_univ _, ?_⟩
  by_contra hEj
  have e1 := hval α₁ hα₁ j hEj
  have e2 := hval α₂ hα₂ j hEj
  refine hj.2.elim (fun h => h ?_) fun h => h ?_
  · simp only [eval_sub, eval_mul, eval_C]
    rw [e1, e2]
    field_simp
    ring
  · simp only [eval_sub, eval_mul, eval_C]
    rw [e1, e2]
    field_simp
    ring

omit [DecidableEq F] in
theorem words_mono {k' : ℕ} (h : k ≤ k') : words x k ≤ words x k' := by
  intro w hw
  obtain ⟨p, hp, hpe⟩ := mem_words.mp hw
  exact mem_words.mpr ⟨p, hp.trans_le (by exact_mod_cast h), hpe⟩

/-- **Correlated agreement over lines for a Reed-Solomon code within unique decoding** (Ben-Sasson,
Carmon, Ishai, Kopparty and Saraf, ePrint 2020/654, Theorem 4.1). On `n` distinct points of any
field, for `k + 2 e ≤ n`, which is `2 e < d` at `d = n − k + 1`: if more than `n` points
`h₀ + α h₁` of a line of words are within `e` of the code of dimension `k`, then two codewords
agree with `h₀` and `h₁` off one set of at most `e` positions.

`exists_agree_of_card_gt` is the case `n = k + 2 e`. For a smaller `k` the codewords it gives
for the dimension `n − 2 e` are a line through two codewords of dimension `k`, by unique
decoding. -/
theorem lineAgreement_words (hx : Function.Injective x) {e : ℕ} (hke : k + 2 * e ≤ n) :
    LineAgreement (words x k : Set (Fin n → F)) e n := by
  intro h₀ h₁ A hA hcard
  rcases Nat.eq_zero_or_pos n with hn0 | hn0
  · refine ⟨0, Submodule.zero_mem _, 0, Submodule.zero_mem _, (card_le_univ _).trans ?_⟩
    rw [Fintype.card_fin]
    omega
  have hk' : k ≤ n - 2 * e := by omega
  obtain ⟨u₀, hu₀, u₁, hu₁, hD⟩ := exists_agree_of_card_gt (k := n - 2 * e) hx (by omega) h₀ h₁ A
    (fun α hα => let ⟨c, hc, hd⟩ := hA α hα; ⟨c, words_mono hk' hc, hd⟩) hcard
  have hdist := hasDist_words (x := x) (k := n - 2 * e) hx
  obtain ⟨α₁, hα₁, α₂, hα₂, hne⟩ := one_lt_card.mp (by omega : 1 < #A)
  have hline : ∀ α ∈ A, u₀ + α • u₁ ∈ words x k := by
    intro α hα
    obtain ⟨c, hc, hd⟩ := hA α hα
    suffices h : c = u₀ + α • u₁ from h ▸ hc
    by_contra hcne
    have h1 := hdist c (words_mono hk' hc) _
      (Submodule.add_mem _ hu₀ (Submodule.smul_mem _ α hu₁)) hcne
    have htri := hammingDist_triangle c (h₀ + α • h₁) (u₀ + α • u₁)
    have hle := (hammingDist_line_le h₀ h₁ u₀ u₁ α).trans hD
    rw [hammingDist_comm c (h₀ + α • h₁)] at htri
    omega
  have hsub : α₁ - α₂ ≠ 0 := sub_ne_zero.mpr hne
  have hu₁k : u₁ ∈ words x k := by
    have h : u₁ = (α₁ - α₂)⁻¹ • ((u₀ + α₁ • u₁) - (u₀ + α₂ • u₁)) := by
      rw [add_sub_add_left_eq_sub, ← sub_smul, inv_smul_smul₀ hsub]
    rw [h]
    exact Submodule.smul_mem _ _ (Submodule.sub_mem _ (hline α₁ hα₁) (hline α₂ hα₂))
  have hu₀k : u₀ ∈ words x k := by
    have h : u₀ = (u₀ + α₁ • u₁) - α₁ • u₁ := (add_sub_cancel_right _ _).symm
    rw [h]
    exact Submodule.sub_mem _ (hline α₁ hα₁) (Submodule.smul_mem _ _ hu₁k)
  exact ⟨u₀, hu₀k, u₁, hu₁k, hD⟩

/-- **Mutual correlated agreement of a Reed-Solomon code within unique decoding.** On `n`
distinct points with `k ≤ n`, for the generator `γ ↦ (1 − γ, γ)` of two words, at `e`
disagreements with `2 e < n − k + 1`, the error is `n / |F|`: at most `n` challenges have the
event of ePrint 2025/753, Definition 3.15. This is Section 2.9 of that paper, from ePrint
2020/654, Theorem 4.1 (`lineAgreement_words`) and WHIR, ePrint 2024/1586, Lemma 4.10
(`mutualCorrelatedAgreement_pairGen_of_lineAgreement`). It includes `2 e = n − k`, which WHIR's
Corollary 4.11 leaves out. -/
theorem mutualCorrelatedAgreement_words [Fintype F] (hx : Function.Injective x) (hk : k ≤ n)
    {e : ℕ} (h2 : 2 * e < n - k + 1) :
    MutualCorrelatedAgreement (words x k : Set (Fin n → F)) (pairGen (F := F)) e
      ((n : ℕ) / Fintype.card F) :=
  mutualCorrelatedAgreement_pairGen_of_lineAgreement (hasDist_words hx) h2 (by omega)
    (lineAgreement_words hx (by omega))

end ProtogaLattice.RoK.Code.ReedSolomon
