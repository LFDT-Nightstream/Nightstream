import ProtogaLattice.Proofs.Folding.SlackFold.Tree
import ProtogaLattice.Foundations.Sumcheck.Count
import Mathlib.Tactic.Module

/-!
# DR-001's fold at `k = 1` on a fixed opening: the `(δ, α)` step counted, and the binding break

Decision record: `paper/decisions/DR-001-homogenized-fold.md`, items 6 and 7; DR-002's binding
route. Paper: Appendix D.4 (lines 1201–1383) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

The tree argument (`Proofs.Folding.SlackFold.Tree`) applies Lemma 1 to polynomials built from the
extracted openings, so it branches on `δ` and `α`. When binding has fixed the openings before `δ`
and `α` are drawn, the polynomials are fixed and their zeros can be counted instead.

* `card_seed_zeros_le`: for rows `v_0, …, v_{n−1}` with `n ≤ 2^t`, not all zero, the pairs
  `(δ, α) ∈ C²` with `∑_i pow_i(β + α δ⃗) v_i = 0` number at most `(n − 1 + t) |C|`. The sum has
  degree at most `n − 1` in `δ` (`natDegree_pow_seedFactor_le_self`) and `t` in `α`: at most
  `n − 1` values of `δ` make it vanish in `α`, and every other `δ` leaves at most `t` roots `α`.
* `card_acc_zeros_le`: if `∑_i pow_i(β) a_i ≠ e`, then at each `δ` at most `t` values of `α`
  satisfy `∑_i pow_i(β + α δ⃗) a_i = e + ∑_{i=1}^t F_i α^i`, whatever the prover's `F_i`, because
  the difference is a polynomial of degree at most `t` that is nonzero at `α = 0`.

The binding break at `k = 1`. Rewind at `c ≠ c'` with outputs `w(c), w(c')`, so `z = c − c'` and
`w̄_1 = z⁻¹(w(c) − w(c'))`, `w̄_0 = w(c) − c w̄_1`. For another accepted output `w''` at `c''`:

* `rewindCollision_one`: `z (w'' − w̄_0 − c'' w̄_1) = z w'' + (c' − c'') w(c) + (c'' − c) w(c')`,
  three accepted outputs with gaps as coefficients;
* `vecNorm_rewindCollision_one_le`, `rewindCollision_one_spec`: so the collision has norm at most
  `6Tγ`, below `2(k + 1)(2T)^k γ = 8Tγ` of `rewindCollision_spec`, and is `0` or a solution of
  `MSIS_{6Tγ}`;
* `rewindExtract_one_of_collision`: if two outputs `w₂(c₂), w₂(c₂')` with `c₂ − c₂'` a unit have
  zero collisions, the opening extracted from them is the first one. So two extractions agree,
  or one of two computed vectors breaks binding;
* `vecNorm_gap_smul_sub_le`: for comparison, the difference of two relaxed openings of `t_1`,
  `z₁ z₂ (w̄_1 − w̄_1')`, has norm at most `8Tγ`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

variable {R : Type*} [CommRing R]

/-! ## The `(δ, α)` step, counted -/

open Classical in
theorem sampling_image_C {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) :
    ∀ x ∈ C.image Polynomial.C, ∀ y ∈ C.image Polynomial.C, x ≠ y →
      x - y ∈ nonZeroDivisors (Polynomial R) := by
  intro x hx y hy hxy
  obtain ⟨a, ha, rfl⟩ := mem_image.mp hx
  obtain ⟨b, hb, rfl⟩ := mem_image.mp hy
  rw [← Polynomial.C_sub]
  exact Polynomial.mem_nonZeroDivisors_of_coeff_mem 0
    (by simpa using hC a ha b hb fun hab => hxy (by rw [hab]))

open Classical in
/-- D.4's `(α, δ)` step on fixed rows, counted. Let `C` be a sampling set and `n ≤ 2^t`. If some
row `v_{i₀}` is nonzero, the pairs `(δ, α) ∈ C²` with `∑_i pow_i(β + α δ⃗) v_i = 0` number at most
`(n − 1 + t) |C|`. -/
theorem card_seed_zeros_le {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) {n t : ℕ} (hn : n ≤ 2 ^ t)
    (β : Fin t → R) {v : Fin n → R} {i₀ : Fin n} (hv : v i₀ ≠ 0) :
    #{p ∈ C ×ˢ C | ∑ i : Fin n, pow (fun l => β l + p.2 * p.1 ^ 2 ^ (l : ℕ)) i * v i = 0} ≤
      (n - 1 + t) * #C := by
  set v' : ℕ → R := fun i => if hi : i < n then v ⟨i, hi⟩ else 0 with hv'
  have hsum : ∀ γ : Fin t → R,
      ∑ i : Fin n, pow γ i * v i = ∑ i ∈ range (2 ^ t), pow γ i * v' i := fun γ => by
    rw [← sum_subset (range_subset_range.mpr hn) fun i _ hi => by
      simp [hv', dite_eq_right (by simpa using hi : ¬ i < n)]]
    rw [← Fin.sum_univ_eq_sum_range (fun i => pow γ i * v' i) n]
    exact sum_congr rfl fun i _ => by simp [hv']
  set Q := seedPoly β v'
  have hQ : Q ≠ 0 := fun h => hv (by
    have h0 := eq_zero_of_seedPoly_eq_zero β h i₀ (i₀.isLt.trans_le hn)
    simpa [hv'] using h0)
  have hQdeg : Q.natDegree ≤ n - 1 := natDegree_seedPoly_le_of_vanish β fun i hi => by
    simp [hv', dite_eq_right (by omega : ¬ i < n)]
  have hiff : ∀ δ α : R, ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * v i = 0 ↔
      (Q.eval (Polynomial.C δ)).eval α = 0 := fun δ α => by
    rw [eval_C_seedPoly, eval_sum_pow_foldSeed, ← hsum]
  have hδdeg : ∀ δ : R, (Q.eval (Polynomial.C δ)).natDegree ≤ t := fun δ => by
    rw [eval_C_seedPoly]
    exact Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
      (Polynomial.natDegree_mul_C_le _ _).trans (natDegree_pow_foldSeed_le β δ i)
  have hδroots : #{δ ∈ C | Q.eval (Polynomial.C δ) = 0} ≤ n - 1 := by
    rw [← card_image_of_injective _ Polynomial.C_injective]
    refine le_trans (card_le_card fun x hx => ?_)
      ((Polynomial.card_roots_le_natDegree (sampling_image_C hC) hQ).trans hQdeg)
    obtain ⟨δ, hδ, rfl⟩ := mem_image.mp hx
    rw [mem_filter] at hδ ⊢
    exact ⟨mem_image_of_mem _ hδ.1, hδ.2⟩
  rw [card_filter_product]
  calc ∑ δ ∈ C, #{α ∈ C | ∑ i : Fin n, pow (fun l => β l + (δ, α).2 * (δ, α).1 ^ 2 ^ (l : ℕ)) i *
          v i = 0}
      ≤ #{δ ∈ C | Q.eval (Polynomial.C δ) = 0} * #C + #C * t := by
        refine sum_le_card_filter_mul_add C _ _ (fun δ _ _ => card_filter_le _ _)
          fun δ _ hδ => ?_
        refine le_trans (card_le_card fun α hα => ?_) ((Polynomial.card_roots_le_natDegree hC hδ).trans
          (hδdeg δ))
        rw [mem_filter] at hα ⊢
        exact ⟨hα.1, (hiff δ α).mp hα.2⟩
    _ ≤ (n - 1) * #C + #C * t := Nat.add_le_add_right (Nat.mul_le_mul_right _ hδroots) _
    _ = (n - 1 + t) * #C := by ring

open Classical in
/-- D.4's `α` step for the accumulator on a fixed opening, counted. Let `C` be a sampling set. If
`∑_i pow_i(β) a_i ≠ e` for the values `a_i = g_i(ω)`, then at any `δ` and for any `F_1, …, F_t`,
at most `t` values `α ∈ C` satisfy `∑_i pow_i(β + α δ⃗) a_i = e + ∑_{i=1}^t F_i α^i`. -/
theorem card_acc_zeros_le {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) {σ : Type*} {n t : ℕ}
    (β : Fin t → R) (g : Fin n → MvPolynomial σ R) (ω : σ → R) {e : R}
    (he : ∑ i : Fin n, pow β i * eval ω (g i) ≠ e) (δ : R) (F : Fin t → R) :
    #{α ∈ C | ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * eval ω (g i) =
      e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1)} ≤ t := by
  set p : Polynomial R := foldF β g ω δ -
    (Polynomial.C e + ∑ i : Fin t, Polynomial.C (F i) * Polynomial.X ^ ((i : ℕ) + 1))
  have hdeg : p.natDegree ≤ t := (Polynomial.natDegree_sub_le _ _).trans (max_le
    (natDegree_foldF_le β g ω δ) ((Polynomial.natDegree_add_le _ _).trans (max_le (by simp)
      (Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
        (Polynomial.natDegree_C_mul_X_pow_le _ _).trans i.isLt))))
  have heval : ∀ α, p.eval α = ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i *
      eval ω (g i) - (e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1)) := fun α => by
    simp only [p, Polynomial.eval_sub, Polynomial.eval_add, Polynomial.eval_C,
      Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_pow, Polynomial.eval_X,
      eval_foldF]
  have hp : p ≠ 0 := fun h => he (by
    have h0 := heval 0
    rw [h, Polynomial.eval_zero] at h0
    simp only [zero_mul, add_zero, ne_eq, Nat.add_eq_zero_iff, one_ne_zero, and_false,
      not_false_eq_true, zero_pow, mul_zero, Finset.sum_const_zero] at h0
    exact (sub_eq_zero.mp h0.symm))
  refine le_trans (card_le_card fun α hα => ?_) ((Polynomial.card_roots_le_natDegree hC hp).trans hdeg)
  rw [mem_filter] at hα ⊢
  exact ⟨hα.1, by rw [heval, hα.2, sub_self]⟩

/-! ## The binding break at `k = 1` -/

variable {N : NormModel R} {κ m : ℕ}

theorem update_fin_one {α : Type*} (c c' : Fin 1 → α) : Function.update c 0 (c' 0) = c' :=
  funext fun i => by rw [Subsingleton.elim i 0, Function.update_self]

/-- Updating the one coordinate of a constant tuple of length `1`. -/
theorem update_const_fin_one {α : Type*} (a b : α) (j : Fin 1) :
    Function.update (fun _ : Fin 1 => a) j b = fun _ => b :=
  funext fun i => by rw [Subsingleton.elim i j, Function.update_self]

/-- At `k = 1` the collision is a combination of three outputs:
`z (w'' − w̄_0 − c'' w̄_1) = z w'' + (c' − c'') w(c) + (c'' − c) w(c')` with `z = c − c'`. -/
theorem rewindCollision_one {w : (Fin 1 → R) → Fin m → R} {c c' : Fin 1 → R}
    (hz : IsUnit (c 0 - c' 0)) (c'' : Fin 1 → R) (w'' : Fin m → R) :
    rewindCollision w c c' c'' w'' =
      (c 0 - c' 0) • w'' + (c' 0 - c'' 0) • w c + (c'' 0 - c 0) • w c' := by
  have hs : (c 0 - c' 0) • rewindOpening w c c' 0 = w c - w c' := by
    rw [smul_rewindOpening hz, update_fin_one]
  have hcol : rewindCollision w c c' c'' w'' = (c 0 - c' 0) • (w'' -
      (w c - c 0 • rewindOpening w c c' 0 + c'' 0 • rewindOpening w c c' 0)) := by
    simp only [rewindCollision, rewindSlack, rewindExtract, Fin.prod_univ_one, Fin.sum_univ_one,
      Fin.cons_zero, Fin.cons_succ]
  rw [hcol, smul_sub, smul_add, smul_sub, smul_comm (c 0 - c' 0) (c 0), smul_comm (c 0 - c' 0)
    (c'' 0), hs]
  module

/-- The collision at `k = 1` has norm at most `6Tγ` when the three outputs have norm at most `γ`
and the three challenges lie in `C`. -/
theorem vecNorm_rewindCollision_one_le (Ch : ChallengeSet N) {γ : ℕ}
    {w : (Fin 1 → R) → Fin m → R} {c c' c'' : Fin 1 → R} (hc : c 0 ∈ Ch.C) (hc' : c' 0 ∈ Ch.C)
    (hc'' : c'' 0 ∈ Ch.C) (hne : c 0 ≠ c' 0) {w'' : Fin m → R} (hw : N.vecNorm (w c) ≤ γ)
    (hw' : N.vecNorm (w c') ≤ γ) (hw'' : N.vecNorm w'' ≤ γ) :
    N.vecNorm (rewindCollision w c c' c'' w'') ≤ 6 * Ch.T * γ := by
  rw [rewindCollision_one (Ch.isUnit_sub _ hc _ hc' hne)]
  have h1 := vecNorm_smul_le_of_opNorm_le (Ch.opNorm_sub_le hc hc') w''
  have h2 := vecNorm_smul_le_of_opNorm_le (Ch.opNorm_sub_le hc' hc'') (w c)
  have h3 := vecNorm_smul_le_of_opNorm_le (Ch.opNorm_sub_le hc'' hc) (w c')
  have h4 := Nat.mul_le_mul_left (2 * Ch.T) hw
  have h5 := Nat.mul_le_mul_left (2 * Ch.T) hw'
  have h6 := Nat.mul_le_mul_left (2 * Ch.T) hw''
  refine (vecNorm_add_le _ _).trans ((Nat.add_le_add_right (vecNorm_add_le _ _) _).trans ?_)
  have : 6 * Ch.T * γ = 2 * Ch.T * γ + 2 * Ch.T * γ + 2 * Ch.T * γ := by ring
  omega

/-- At `k = 1` the collision of an accepted output against the openings extracted at `c, c'` is
`0` or a solution of `MSIS_{6Tγ}`. -/
theorem rewindCollision_one_spec (Ch : ChallengeSet N) {A : Matrix (Fin κ) (Fin m) R} {γ : ℕ}
    {t : Fin (1 + 1) → Fin κ → R} {w : (Fin 1 → R) → Fin m → R} {c c' c'' : Fin 1 → R}
    (hc : c 0 ∈ Ch.C) (hc' : c' 0 ∈ Ch.C) (hc'' : c'' 0 ∈ Ch.C) (hne : c 0 ≠ c' 0)
    (hw : IsAffOpening N A γ t c (w c)) (hw' : IsAffOpening N A γ t c' (w c')) {w'' : Fin m → R}
    (hw'' : IsAffOpening N A γ t c'' w'') :
    rewindCollision w c c' c'' w'' = 0 ∨
      IsMSISSolution N A (6 * Ch.T * γ) (rewindCollision w c c' c'' w'') := by
  have hC1 : ∀ x : Fin 1 → R, x 0 ∈ Ch.C → ∀ j, x j ∈ Ch.C := fun x hx j => by
    rwa [Subsingleton.elim j 0]
  have hwj : ∀ j, IsAffOpening N A γ t (Function.update c j (c' j))
      (w (Function.update c j (c' j))) := fun j => by
    rw [Subsingleton.elim j 0, update_fin_one]
    exact hw'
  rcases rewindCollision_spec Ch (hC1 c hc) (hC1 c' hc') (fun j => by
      rw [Subsingleton.elim j 0]; exact hne) hw hwj (hC1 c'' hc'') hw'' with h | ⟨h0, hA, -⟩
  · exact Or.inl h
  · exact Or.inr ⟨h0, hA, vecNorm_rewindCollision_one_le Ch hc hc' hc'' hne hw.2 hw'.2 hw''.2⟩

/-- Two outputs on the extracted openings' line give the same extraction. If `w₂(c₂)` and
`w₂(c₂')` have zero collisions against the openings `rewindExtract w c c'`, and `c₂ − c₂'` is a
unit, the openings extracted from `w₂` at `c₂, c₂'` are `rewindExtract w c c'`. -/
theorem rewindExtract_one_of_collision {w w₂ : (Fin 1 → R) → Fin m → R} {c c' c₂ c₂' : Fin 1 → R}
    (hz : IsUnit (c 0 - c' 0)) (hz₂ : IsUnit (c₂ 0 - c₂' 0))
    (h₁ : rewindCollision w c c' c₂ (w₂ c₂) = 0) (h₂ : rewindCollision w c c' c₂' (w₂ c₂') = 0) :
    rewindExtract w₂ c₂ c₂' = rewindExtract w c c' := by
  have hz' : ∀ j, IsUnit (c j - c' j) := fun j => by rw [Subsingleton.elim j 0]; exact hz
  have e₁ := (rewindCollision_eq_zero_iff hz').mp h₁
  have e₂ := (rewindCollision_eq_zero_iff hz').mp h₂
  set u := rewindExtract w c c'
  have hopen : rewindOpening w₂ c₂ c₂' 0 = u 1 := by
    rw [rewindOpening, update_fin_one, e₁, e₂]
    simp only [Fin.sum_univ_one, add_sub_add_left_eq_sub, ← sub_smul, smul_smul,
      Ring.inverse_mul_cancel _ hz₂, one_smul]
    rfl
  funext j
  refine Fin.cases ?_ (fun j => ?_) j
  · show w₂ c₂ - ∑ j, c₂ j • rewindOpening w₂ c₂ c₂' j = u 0
    rw [e₁, Fin.sum_univ_one, Fin.sum_univ_one, hopen]
    simp only [Fin.succ_zero_eq_one, add_sub_cancel_right]
  · rw [Subsingleton.elim j 0]
    exact hopen

/-- For comparison: two relaxed openings `w̄_1 = z₁⁻¹ Δ₁`, `w̄_1' = z₂⁻¹ Δ₂` of `t_1` with
`‖Δ_i‖ ≤ 2γ` and `‖z_i‖_op ≤ 2T` differ, after scaling by `z₁ z₂`, by a vector of norm at most
`8Tγ`, since `z₁ z₂ (w̄_1 − w̄_1') = z₂ Δ₁ − z₁ Δ₂`. -/
theorem vecNorm_gap_smul_sub_le {T γ : ℕ} {z₁ z₂ : R} {x₁ x₂ : Fin m → R}
    (h₁ : N.opNorm z₁ ≤ 2 * T) (h₂ : N.opNorm z₂ ≤ 2 * T) (hx₁ : N.vecNorm (z₁ • x₁) ≤ 2 * γ)
    (hx₂ : N.vecNorm (z₂ • x₂) ≤ 2 * γ) : N.vecNorm ((z₁ * z₂) • (x₁ - x₂)) ≤ 8 * T * γ := by
  have h : (z₁ * z₂) • (x₁ - x₂) = z₂ • (z₁ • x₁) - z₁ • (z₂ • x₂) := by
    rw [smul_sub, smul_smul, smul_smul, mul_comm z₂ z₁]
  rw [h]
  have e1 := (vecNorm_smul_le_of_opNorm_le h₂ (z₁ • x₁)).trans (Nat.mul_le_mul_left _ hx₁)
  have e2 := (vecNorm_smul_le_of_opNorm_le h₁ (z₂ • x₂)).trans (Nat.mul_le_mul_left _ hx₂)
  have : 8 * T * γ = 2 * T * (2 * γ) + 2 * T * (2 * γ) := by ring
  exact (N.vecNorm_sub_le _ _).trans (by omega)

end ProtogaLattice.Protocols
