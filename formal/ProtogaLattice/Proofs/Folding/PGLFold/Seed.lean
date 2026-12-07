import ProtogaLattice.Proofs.Folding.PGLFold.Complete
import Mathlib.Algebra.Ring.GeomSum

/-!
# D.4's (α, δ) step: identifying the coefficients of `∑_i pow_i(β + α δ⃗) v_i`

Paper: Appendix D.4, lines 1376–1383 ("by identifying each coefficient") of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`, with Figure 2's seed
`β* = β + α δ⃗` and `δ⃗_ℓ = δ^{2^ℓ}` (line 541). DR-001 item 6 uses the same step.

Take rows `v_0, …, v_{n−1}` with `n ≤ 2^t`, and a sampling set `S` with `2^t − 1 < |S|`. If
`∑_i pow_i(β + α δ⃗) v_i = 0` for all `α, δ ∈ S`, then every `v_i` is zero (`eq_zero_of_pow_seed`).
The sum has degree at most `t` in `α` and at most `2^t − 1` in `δ`. So the grid lemma, applied once
in each variable, makes `seedPoly β v = ∑_i pow_i(β + X δ⃗) v_i ∈ R[X][δ]` the zero polynomial.
Over `t + 1` bits, `seedPoly` is `A + (β_t + X δ^{2^t}) B`, where `A` and `B` are over `t` bits and
have `δ`-degree below `2^t` (`seedPoly_succ`). The coefficients of `δ^{m + 2^t}` give `X B = 0`,
so `B = 0` and then `A = 0`. Induction on `t` gives `v = 0` (`eq_zero_of_seedPoly_eq_zero`). This
induction replaces the triangular argument over the bit supersets of each row.

D.4's other use of the seed is `eval_zero_eq_of_eval_eq`. A polynomial of degree at most `t` that
agrees with `e + ∑_{i=1}^t F_i α^i` on `S` takes the value `e` at `0`.
-/

namespace ProtogaLattice.Protocols

open Polynomial Finset ProtogaLattice.Math ProtogaLattice.Relations

variable {R : Type*} [CommRing R]

/-- The factor `β_ℓ + X δ^{2^ℓ}` of the seed, with `X` the inner and `δ` the outer variable of
`R[X][X]`. -/
noncomputable def seedFactor {t : ℕ} (β : Fin t → R) (l : Fin t) : R[X][X] :=
  C (C (β l)) + C X * X ^ 2 ^ (l : ℕ)

/-- `∑_{i < 2^t} pow_i(β + X δ⃗) v_i`, with `X` and `δ` formal. -/
noncomputable def seedPoly {t : ℕ} (β : Fin t → R) (v : ℕ → R) : R[X][X] :=
  ∑ i ∈ range (2 ^ t), pow (seedFactor β) i * C (C (v i))

theorem natDegree_pow_seedFactor_le {t : ℕ} (β : Fin t → R) (i : ℕ) :
    (pow (seedFactor β) i).natDegree ≤ 2 ^ t - 1 := by
  refine (natDegree_prod_le _ _).trans ?_
  calc ∑ l : Fin t, (if i.testBit l then seedFactor β l else 1).natDegree
      ≤ ∑ l : Fin t, 2 ^ (l : ℕ) := sum_le_sum fun l _ => by
        split_ifs
        · exact (natDegree_add_le _ _).trans (max_le (by simp)
            ((natDegree_C_mul_le _ _).trans (natDegree_X_pow_le _)))
        · simp
    _ = 2 ^ t - 1 := by
      rw [Fin.sum_univ_eq_sum_range (fun l => 2 ^ l) t, Nat.geomSum_eq le_rfl]
      simp

theorem natDegree_seedPoly_le {t : ℕ} (β : Fin t → R) (v : ℕ → R) :
    (seedPoly β v).natDegree ≤ 2 ^ t - 1 :=
  natDegree_sum_le_of_forall_le _ _ fun i _ =>
    (natDegree_mul_C_le _ _).trans (natDegree_pow_seedFactor_le β i)

/-- Below `2^t` the top bit is clear, so `pow_i(γ) = pow_i(γ_0, …, γ_{t−1})`. -/
theorem pow_castSucc_of_lt {t : ℕ} (γ : Fin (t + 1) → R) {i : ℕ} (hi : i < 2 ^ t) :
    pow γ i = pow (fun l : Fin t => γ l.castSucc) i := by
  rw [Relations.pow, Fin.prod_univ_castSucc, Fin.val_last, Nat.testBit_lt_two_pow hi]
  simp only [Bool.false_eq_true, ite_false, mul_one, Fin.val_castSucc]
  rfl

/-- `pow_{2^t + i}(γ) = pow_i(γ_0, …, γ_{t−1}) γ_t` for `i < 2^t`. -/
theorem pow_two_pow_add {t : ℕ} (γ : Fin (t + 1) → R) {i : ℕ} (hi : i < 2 ^ t) :
    pow γ (2 ^ t + i) = pow (fun l : Fin t => γ l.castSucc) i * γ (Fin.last t) := by
  rw [Relations.pow, Fin.prod_univ_castSucc, Fin.val_last, Nat.testBit_two_pow_add_eq,
    Nat.testBit_lt_two_pow hi, Relations.pow]
  simp only [Bool.not_false, ite_true]
  congr 1
  exact prod_congr rfl fun l _ => by rw [Fin.val_castSucc, Nat.testBit_two_pow_add_gt l.isLt]

/-- Peeling the top bit, `seedPoly` over `t + 1` bits is `A + (β_t + X δ^{2^t}) B`, with `A` the
rows below `2^t` and `B` the rows from `2^t`. -/
theorem seedPoly_succ {t : ℕ} (β : Fin (t + 1) → R) (v : ℕ → R) :
    seedPoly β v = seedPoly (fun l : Fin t => β l.castSucc) v +
      seedFactor β (Fin.last t) *
        seedPoly (fun l : Fin t => β l.castSucc) fun i => v (2 ^ t + i) := by
  have hγ : (fun l : Fin t => seedFactor β l.castSucc) = seedFactor fun l : Fin t => β l.castSucc :=
    funext fun l => by simp [seedFactor]
  unfold seedPoly
  rw [show 2 ^ (t + 1) = 2 ^ t + 2 ^ t by rw [pow_succ, mul_two], sum_range_add, mul_sum]
  refine congrArg₂ (· + ·) (sum_congr rfl fun i hi => ?_) (sum_congr rfl fun i hi => ?_)
  · rw [pow_castSucc_of_lt _ (mem_range.mp hi), hγ]
  · rw [pow_two_pow_add _ (mem_range.mp hi), hγ]
    ring

/-- If `∑_i pow_i(β + X δ⃗) v_i` is the zero polynomial in `X` and `δ`, every row below `2^t` is
zero. -/
theorem eq_zero_of_seedPoly_eq_zero :
    ∀ {t : ℕ} (β : Fin t → R) {v : ℕ → R}, seedPoly β v = 0 → ∀ i < 2 ^ t, v i = 0
  | 0, β, v, h, i, hi => by
    obtain rfl : i = 0 := by simpa using hi
    have h' : C (C (v 0)) = (0 : R[X][X]) := by simpa [seedPoly, Relations.pow] using h
    simpa using h'
  | t + 1, β, v, h, i, hi => by
    rw [seedPoly_succ] at h
    set β' : Fin t → R := fun l => β l.castSucc
    set A := seedPoly β' v
    set B := seedPoly β' fun i => v (2 ^ t + i)
    have hA : A.natDegree ≤ 2 ^ t - 1 := natDegree_seedPoly_le β' v
    have hB : B.natDegree ≤ 2 ^ t - 1 := natDegree_seedPoly_le β' _
    have ht : 0 < 2 ^ t := Nat.two_pow_pos t
    have hB0 : B = 0 := by
      refine AddMonoidAlgebra.ext <| Finsupp.ext fun m => ?_
      change B.coeff m = (0 : R[X][X]).coeff m
      have hm := congrArg (fun p : R[X][X] => p.coeff (m + 2 ^ t)) h
      simp only [coeff_add, seedFactor, add_mul, coeff_C_mul, mul_assoc, coeff_X_pow_mul,
        Fin.val_last, coeff_zero] at hm
      rw [coeff_eq_zero_of_natDegree_lt (by omega : A.natDegree < m + 2 ^ t),
        coeff_eq_zero_of_natDegree_lt (by omega : B.natDegree < m + 2 ^ t), mul_zero, zero_add,
        zero_add] at hm
      rw [coeff_zero]
      exact (mul_left_mem_nonZeroDivisors_eq_zero_iff (X_mem_nonZeroDivisors (R := R))).mp hm
    have hA0 : A = 0 := by simpa [hB0] using h
    by_cases hit : i < 2 ^ t
    · exact eq_zero_of_seedPoly_eq_zero β' hA0 i hit
    · have h2 := eq_zero_of_seedPoly_eq_zero β' hB0 (i - 2 ^ t) (by rw [pow_succ] at hi; omega)
      rwa [Nat.add_sub_cancel' (not_lt.mp hit)] at h2

/-- Evaluating the outer variable of `seedPoly` at `δ ∈ R` gives Figure 2's seed in `X`
(`foldSeed`). -/
theorem eval_C_seedPoly {t : ℕ} (β : Fin t → R) (v : ℕ → R) (δ : R) :
    (seedPoly β v).eval (C δ) = ∑ i ∈ range (2 ^ t), pow (foldSeed β δ) i * C (v i) := by
  rw [seedPoly, eval_finsetSum]
  refine sum_congr rfl fun i _ => ?_
  rw [eval_mul, eval_C, ← coe_evalRingHom, pow_map]
  congr 2
  funext l
  simp [seedFactor, foldSeed]

/-- `(∑_i pow_i(β + X δ⃗) v_i)(α) = ∑_i pow_i(β + α δ⃗) v_i`. -/
theorem eval_sum_pow_foldSeed {t : ℕ} (s : Finset ℕ) (β : Fin t → R) (v : ℕ → R) (δ α : R) :
    (∑ i ∈ s, pow (foldSeed β δ) i * C (v i)).eval α =
      ∑ i ∈ s, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * v i := by
  rw [eval_finsetSum]
  refine sum_congr rfl fun i _ => ?_
  rw [eval_mul, eval_C, ← coe_evalRingHom, pow_map]
  simp [foldSeed]

/-- D.4's last step ("by identifying each coefficient", lines 1376–1383). Let `S` be a sampling
set with `2^t − 1 < |S|` and `n ≤ 2^t`. If `∑_i pow_i(β + α δ⃗) v_i = 0` for all `δ, α ∈ S`, with
`δ⃗_ℓ = δ^{2^ℓ}`, then every `v_i` is zero. -/
theorem eq_zero_of_pow_seed {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {n t : ℕ} (hn : n ≤ 2 ^ t)
    (hcard : 2 ^ t - 1 < S.card) (β : Fin t → R) {v : Fin n → R}
    (h : ∀ δ ∈ S, ∀ α ∈ S, ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * v i = 0) :
    ∀ i, v i = 0 := by
  classical
  set v' : ℕ → R := fun i => if hi : i < n then v ⟨i, hi⟩ else 0 with hv'
  have hsum : ∀ γ : Fin t → R,
      ∑ i : Fin n, pow γ i * v i = ∑ i ∈ range (2 ^ t), pow γ i * v' i := fun γ => by
    rw [← sum_subset (range_subset_range.mpr hn) fun i _ hi => by
      simp [hv', dite_eq_right (by simpa using hi : ¬ i < n)]]
    rw [← Fin.sum_univ_eq_sum_range (fun i => pow γ i * v' i) n]
    exact sum_congr rfl fun i _ => by simp [hv']
  have ht : t < S.card := (Nat.le_sub_one_of_lt (Nat.lt_two_pow_self)).trans_lt hcard
  have hQδ : ∀ δ ∈ S, (seedPoly β v').eval (C δ) = 0 := fun δ _ => by
    rw [eval_C_seedPoly]
    refine Polynomial.eq_zero_of_eval_eq_zero hS ((natDegree_sum_le_of_forall_le _ _ fun i _ =>
      (natDegree_mul_C_le _ _).trans (natDegree_pow_foldSeed_le β δ i)).trans_lt ht) fun α hα => ?_
    rw [eval_sum_pow_foldSeed, ← hsum]
    exact h δ (by assumption) α hα
  have hQ : seedPoly β v' = 0 := by
    refine Polynomial.eq_zero_of_eval_eq_zero (S := S.image C) ?_ ?_ fun x hx => ?_
    · intro x hx y hy hxy
      obtain ⟨a, ha, rfl⟩ := mem_image.mp hx
      obtain ⟨b, hb, rfl⟩ := mem_image.mp hy
      rw [← C_sub]
      exact mem_nonZeroDivisors_of_coeff_mem 0
        (by simpa using hS a ha b hb fun hab => hxy (by rw [hab]))
    · rw [card_image_of_injective _ C_injective]
      exact (natDegree_seedPoly_le β v').trans_lt hcard
    · obtain ⟨δ, hδ, rfl⟩ := mem_image.mp hx
      exact hQδ δ hδ
  intro i
  have h0 := eq_zero_of_seedPoly_eq_zero β hQ i (i.isLt.trans_le hn)
  simpa [hv'] using h0

/-- A polynomial of degree at most `t` that agrees with `e + ∑_{i=1}^t F_i α^i` on a sampling set
`S` with `t < |S|` takes the value `e` at `0`. -/
theorem eval_zero_eq_of_eval_eq {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {t : ℕ} (hcard : t < S.card)
    {p : R[X]} (hp : p.natDegree ≤ t) {e : R} {F : Fin t → R}
    (h : ∀ α ∈ S, p.eval α = e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1)) : p.eval 0 = e := by
  set q : R[X] := C e + ∑ i : Fin t, C (F i) * X ^ ((i : ℕ) + 1)
  have hq : q.natDegree ≤ t :=
    (natDegree_add_le _ _).trans (max_le (by simp) (natDegree_sum_le_of_forall_le _ _ fun i _ =>
      (natDegree_C_mul_X_pow_le _ _).trans i.isLt))
  have hzero : p - q = 0 :=
    Polynomial.eq_zero_of_eval_eq_zero hS ((natDegree_sub_le _ _).trans_lt (max_lt (hp.trans_lt hcard)
      (hq.trans_lt hcard))) fun α hα => by simp [q, eval_finsetSum, h α hα]
  have h0 := congrArg (eval 0) hzero
  simpa [q, eval_finsetSum, sub_eq_zero] using h0

end ProtogaLattice.Protocols
