import ProtogaLattice.Foundations.Norms.Norm
import Mathlib.Data.Matrix.Basic

/-!
# Ajtai commitments, binding and relaxed binding

Paper: Section 2.5 (Definition 3, MSIS), Section 2.6 (Ajtai commitments) and Section 2.7 (weak
openings and relaxed binding), lines 217–238.

The commitment to `w ∈ R^m` is `A w` (`Matrix.mulVec`, written `A *ᵥ w`), linear in `w`
(`mulVec_sum_smul`). MSIS hardness is an assumption and is not formalized. The theorems here are
the deterministic steps the paper states. Two distinct openings of one commitment with norm at
most `B` differ by an `MSIS_{2B}` solution (`binding_collision`). Two `B`-weak openings
`(Δ_1, x_1)`, `(Δ_2, x_2)` with `‖Δ_i‖_op ≤ 2T` and `Δ_1 x_2 ≠ Δ_2 x_1` give the `MSIS_{4TB}`
solution `Δ_1 x_2 − Δ_2 x_1` (`weakOpening_collision`).

Definition 3 asks for `x ∈ R^m` over the integer ring. Here vectors live in `R_q^m`, and the
centred lift of a solution here is a solution there with the same norm. That is the direction the
reductions need.
-/

namespace ProtogaLattice.Relations

open ProtogaLattice.Math Matrix

variable {R : Type*} [CommRing R] {κ m : ℕ}

/-- Definition 3 over `R_q`: `v` is nonzero, `A v = 0` and `‖v‖ ≤ β`. -/
def IsMSISSolution (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (β : ℕ) (v : Fin m → R) :
    Prop :=
  v ≠ 0 ∧ A *ᵥ v = 0 ∧ N.vecNorm v ≤ β

/-- `v` padded with zeros to width `m`. -/
def padZero {n : ℕ} (v : Fin n → R) : Fin m → R :=
  fun j => if hj : j.val < n then v ⟨j.val, hj⟩ else 0

/-- A solution for the first `n` columns of `A`, padded with zeros, is a solution for `A`. So MSIS
on the first `n` columns of a uniform key is no easier than on the whole key, with the same rank,
ring and bound: a narrower width is no easier. -/
theorem isMSISSolution_padZero (N : NormModel R) {n : ℕ} (h : n ≤ m)
    {A : Matrix (Fin κ) (Fin m) R} {β : ℕ} {v : Fin n → R}
    (hv : IsMSISSolution N (A.submatrix id (Fin.castLE h)) β v) :
    IsMSISSolution N A β (padZero v) := by
  obtain ⟨hne, hA, hβ⟩ := hv
  have hpad : ∀ j : Fin n, padZero (m := m) v (Fin.castLE h j) = v j := fun j => by
    simp [padZero]
  refine ⟨fun h0 => hne (funext fun j => by rw [← hpad j, h0]; rfl), ?_, ?_⟩
  · funext i
    have hi := congrFun hA i
    simp only [mulVec, dotProduct, submatrix_apply, id, Pi.zero_apply] at hi ⊢
    rw [← hi, ← Finset.sum_subset (Finset.subset_univ
      ((Finset.univ : Finset (Fin n)).map (Fin.castLEEmb h))), Finset.sum_map]
    · simp only [Fin.castLEEmb_apply, hpad]
    · intro j _ hj
      have hjn : ¬ j.val < n := fun hlt => hj (Finset.mem_map.mpr ⟨⟨j.val, hlt⟩,
        Finset.mem_univ _, Fin.ext rfl⟩)
      simp [padZero, hjn]
  · rw [NormModel.vecNorm_le_iff] at hβ ⊢
    intro j
    unfold padZero
    split_ifs with hj
    · exact hβ _
    · rw [N.norm_zero]
      exact Nat.zero_le _

/-- Section 2.7: `(Δ, x)` is a `B`-weak opening of `cm` if `Δ · cm = A x` and `‖x‖ ≤ B`. The paper
also asks `Δ ∈ C − C`. The theorems below use its consequence `‖Δ‖_op ≤ 2T`
(`ChallengeSet.opNorm_sub_le`). -/
def IsWeakOpening (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (B : ℕ) (cm : Fin κ → R)
    (Δ : R) (x : Fin m → R) : Prop :=
  Δ • cm = A *ᵥ x ∧ N.vecNorm x ≤ B

/-- Section 2.6: the commitment is linear, so `∑_j c_j (A w_j)` commits to `∑_j c_j w_j`. -/
theorem mulVec_sum_smul {ι : Type*} [Fintype ι] (A : Matrix (Fin κ) (Fin m) R) (c : ι → R)
    (w : ι → Fin m → R) : A *ᵥ (∑ j, c j • w j) = ∑ j, c j • A *ᵥ w j := by
  simp [mulVec_sum, mulVec_smul]

/-- Section 2.6: two distinct openings of `cm` with norm at most `B` differ by an `MSIS_{2B}`
solution. -/
theorem binding_collision {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {B : ℕ}
    {cm : Fin κ → R} {x₁ x₂ : Fin m → R} (h₁ : A *ᵥ x₁ = cm) (h₂ : A *ᵥ x₂ = cm)
    (hn₁ : N.vecNorm x₁ ≤ B) (hn₂ : N.vecNorm x₂ ≤ B) (hne : x₁ ≠ x₂) :
    IsMSISSolution N A (2 * B) (x₁ - x₂) := by
  refine ⟨sub_ne_zero.mpr hne, by rw [mulVec_sub, h₁, h₂, sub_self], ?_⟩
  calc N.vecNorm (x₁ - x₂) ≤ N.vecNorm x₁ + N.vecNorm x₂ := N.vecNorm_sub_le x₁ x₂
    _ ≤ 2 * B := by omega

/-- Section 2.7 (relaxed binding): two `B`-weak openings `(Δ_1, x_1)`, `(Δ_2, x_2)` of one
commitment with `‖Δ_i‖_op ≤ 2T` and `Δ_1 x_2 ≠ Δ_2 x_1` give the `MSIS_{4TB}` solution
`Δ_1 x_2 − Δ_2 x_1`. -/
theorem weakOpening_collision {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {B T : ℕ}
    {cm : Fin κ → R} {Δ₁ Δ₂ : R} {x₁ x₂ : Fin m → R} (h₁ : IsWeakOpening N A B cm Δ₁ x₁)
    (h₂ : IsWeakOpening N A B cm Δ₂ x₂) (hΔ₁ : N.opNorm Δ₁ ≤ 2 * T) (hΔ₂ : N.opNorm Δ₂ ≤ 2 * T)
    (hne : Δ₁ • x₂ ≠ Δ₂ • x₁) : IsMSISSolution N A (4 * T * B) (Δ₁ • x₂ - Δ₂ • x₁) := by
  refine ⟨sub_ne_zero.mpr hne, ?_, ?_⟩
  · rw [mulVec_sub, mulVec_smul, mulVec_smul, ← h₁.1, ← h₂.1, smul_smul, smul_smul, mul_comm,
      sub_self]
  · calc N.vecNorm (Δ₁ • x₂ - Δ₂ • x₁) ≤ N.vecNorm (Δ₁ • x₂) + N.vecNorm (Δ₂ • x₁) :=
          N.vecNorm_sub_le _ _
      _ ≤ N.opNorm Δ₁ * N.vecNorm x₂ + N.opNorm Δ₂ * N.vecNorm x₁ :=
          add_le_add (N.vecNorm_smul_le _ _) (N.vecNorm_smul_le _ _)
      _ ≤ 2 * T * B + 2 * T * B := add_le_add (Nat.mul_le_mul hΔ₁ h₂.2) (Nat.mul_le_mul hΔ₂ h₁.2)
      _ = 4 * T * B := by ring

end ProtogaLattice.Relations
