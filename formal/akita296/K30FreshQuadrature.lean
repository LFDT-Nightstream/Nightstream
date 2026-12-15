import K30FreshMoments

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder

namespace Sampling

variable {K : Type} [Field K] {m n : ℕ}

variable (M : Mask (Cube m) K) (d : Cube m → K)
variable (z : Fin n → Wire K m) (w : Fin n → K)

theorem weighted :
    ∑ t, w t * evaluate M d (z t) =
      (∑ i, d i * moment z w i i) + ∑ i, ∑ j, row M i j * moment z w i j := by
  have expand (t : Fin n) :
      w t * evaluate M d (z t) =
        (∑ i, d i * (w t * feature (z t) i * feature (z t) i)) +
        ∑ i, ∑ j, row M i j * (w t * feature (z t) i * feature (z t) j) := by
    unfold evaluate value dot
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    simp only [mul_add, Finset.mul_sum]
    refine congrArg₂ (· + ·) (by ring) (Finset.sum_congr rfl fun j _ => by ring)
  simp only [expand, Finset.sum_add_distrib, moment, Finset.mul_sum]
  refine congrArg₂ (· + ·) Finset.sum_comm ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

theorem sum_diagonal [DecidableEq K] (b : Book (Cube m) K)
    (covered : ∀ t, b.represents b.used (feature (z t)))
    (noneLeft : choose z w b.used = none) :
    ∑ t, w t * evaluate M d (z t) = ∑ i ∈ b.used, d i * moment z w i i := by
  obtain ⟨off, outside⟩ := diagonal_only z w b covered noneLeft
  rw [weighted, Finset.sum_eq_zero (s := Finset.univ) (f := fun i =>
    ∑ j, row M i j * moment z w i j) (fun i _ => ?_), add_zero]
  · exact (Finset.sum_subset (Finset.subset_univ _) fun i _ hi => by
      rw [outside i hi, mul_zero]).symm
  · apply Finset.sum_eq_zero
    intro j _
    by_cases eq : i = j
    · subst j
      simp [row]
    · rw [off i j eq, mul_zero]

def impulseMask (K : Type) [Field K] (i j : Cube m) : Mask (Cube m) K :=
  fun k l => if k = i ∧ l = j then 1 else 0

theorem impulse_eval (t : Wire K m) {i j : Cube m} (ne : i ≠ j) :
    evaluate (impulseMask K i j) 0 t = feature t i * feature t j := by
  have one (k l : Cube m) : row (impulseMask K i j) k l =
      if k = i then (if l = j then 1 else 0) else 0 := by
    by_cases h : k = i
    · subst k
      by_cases hl : l = j <;> simp [row, impulseMask, hl, ne]
    · simp [row, impulseMask, h]
  simp [evaluate, value, dot, one, ite_mul, mul_ite]

theorem linear_eval (N : Mask (Cube m) K) (a : K) (t : Wire K m) :
    evaluate (M + a • N) d t = evaluate M d t + a * evaluate N 0 t := by
  have eq (i j : Cube m) : row (M + a • N) i j = row M i j + a * row N i j := by
    by_cases h : i = j <;> simp [row, h]
  unfold evaluate value
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  simp only [dot, eq, add_mul, Finset.sum_add_distrib, mul_assoc,
    ← Finset.mul_sum, Pi.zero_apply, zero_mul, zero_add]
  ring

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.weighted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.sum_diagonal
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.impulseMask
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.impulse_eval
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.linear_eval
