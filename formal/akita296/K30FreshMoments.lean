import K30FreshPrefix
import K30FreshTensor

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

variable (z : Fin n → Wire K m) (w : Fin n → K)

def moment (i j : Cube m) := ∑ t, w t * feature (z t) i * feature (z t) j

theorem symmetry (i j : Cube m) : moment z w i j = moment z w j i := by
  apply Finset.sum_congr rfl
  intro t _
  ring

def column (i : Cube m) : Fin (n + 1) → K :=
  Fin.cons (-moment z w i i) fun t => w t * feature (z t) i

theorem column_eval (i j : Cube m) :
    (∑ t : Fin (n + 1), column z w i t *
      feature ((Fin.cons (embed K i) z : Fin (n + 1) → Wire K m) t) j) =
      if j = i then 0 else moment z w i j := by
  rw [Fin.sum_univ_succ]
  simp only [column, Fin.cons_zero, Fin.cons_succ, feature_embed, moment]
  by_cases eq : j = i <;> simp [eq]

variable [DecidableEq K]

private def ordered {I : Type} [LinearOrder I] (u : Finset I) := u.sort (· ≤ ·)

private theorem in_order {I : Type} [LinearOrder I] {u : Finset I} {i : I} (h : i ∈ u) :
    i ∈ ordered u := (Finset.mem_sort _).mpr h

def choose (u : Finset (Cube m)) : Option (Cube m × Cube m) :=
  (ordered u).findSome? fun i =>
    (firstSupport (Fin.cons (embed K i) z) (column z w i)).map (Prod.mk i)

theorem chosen (u : Finset (Cube m)) {i j : Cube m}
    (pick : choose z w u = some (i, j)) : i ≠ j ∧ moment z w i j ≠ 0 := by
  obtain ⟨a, _, ha⟩ := List.exists_of_findSome?_eq_some pick
  obtain ⟨b, pos, eq⟩ := Option.map_eq_some_iff.mp ha
  cases eq
  have ne := (firstSupport_spec _ _ pos).1
  rw [column_eval] at ne
  split at ne
  · exact (ne rfl).elim
  · exact ⟨Ne.symm (by assumption), ne⟩

theorem diagonal_only (b : Book (Cube m) K)
    (covered : ∀ t, b.represents b.used (feature (z t)))
    (noneLeft : choose z w b.used = none) :
    (∀ i j, i ≠ j → moment z w i j = 0) ∧
    (∀ i ∉ b.used, moment z w i i = 0) := by
  have atRow (i : Cube m) (hi : i ∈ b.used) (j : Cube m) (hij : i ≠ j) :
      moment z w i j = 0 := by
    have no := List.findSome?_eq_none_iff.mp noneLeft i (in_order hi)
    have van := (firstSupport_none_iff _ _).mp (Option.map_eq_none_iff.mp no) j
    rwa [column_eval, ite_eq_right (Ne.symm hij)] at van
  have outside (i : Cube m) (hi : i ∉ b.used) (j : Cube m) : moment z w i j = 0 := by
    by_cases hj : j ∈ b.used
    · rw [symmetry]
      exact atRow j hj i (fun eq => hi (eq ▸ hj))
    have rel : moment z w i j = ∑ k, b.coeff i k * moment z w k j := by
      unfold moment
      rw [Finset.sum_congr rfl (g := fun t => w t * dot (b.coeff i) (feature (z t)) *
        feature (z t) j) (fun t _ => by rw [covered t i hi])]
      simp only [dot, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun t _ => by ring
    rw [rel]
    apply Finset.sum_eq_zero
    intro k _
    by_cases hk : k ∈ b.used
    · rw [atRow k hk j (fun eq => hj (eq ▸ hk)), mul_zero]
    · rw [b.support i k hk, zero_mul]
  exact ⟨fun i j ne => if hi : i ∈ b.used then atRow i hi j ne else outside i hi j,
    fun i hi => outside i hi i⟩

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.moment
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.symmetry
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.column
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.column_eval
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.choose
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.chosen
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.diagonal_only
