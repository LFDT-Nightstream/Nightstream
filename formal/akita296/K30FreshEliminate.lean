import K30FreshFrame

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

namespace Frame

variable [DecidableEq K] (s : Frame K m)

variable (z : Wire K m) (i j : Cube m) (y : K)

def insert : Frame K m :=
  let u := s.weights z
  let denom := moment (s.points z) (s.coeff u) i j
  ⟨(s.extend z).basis, (s.extend z).active, s.count + 1, s.points z, fun t =>
    let w := s.weights t
    let a := moment (s.points t) (s.coeff w) i j / denom
    Vector.ofFn (Fin.cons (-a) (fun p : Fin s.count => w[p.val] - a * u[p.val])),
    Fin.cons y s.replies⟩

omit [DecidableEq K] in
theorem expand (k l : Cube m) :
    s.residual z k l = feature z k * feature z l +
      ∑ p, (s.weights z)[p.val] * (feature (s.wires p) k * feature (s.wires p) l) := by
  unfold residual moment
  rw [Fin.sum_univ_succ]
  simp only [points, coeff, Fin.cons_zero, Fin.cons_succ, one_mul, mul_assoc]

theorem insert_residual (t : Wire K m) (k l : Cube m) :
    (s.insert z i j y).residual t k l =
      s.residual t k l - s.residual t i j / s.residual z i j * s.residual z k l := by
  let a := s.residual t i j / s.residual z i j
  let f := fun p : Wire K m => feature p k * feature p l
  have reduce : (s.insert z i j y).residual t k l =
      f t + (-a * f z + ((∑ p, (s.weights t)[p.val] * f (s.wires p)) -
        a * ∑ p, (s.weights z)[p.val] * f (s.wires p))) := by
    rw [expand]
    simp only [insert, Vector.getElem_ofFn, a, residual, f]
    erw [Fin.sum_univ_succ (n := s.count)]
    simp only [points, Fin.eta, Fin.cons_zero, Fin.cons_succ, Finset.mul_sum,
      ← Finset.sum_sub_distrib, sub_mul, mul_assoc]
  rw [reduce, s.expand t k l, s.expand z k l]
  unfold f a
  ring

theorem agrees_insert (M : Mask (Cube m) K) (d : Cube m → K) :
    (s.insert z i j y).Agrees M d ↔ s.Agrees M d ∧ evaluate M d z = y := by
  change (∀ p : Fin (s.count + 1), evaluate M d (s.points z p) =
    (Fin.cons y s.replies : Fin (s.count + 1) → K) p) ↔ _
  rw [Fin.forall_fin_succ]
  simp only [points, Fin.cons_zero, Fin.cons_succ, Agrees, and_comm]

theorem insert_good (ok : s.Good) (pick : s.pivot z = some (i, j)) :
    (s.insert z i j y).Good := by
  obtain ⟨ne, nz⟩ := chosen _ _ _ pick
  change s.residual z i j ≠ 0 at nz
  refine ⟨s.covers ok z, ?_, ?_⟩
  · change ∀ t : Fin (s.count + 1), ∀ k l, k ≠ l →
      (s.insert z i j y).residual (s.points z t) k l = 0
    rw [Fin.forall_fin_succ]
    constructor
    · intro k l _
      rw [points, Fin.cons_zero, insert_residual, div_self nz, one_mul, sub_self]
    · intro t k l hkl
      rw [points, Fin.cons_succ, insert_residual, ok.zero t k l hkl,
        ok.zero t i j ne, zero_div, zero_mul, sub_self]
  · intro k l hkl
    obtain ⟨N, hN⟩ := ok.direction i j ne
    obtain ⟨M, hM⟩ := ok.direction k l hkl
    refine ⟨M + (-(s.residual z k l / s.residual z i j)) • N, fun t => ?_⟩
    rw [linear_eval, hM, hN, insert_residual, div_eq_mul_inv, div_eq_mul_inv]
    ring

theorem free (ok : s.Good) (pick : s.pivot z = some (i, j)) :
    ∃ N : Mask (Cube m) K, evaluate N 0 z = 1 ∧ ∀ p, evaluate N 0 (s.wires p) = 0 := by
  obtain ⟨ne, nz⟩ := chosen _ _ _ pick
  change s.residual z i j ≠ 0 at nz
  obtain ⟨M, hM⟩ := ok.direction i j ne
  have zero (t : Wire K m) : evaluate 0 0 t = (0 : K) := by
    simp [evaluate, value, row, dot]
  refine ⟨0 + (s.residual z i j)⁻¹ • M, ?_, fun p => ?_⟩
  · rw [linear_eval, zero, hM, zero_add, inv_mul_cancel₀ nz]
  · rw [linear_eval, zero, hM, ok.zero p i j ne, mul_zero, add_zero]

end Frame

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.insert
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.expand
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.insert_residual
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.agrees_insert
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.insert_good
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.Frame.free
