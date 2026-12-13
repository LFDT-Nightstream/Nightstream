import ProtogaLattice.Implementation.Compression.Akita.Registered.KeyCheck

/-! # Evaluating the registered matrix weights by sparse cells -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
open CompressedArgument Finset
attribute [local instance] Circuit.fact_nonSquare_v1

def sparseSum {e : ℕ} (cells : List (FqCell Params.v1Modulus (2^25) (2^e)))
    (row : ℕ → E) (col : Fin (2^e) → E) : E :=
  cells.foldl (fun acc t => acc + row t.row.val * Fq2.ofBase t.val * col t.col) 0

theorem sparseSum_eq {e : ℕ} (C : FqCCS Params.v1Modulus (2^25) (2^e) 4)
    (m : Fin 4) (row : ℕ → E) (col : Fin (2^e) → E) :
    sparseSum (C.mats m) row col = ∑ y ∈ Finset.range (2^25), row y *
      ∑ b : Fin e → Bool, algebraMap Base E
        (C.toSpec.M m ((binEquiv 25).symm ⟨y % 2^25, Nat.mod_lt _ (by decide)⟩) b) *
          col (binEquiv e b) := by
  rw [← Fin.sum_univ_eq_sum_range]
  simp only [sparseSum, FqCCS.toSpec, Nat.mod_eq_of_lt (Fin.isLt _), Fin.eta,
    Equiv.apply_symm_apply]
  generalize C.mats m = cells
  apply Eq.trans _ (zero_add _)
  generalize (0 : E) = acc
  induction cells generalizing acc with
  | nil => simp
  | cons c cs ih =>
    have splitCell (y : Fin (2^25)) (b : Fin e → Bool) :
        (((c :: cs).filter fun t => t.row = y ∧ t.col = binEquiv e b).map
          fun t => toZ t.val).sum =
        (if c.row = y then if (binEquiv e).symm c.col = b then toZ c.val else 0 else 0) +
        ((cs.filter fun t => t.row = y ∧ t.col = binEquiv e b).map fun t => toZ t.val).sum := by
      by_cases hy : c.row = y <;> by_cases hb : (binEquiv e).symm c.col = b <;>
        simp [← Equiv.symm_apply_eq, hy, hb]
    rw [List.foldl_cons, ih, add_assoc]
    simp only [splitCell, map_add, add_mul, sum_add_distrib, mul_add]
    refine congrArg (acc + ·) ?_
    refine congrArg (· + _) ?_
    rw [sum_eq_single_of_mem c.row (mem_univ _) (fun y _ hy => by simp [Ne.symm hy])]
    rw [sum_eq_single_of_mem ((binEquiv e).symm c.col) (mem_univ _)
      (fun b _ hb => by simp [Ne.symm hb])]
    simp only [ite_true, Equiv.apply_symm_apply, ofBase_eq_algebraMap, mul_assoc]

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
