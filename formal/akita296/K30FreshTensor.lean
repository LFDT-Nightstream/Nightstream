import K30FreshMask

namespace ProtogaLattice.Akita.K30.Fresh.Arithmetic

open Polynomial

variable {K : Type} [Field K] {m : ℕ} (M : Mask (Cube m) K) (d : Cube m → K)

theorem feature_embed (b i : Cube m) :
    feature (embed K b) i = if i = b then (1 : K) else 0 := by
  split
  · subst i
    apply Finset.prod_eq_one
    intro j _
    cases h : b j <;> simp [embed, h]
  · rename_i ne
    obtain ⟨j, hj⟩ := Function.ne_iff.mp ne
    apply Finset.prod_eq_zero (Finset.mem_univ j)
    cases hi : i j <;> cases hb : b j <;> simp_all [embed]

theorem evaluate_embed (b : Cube m) : evaluate M d (embed K b) = d b := by
  simp [evaluate, value, dot, feature_embed, row]

private theorem feature_along (p : Fin m → K[X]) (hp : ∀ j, (p j).natDegree ≤ 16)
    (i : Cube m) :
    ∃ f : K[X], f.natDegree ≤ 16 * m ∧
      ∀ x, f.eval x = feature (fun j => (p j).eval x) i := by
  let a := fun j => if i j then p j else 1 - p j
  refine ⟨∏ j, a j, (natDegree_prod_le _ _).trans ?_, ?_⟩
  · calc
      ∑ j, (a j).natDegree ≤ ∑ _j : Fin m, 16 := by
        refine Finset.sum_le_sum fun j _ => ?_
        unfold a
        split
        · exact hp j
        · exact (natDegree_sub_le _ _).trans (max_le (by simp) (hp j))
      _ = 16 * m := by simp [Nat.mul_comm]
  · intro x
    rw [eval_prod]
    apply Finset.prod_congr rfl
    intro j _
    unfold a
    split <;> simp

theorem evaluate_along : AlongCurves m (evaluate M d) := by
  intro p hp
  choose f hf heval using feature_along p hp
  refine ⟨∑ i, f i * (C (d i) * f i + ∑ j, C (row M i j) * f j), ?_, ?_⟩
  · refine natDegree_sum_le_of_forall_le _ _ fun i _ => natDegree_mul_le.trans ?_
    rw [show 32 * m = 16 * m + 16 * m by omega]
    refine Nat.add_le_add (hf i) (natDegree_add_le_of_degree_le
      ((natDegree_C_mul_le _ _).trans (hf i)) ?_)
    exact natDegree_sum_le_of_forall_le _ _ fun j _ => (natDegree_C_mul_le _ _).trans (hf j)
  · intro x
    simp [eval_finsetSum, eval_mul, eval_add, evaluate, value, dot, heval]

end ProtogaLattice.Akita.K30.Fresh.Arithmetic

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.feature_embed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.evaluate_embed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.evaluate_along
