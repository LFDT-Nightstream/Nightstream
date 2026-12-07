import ProtogaLattice.Proofs.Compression.Lib.SumCheck

/-! # Sum-check rounds with a known equality factor
-/

namespace ProtogaLattice.Compression.Lib

open Polynomial

variable {K : Type} [Field K]

/-- A sum-check message in which the verifier knows the current coordinate's equality factor.
The coefficients of `tail` start one degree above the quotient's constant `q₀`.
See [Dao and Thaler, p. 3](https://eprint.iacr.org/2024/1210.pdf#page=3). -/
noncomputable def factoredRound (α q₀ : K) (tail : K[X]) : K[X] :=
  (C (1 - α) + C (2 * α - 1) * X) * (C q₀ + X * tail)

theorem factoredRound_sum (α q₀ : K) (tail : K[X]) :
    (factoredRound α q₀ tail).eval 0 + (factoredRound α q₀ tail).eval 1 =
      q₀ + α * tail.eval 1 := by
  simp [factoredRound]
  ring

theorem factoredRound_restore (α q₀ claim : K) (tail : K[X])
    (h : (factoredRound α q₀ tail).eval 0 + (factoredRound α q₀ tail).eval 1 = claim) :
    factoredRound α (claim - α * tail.eval 1) tail = factoredRound α q₀ tail := by
  rw [factoredRound_sum] at h
  rw [← h, add_sub_cancel_right]

theorem factoredRound_injective (α q r : K) (t u : K[X])
    (h : factoredRound α q t = factoredRound α r u) : q = r ∧ t = u := by
  have nonzero : C (1 - α) + C (2 * α - 1) * X ≠ (0 : K[X]) := by
    intro zero
    have e := congrArg (fun p : K[X] => p.eval 0 + p.eval 1) zero
    simp only [eval_add, eval_C, eval_mul, eval_X, mul_zero, add_zero, mul_one, eval_zero] at e
    have : (1 : K) = 0 := by linear_combination e
    exact one_ne_zero this
  have quot := mul_left_cancel₀ nonzero h
  have eqc := congrArg (fun p : K[X] => p.eval 0) quot
  simp at eqc
  refine ⟨eqc, ?_⟩
  rw [eqc] at quot
  exact mul_left_cancel₀ X_ne_zero (add_left_cancel quot)

theorem factoredRound_degree {d : ℕ} (α q₀ : K) (tail : Fin d → K) :
    (factoredRound α q₀ (coeffPoly tail)).natDegree ≤ d + 1 := by
  unfold factoredRound
  rw [Nat.add_comm d 1]
  refine (natDegree_mul_le ..).trans (add_le_add ?_ ?_)
  · refine (natDegree_add_le ..).trans (max_le ?_ ?_)
    · simp
    · exact (natDegree_C_mul_le ..).trans (by simp)
  · refine (natDegree_add_le ..).trans (max_le ?_ ?_)
    · simp
    · cases d with
      | zero => simp [coeffPoly]
      | succ n =>
        exact (natDegree_mul_le ..).trans (by
          rw [natDegree_X]
          have h := coeffPoly_natDegree tail
          omega)

end ProtogaLattice.Compression.Lib
