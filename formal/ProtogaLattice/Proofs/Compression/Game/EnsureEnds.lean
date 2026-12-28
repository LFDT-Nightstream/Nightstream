import ProtogaLattice.Proofs.Compression.Game.Completeness

/-!
# What an accepted game says of the prover's messages

`CanEnsure.prob_one` turns a prover that can ensure an end into probability 1 under the
strategy `ensuring`. This file has the converse, and reads an end of the game off such a
prover.

* `canEnsure_of_prob_one`: **a game that `ensuring P` wins with probability 1 is one in which
  the prover can ensure `P`.**
* `CanEnsure.exists_end`: a prover that can ensure `P` reaches an end with `P`, and that end
  has every property of all ends.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators

variable {α : Type}

/-- **A game that `ensuring P` wins with probability 1 is one in which the prover can ensure
`P`**: at every draw every coin keeps probability 1, and at every receive the strategy's
message does. -/
theorem canEnsure_of_prob_one {g : Game α} {P : α → Prop} (sure : prob (ensuring P) g P = 1) :
    CanEnsure g P := by
  classical
  induction g with
  | pure a =>
    simp only [prob, ite_eq_left_iff, zero_ne_one, imp_false, not_not] at sure
    exact sure
  | draw C bad next ih =>
    intro c
    refine ih c ?_
    have gaps : 𝔼 x, (1 - prob (ensuring P) (next x) P) = 0 := by
      rw [Finset.expect_sub_distrib, Finset.expect_const Finset.univ_nonempty]
      exact sub_eq_zero.mpr sure.symm
    have each := (Finset.expect_eq_zero_iff_of_nonneg fun x _ =>
      sub_nonneg.mpr (prob_le_one _ _ _)).mp gaps c (Finset.mem_univ c)
    exact (sub_eq_zero.mp each).symm
  | recv M next ih => exact ⟨_, ih _ sure⟩

/-- **A prover that can ensure `P` reaches an end with `P`**, and that end has every property
`Q` of all ends of the game. -/
theorem CanEnsure.exists_end {g : Game α} {P Q : α → Prop} (ensure : CanEnsure g P)
    (ends : g.Ends Q) : ∃ a, P a ∧ Q a := by
  induction g with
  | pure a => exact ⟨a, ensure, ends⟩
  | draw C bad next ih =>
    rename_i _ nonempty
    exact ih (Classical.choice nonempty) (ensure _) (ends _)
  | recv M next ih =>
    obtain ⟨m, ensured⟩ := ensure
    exact ih m ensured (ends m)

end ProtogaLattice.Compression.Game
