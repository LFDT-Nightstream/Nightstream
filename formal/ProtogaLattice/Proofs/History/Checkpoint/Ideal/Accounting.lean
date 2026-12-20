import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Distribution

/-! # Charging only the trials reached by the outer search -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

open HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype
open scoped BigOperators
attribute [local irreducible] Hit fails Good candidate trial result attempt BadRead

variable {a : Application} {seed : List UInt8} {Ω : Type}
  (A : Prover a seed) (H G : Ω → Environment) (n : ℕ) (charge : Ω → ℕ)

noncomputable def total (i : Ω) (t : Tape Ω n) :=
  charge i + prefixCost charge n t (run A H G n i t).2

variable [Fintype Ω]

theorem by_statement (i : Ω) (t : Tape Ω n) :
    (total A H G n charge i t:ℝ) ≤ charge i +
      ∑ s ∈ active A H, (prefixCost charge n t (extract A H G s n i t).2:ℝ) := by
  rw [total,Nat.cast_add]
  apply add_le_add le_rfl
  have pos (s : Statement seed) (_ : s ∈ active A H) :
      0 ≤ (prefixCost charge n t (extract A H G s n i t).2:ℝ) := by positivity
  unfold run
  cases h : result A (H i) with
  | none =>
    simp only [prefix_zero,Nat.cast_zero]
    exact sum_nonneg pos
  | some r => exact single_le_sum pos (reaches A H i r h)

variable [Nonempty Ω]

theorem expected :
    (𝔼 i, 𝔼 t, (total A H G n charge i t:ℝ)) ≤ ((active A H).card + 1:ℝ) * (𝔼 i, (charge i:ℝ)) := by
  refine le_trans (expect_le_expect fun i _ => expect_le_expect fun t _ =>
    by_statement A H G n charge i t) ?_
  simp only [expect_add_distrib,Fintype.expect_const,expect_sum_comm]
  have bound (s : Statement seed) (_ : s ∈ active A H) :=
    outer_cost charge (draw A H G s) n
  refine le_trans (add_le_add le_rfl (sum_le_sum bound)) ?_
  rw [sum_const,nsmul_eq_mul,add_mul,one_mul,add_comm]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
