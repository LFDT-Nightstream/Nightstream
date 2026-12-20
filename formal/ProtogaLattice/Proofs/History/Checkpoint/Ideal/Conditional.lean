import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Accounting

/-! # Conditional loss and work after observing the first checked pair -/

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
  (A : Prover a seed) (H G : Ω → Environment)

noncomputable def onInvalid (f : Statement seed → Openings → ℝ) (i : Ω) : ℝ :=
  match result A (H i) with
  | none => 0
  | some r =>
    let s := statement a seed r.1
    match draw A H G s i with
    | none => 0
    | some x => if Good seed s (candidate x) then 0 else f s (candidate x)

variable [Fintype Ω] [Nonempty Ω] (n : ℕ)

noncomputable def rejection (s : Statement seed) := rejects (acceptsDraw (draw A H G s))

noncomputable def allowance :=
  onInvalid A H G fun s w =>
    (rejection A H G s)^n + hitRate A H s w * calls (rejection A H G s) n

noncomputable def repeats :=
  onInvalid A H G fun s _ => calls (rejection A H G s) n

theorem after_pair (s : Statement seed) (i : Ω) (x : Certificate seed s)
    (h : draw A H G s i = some x) :
    (𝔼 t, lost (draw A H G s) n i t) ≤
      (rejection A H G s)^n + hitRate A H s (candidate x) * calls (rejection A H G s) n := by
  have lo : 0 ≤ rejection A H G s := expect_nonneg fun _ _ => by split <;> norm_num
  have ready : Allowed (draw A H G s) := fun j y ok => allowed A (H j) (G j) s y ok
  refine le_trans (expect_le_expect fun t _ => lost_le _ n i t x h) ?_
  rw [HistoryAdaptiveFork.ChosenFile.Retry.failure]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_right
    ((repeat_le _ ready _).trans (charged A H G s _)) (calls_nonneg lo n))

theorem conditional_loss (i : Ω) :
    (𝔼 t, failure A H G n i t) ≤ unpaired A H G i + aliasLoss A H G i + allowance A H G n i := by
  cases h : result A (H i) with
  | none =>
    have pos : 0 ≤ aliasLoss A H G i := by unfold aliasLoss indicator; split <;> norm_num
    simpa [failure,unpaired,h,indicator,allowance,onInvalid] using pos
  | some r =>
    let s := statement a seed r.1
    refine le_trans (expect_le_expect fun t _ => selected_loss A H G n i t r h) ?_
    rw [expect_add_distrib,Fintype.expect_const]
    refine add_le_add le_rfl ?_
    simp only [allowance,onInvalid,h]
    cases y : draw A H G s i with
    | none => simp [lost,acceptsDraw,y,s]
    | some x =>
      by_cases good : Good seed s (candidate x)
      · simp [lost,Checkpoint.run,y,good,s]
      · simpa only [s,y,good,ite_false] using after_pair A H G n s i x y

theorem conditional_cost (charge : Ω → ℕ) (i : Ω) :
    (𝔼 t, (total A H G n charge i t:ℝ)) =
      charge i + (𝔼 j, (charge j:ℝ)) * repeats A H G n i := by
  simp only [total,Nat.cast_add,expect_add_distrib,Fintype.expect_const,run,repeats,onInvalid]
  cases h : result A (H i) with
  | none => simp [prefix_zero]
  | some r =>
    cases y : draw A H G (statement a seed r.1) i with
    | none => simp [extract,Checkpoint.run,y,prefix_zero]
    | some x =>
      by_cases good : Good seed (statement a seed r.1) (candidate x)
      · simp [extract,Checkpoint.run,y,good,prefix_zero]
      · simp [extract,Checkpoint.run,y,good,search_cost,rejection]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
