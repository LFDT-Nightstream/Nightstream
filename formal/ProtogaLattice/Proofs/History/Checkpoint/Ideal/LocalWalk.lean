import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalUpdate

/-! # Observation budgets and fresh tapes along the reverse walk -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost
open CheckpointFullOutput
open CheckpointPairFuel (limit)
variable (key : KeyInput) (c : Profile) (start : Stage key) (t : Tapes c.width)

noncomputable def drive : ℕ → Stage key
  | 0 => start
  | d+1 => nextStage key c (drive d) (index d) (t (index d))

local notation "run" => drive key c start t

noncomputable def stages (i : Fin 64) := run (63-i.val)

open CheckpointReplayCache (initialCalls)

theorem drive_prefix (d e : ℕ) (le : d ≤ e) (p : World) :
    (initialCalls key (run d)).trace p <+: (initialCalls key (run e)).trace p := by
  induction le with
  | refl => exact List.prefix_refl _
  | step _ ih =>
    rw [drive]
    exact ih.trans (next_prefix key c _ _ _ p)

theorem drive_nested : Extends key (stages key c start t) := by
  intro i
  exact drive_prefix key c start t (63-i.val) 63 (by omega)

theorem drive_unused (i : Fin 64) (u : Word c.width) (d : ℕ) (early : d ≤ 63-i.val) :
    drive key c start (Function.update t i u) d = run d := by
  induction d with
  | zero => rfl
  | succ d ih =>
    have ne : index d ≠ i := by
      intro eq
      have h := congrArg Fin.val eq
      simp only [index] at h
      omega
    rw [drive,drive,ih (by omega),Function.update_of_ne ne]

theorem drive_fresh : Fresh key c.width (stages key c start) :=
  fun t i u => drive_unused key c start t i u _ le_rfl

theorem drive_budget (S : ℕ) (budget : MixedBound start S) (d : ℕ) :
    MixedBound (run d) (S + d*1989) := by
  induction d with
  | zero => simpa only [drive,Nat.zero_mul,Nat.add_zero] using budget
  | succ d ih =>
    rw [drive,Nat.succ_mul,← Nat.add_assoc]
    exact next_budget key c _ _ _ _ ih

theorem stages_budget (S : ℕ) (budget : MixedBound start S) (fits : S + 63*1989 ≤ 978961)
    (i : Fin 64) : MixedBound (stages key c start t i) 978961 :=
  monoBudget _ (drive_budget key c start t S budget (63-i.val))
    ((Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.sub_le _ _)) _).trans fits)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
