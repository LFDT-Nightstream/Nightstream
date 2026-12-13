import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalJoint

/-! # Only evidence valid for the observed file can advance the history -/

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
open HistoryChainSoundness HistoryCheckpointBytes Delivery

variable (key : KeyInput) (c : Profile) (stage : Stage key) (i : Fin 64) (p : World) (u : Word c.width)
local notation "a" => key.app
local notation "seed" => List.ofFn key.seed
local notation "s" => stateAt key stage p
local notation "row" => result (atFold key stage i) (environment a seed p)
local notation "output" => emitted c key stage i p u

def Collision := Collides (row) (reportBytes (output))

theorem evidence_opens (f : File a seed) (yes : row = some (f,f.witness))
    (same : ¬Collision key c stage i p u) (found : ¬Miss c key stage i p u) :
    ∃ o, output = some (.inl o) ∧ f.Extracted (key.app.relation seed) o := by
  have accepted : (row).isSome = true := by rw [yes]; rfl
  obtain ⟨e,out⟩ := Option.ne_none_iff_exists.mp (show output ≠ none from fun h => found ⟨accepted,h⟩)
  symm at out
  obtain ⟨v,eq,valid⟩ := emitted_valid c key stage i p u e out
  cases Option.some.inj (eq.symm.trans yes)
  cases e with
  | inl o =>
    refine ⟨o,out,?_⟩
    have h := opening_valid f o valid
    cases o <;> exact h
  | inr files =>
    obtain ⟨x,y⟩ := files
    apply False.elim
    apply same
    unfold Collision
    rw [out]
    exact ⟨_,yes,digest_at a seed x y f valid⟩

theorem next_good (prior : Invariant (i.val+1) (s))
    (checked : ¬Mismatch key stage i p)
    (same : ¬Collision key c stage i p u)
    (found : ¬Miss c key stage i p u) :
    Invariant i.val (stateAt key (nextStage key c stage i u) p) := by
  rw [next_value]
  apply update_good key i _ _ prior
  intro f hit eq ok
  have yes := Classical.byContradiction fun h => checked ⟨f,hit,eq,ok,h⟩
  exact evidence_opens key c stage i p u f yes same found

theorem next_claim :
    (stateAt key (nextStage key c stage i u) p).2.1 = (s).2.1 := by
  have h := eq_of_heq (Sigma.mk.inj (next_value key c stage i u p)).2
  exact (congrArg Prod.fst h).trans (update_claim key i _ _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
