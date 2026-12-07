import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.Path
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.Budget
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Fuel

/-! # A bounded forward-oracle update at the next pending fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointLimitedPath
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockWork CheckpointReachedPair
  CheckpointReachedPath CheckpointVerifierBudget CheckpointPermutation CheckpointBlockChosen
  CheckpointNestedBlock AdaptiveChildStage LaneCost

variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed

def checkedBudget (S : ℕ) := S + 35 * rowCost setup.app seed

def nextBound (S n : ℕ) := S + CheckpointPairFuel.limit (checkedBudget setup S) n

noncomputable def next (stage : Stage setup) (S slack n : ℕ) (bits : Retry.Tape (Coin slack) n) : Stage setup :=
  step setup stage (CheckpointPairFuel.program setup.app seed (submit setup stage) (checkedBudget setup S) slack n bits)

theorem next_value (stage : Stage setup) (S slack n : ℕ) (bits : Retry.Tape (Coin slack) n)
    (budget : MixedBound stage S) (p : World) :
    stateAt setup (next setup stage S slack n bits) p =
      advance (stateAt setup stage p,CheckpointReachedPair.answer setup stage slack n bits p) := by
  rw [next,step_value,CheckpointPairFuel.value]
  · rfl
  · exact CheckpointReachedBudget.checked setup stage S budget

theorem next_budget (stage : Stage setup) (S slack n : ℕ) (bits : Retry.Tape (Coin slack) n)
    (budget : MixedBound stage S) :
    MixedBound (next setup stage S slack n bits) (nextBound setup S n) := by
  unfold next step nextBound
  apply appendBudget budget
  intro record
  apply (mapBudget _ _ _).mpr
  exact CheckpointPairFuel.mixed_bound setup.app seed (submit setup stage) (checkedBudget setup S) slack n bits

end ProtogaLattice.Exec.IVC.CheckpointLimitedPath
