import ProtogaLattice.Proofs.History.Checkpoint.Limits.Path
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.HistoryReplay

/-! # Iterating bounded updates through a reached sequence of folds -/

namespace ProtogaLattice.Exec.IVC.CheckpointLimitedHistory
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointReachedPair CheckpointBlockWork
  CheckpointHistoryReplay CheckpointLimitedPath HistoryChainSoundness InitialHistoryRecord
  AdaptiveChildStage LaneCost Protocols.IVC CheckpointPermutation CheckpointBlockChosen
attribute [local instance] Circuit.fact_nonSquare_v1

variable (setup : KeyInput) (schedule : ℕ → Limits)
local notation "seed" => List.ofFn setup.seed

def finishBound : ℕ → ℕ → ℕ
  | 0,S => S
  | d+1,S => finishBound d (nextBound setup S (schedule d).inner)

noncomputable def finish : (d : ℕ) → Stage setup → ℕ → Tapes schedule d → Stage setup
  | 0,stage,_,_ => stage
  | d+1,stage,S,(bits,rest) =>
    finish d (next setup stage S (schedule d).slack (schedule d).inner bits) (nextBound setup S (schedule d).inner) rest

theorem finish_budget (d : ℕ) (stage : Stage setup) (S : ℕ) (coins : Tapes schedule d)
    (budget : MixedBound stage S) :
    MixedBound (finish setup schedule d stage S coins) (finishBound setup schedule d S) := by
  induction d generalizing stage S with
  | zero => exact budget
  | succ d ih =>
    obtain ⟨bits,rest⟩ := coins
    exact ih _ _ rest (next_budget setup stage S (schedule d).slack (schedule d).inner bits budget)

noncomputable def occurs (event : Event setup) :
    (d : ℕ) → Stage setup → ℕ → Tapes schedule d → World → Prop
  | 0,_,_,_,_ => False
  | d+1,stage,S,(bits,rest),p =>
    event (schedule d) stage bits p ∨ occurs event d
      (next setup stage S (schedule d).slack (schedule d).inner bits) (nextBound setup S (schedule d).inner) rest p

theorem terminal (d : ℕ) (stage : Stage setup) (S : ℕ) (coins : Tapes schedule d) (p : World)
    (budget : MixedBound stage S)
    (start : Invariant d (stateAt setup stage p))
    (checked : ¬occurs setup schedule (rejected setup) d stage S coins p)
    (recovered : ¬occurs setup schedule (missed setup) d stage S coins p) :
    let final := stateAt setup (finish setup schedule d stage S coins) p
    ∃ result, final.2.2 = .done result ∧ Reached setup.app seed final.2.1 (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation seed) final.2.1 := by
  induction d generalizing stage S with
  | zero =>
    exact CheckpointHistoryReplay.terminal setup schedule 0 stage coins p start (fun h => h) (fun h => h)
  | succ d ih =>
    obtain ⟨bits,rest⟩ := coins
    have opened := step_opens setup (schedule d) stage bits p (d+1) start
      (fun h => checked (Or.inl h)) (fun h => recovered (Or.inl h))
    apply ih _ _ rest (next_budget setup stage S (schedule d).slack (schedule d).inner bits budget) _
      (fun h => checked (Or.inr h)) (fun h => recovered (Or.inr h))
    rw [next_value _ _ _ _ _ _ budget]
    exact HistoryChainSoundness.next start opened

end ProtogaLattice.Exec.IVC.CheckpointLimitedHistory
