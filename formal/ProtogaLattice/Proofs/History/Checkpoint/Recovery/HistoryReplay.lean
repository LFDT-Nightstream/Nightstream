import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.Path
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Outcome

/-! # Replaying the original two-report extractor through a reached sequence of folds -/

namespace ProtogaLattice.Exec.IVC.CheckpointHistoryReplay
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockExposure CheckpointBlockWork
  CheckpointPermutation CheckpointNestedBlock CheckpointReachedPair CheckpointReachedPath
  HistoryChainSoundness HistoryCheckpointBytes CheckpointBlockLeaf InitialHistoryRecord
  AdaptiveChildStage LaneCost Protocols.IVC OracleComp OracleSpec Finset Fintype
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

structure Limits where
  inner : ℕ
  alpha : ℕ
  sigma : ℕ
  lambda : ℕ
  rounds : ℕ
  initial : ℕ
  slack : ℕ

abbrev Limits.Tape (c : Limits) := Retry.Tape (Coin c.slack) c.inner

def Tapes (schedule : ℕ → Limits) : ℕ → Type
  | 0 => Unit
  | d+1 => (schedule d).Tape × Tapes schedule d

instance tapeFinite (schedule : ℕ → Limits) : (d : ℕ) → Fintype (Tapes schedule d)
  | 0 => inferInstanceAs (Fintype Unit)
  | d+1 => let := tapeFinite schedule d; inferInstanceAs (Fintype ((schedule d).Tape × Tapes schedule d))

instance tapeInhabited (schedule : ℕ → Limits) : (d : ℕ) → Nonempty (Tapes schedule d)
  | 0 => ⟨()⟩
  | d+1 => let := tapeInhabited schedule d; inferInstanceAs (Nonempty ((schedule d).Tape × Tapes schedule d))

variable (setup : KeyInput) (schedule : ℕ → Limits)
local notation "seed" => List.ofFn setup.seed

noncomputable def finish : (d : ℕ) → Stage setup → Tapes schedule d → Stage setup
  | 0, stage, _ => stage
  | d+1, stage, (bits,rest) =>
    finish d (CheckpointReachedPath.next setup stage (schedule d).slack (schedule d).inner bits) rest

def Event := (c : Limits) → Stage setup → c.Tape → World → Prop

noncomputable def occurs (event : Event setup) : (d : ℕ) → Stage setup → Tapes schedule d → World → Prop
  | 0, _, _, _ => False
  | d+1, stage, (bits,rest), p =>
    event (schedule d) stage bits p ∨ occurs event d
      (CheckpointReachedPath.next setup stage (schedule d).slack (schedule d).inner bits) rest p

def missed : Event setup := fun c stage bits p => Miss setup stage c.slack c.inner bits p

def rejected : Event setup := fun _ stage _ p =>
  ∃ f, (StageProjection.split (stateAt setup stage p).2).2 = some f ∧
    f.Accepted setup.lane.scheme (setup.app.relation seed) ∧
    ¬checkedUnder setup.app seed (LaneReplyFork.withOracle setup.lane.xof (leafOracle setup.app seed p)) f f.witness

theorem step_opens (c : Limits) (stage : Stage setup) (bits : c.Tape) (p : World) (d : ℕ)
    (inv : Invariant d (stateAt setup stage p))
    (verified : ¬rejected setup c stage bits p) (found : ¬missed setup c stage bits p) :
    Opens (stateAt setup stage p) (CheckpointReachedPair.answer setup stage c.slack c.inner bits p) := by
  by_contra notOpen
  obtain ⟨f,pending,ok,bad⟩ := HistoryOpeningChain.miss_of_invariant inv _ notOpen
  have physical := Classical.not_not.mp (fun failed => verified ⟨f,pending,ok,failed⟩)
  exact found ⟨f,pending,physical,bad⟩

theorem terminal (d : ℕ) (stage : Stage setup) (coins : Tapes schedule d) (p : World)
    (start : Invariant d (stateAt setup stage p))
    (checked : ¬occurs setup schedule (rejected setup) d stage coins p)
    (recovered : ¬occurs setup schedule (missed setup) d stage coins p) :
    let final := stateAt setup (finish setup schedule d stage coins) p
    ∃ result, final.2.2 = .done result ∧ Reached setup.app seed final.2.1 (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation seed) final.2.1 := by
  induction d generalizing stage with
  | zero =>
    dsimp only [finish]
    obtain ⟨reached,good⟩ := start
    cases last : (stateAt setup stage p).2.2 with
    | done result =>
      rw [last] at reached good
      exact ⟨result,rfl,reached,good⟩
    | fold i z0 zi ws f =>
      rw [last] at good
      exact (Nat.not_succ_le_zero 0 (good.1.trans good.2.1)).elim
  | succ d ih =>
    obtain ⟨bits,rest⟩ := coins
    have opened := step_opens setup (schedule d) stage bits p (d+1) start
      (fun h => checked (Or.inl h)) (fun h => recovered (Or.inl h))
    apply ih _ rest _ (fun h => checked (Or.inr h)) (fun h => recovered (Or.inr h))
    rw [next_value]
    exact HistoryChainSoundness.next start opened

end ProtogaLattice.Exec.IVC.CheckpointHistoryReplay
