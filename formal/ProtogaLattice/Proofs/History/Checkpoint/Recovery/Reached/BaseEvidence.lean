import ProtogaLattice.Proofs.History.Recovery.Base.Driver
import ProtogaLattice.Proofs.History.Recovery.Base.ForkEvidence

/-! # Primitive evidence from the failed base assignment of a reached history -/

namespace ProtogaLattice.Exec.IVC.CheckpointReachedBaseEvidence
open AdaptiveFoldGame CheckpointReachedPair CheckpointHistoryReplay CheckpointBaseDriver LaneCost
  Protocols.IVC InitialHistoryRecord AdaptiveChildStage HistoryChainSoundness
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

theorem residual (setup : KeyInput) (schedule : ℕ → Limits) (cap : ℕ → ℕ)
    (A : CheckpointClearHistory.Producer setup) (bits : Coins schedule) (c : Limits) (L : ℕ) :
    let seed := List.ofFn setup.seed
    let claim := CheckpointClearHistory.original setup A pinned
    let d := depth claim.steps
    let start := CheckpointClearHistory.start setup A
    let coins := tape schedule bits d (by omega)
    let stage := CheckpointCappedHistory.finish setup schedule cap d start coins
    clearAccepts setup.app seed claim →
    ¬CheckpointCappedHistory.occurs setup schedule cap (CheckpointCappedHistory.missed setup) d start coins pinned →
    BaseFailure setup schedule cap A bits →
    ∃ z0 zi ws f, (stateAt setup stage pinned).2.2 = .fold 1 z0 zi ws f ∧
      (RqC.toRq (setup.lane.foldChallenge f) = 0 ∨
        1 ≤ CheckpointDeployedMass.stageMass setup c stage L +
          𝔼 b : c.Tape, if CheckpointBaseForkEvidence.Wins setup.app seed
            (CheckpointBaseForkEvidence.output setup.app seed f z0 zi (CheckpointCappedStage.answer setup c stage L b pinned))
            then (1:ℝ) else 0) := by
  intro seed claim d start coins stage ok opened failed
  obtain ⟨z0,zi,ws,f,pending,_,bad⟩ := failed
  change (stateAt setup stage pinned).2.2 = .fold 1 z0 zi ws f at pending
  refine ⟨z0,zi,ws,f,pending,?_⟩
  by_cases zero : RqC.toRq (setup.lane.foldChallenge f) = 0
  · exact Or.inl zero
  have limit := ClearVerifierDepth.accepted_steps setup.app seed claim ok
  have within : claim.steps ≤ d.val+1 := by dsimp [d,depth]; omega
  have init := HistoryChainSoundness.initial ⟨setup,claim⟩ within ok
  rw [← CheckpointClearHistory.start_value setup A pinned] at init
  have good := (CheckpointBaseCompletion.preserved setup schedule cap d start coins init opened).2
  change (stateAt setup stage pinned).2.2.Good _ _ 1 _ at good
  rw [pending] at good
  obtain ⟨_,_,_,_,accept,hash,_,_,_⟩ := good
  apply Or.inr
  apply CheckpointBaseForkEvidence.replay setup stage c L f z0 zi _ accept hash zero bad
  change (StageProjection.split ((stateAt setup stage pinned).2.1,(stateAt setup stage pinned).2.2)).2 = some f
  rw [pending]
  rfl

end ProtogaLattice.Exec.IVC.CheckpointReachedBaseEvidence
