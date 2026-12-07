import ProtogaLattice.Proofs.Transcript.FiatShamir.Permutation
import ProtogaLattice.Proofs.History.Checkpoint.Limits.History

/-! # Replay of the accepted v1 verifier at its deployed Poseidon2 permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointDeployedWorld
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes CheckpointBlockLeaf
  CheckpointHistoryReplay LaneCost CheckpointReachedPair
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable abbrev world := Poseidon2.Pinned.permutation

theorem oracle (a : Application) (seed : List UInt8) :
    leafOracle a seed world = (a.lane seed).xof.toFS.oracle := by
  let X := a.lane seed
  exact (laneHash_oracle (q := Params.v1Modulus) (r := 2) X.sponge X.params 64 17 6 19
    (mergedKh X.b X.dk.cs.degree) 4 3 1 X.dk.cs.w).symm

theorem checked (a : Application) (seed : List UInt8) (f : File a seed)
    (ok : f.Accepted (a.lane seed).scheme (a.relation seed)) :
    checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof (leafOracle a seed world)) f f.witness := by
  rw [oracle]
  exact (HistoryJointOracle.checked_row a seed (a.lane seed).xof.toFS.oracle (f,f.witness)).1
    (CheckpointPending.check_deployed a seed f ok)

theorem no_rejected (setup : KeyInput) (schedule : ℕ → Limits) (d : ℕ) (stage : Stage setup)
    (bits : Tapes schedule d) : ¬occurs setup schedule (rejected setup) d stage bits world := by
  induction d generalizing stage with
  | zero => exact id
  | succ d ih =>
    obtain ⟨coins,rest⟩ := bits
    rintro (⟨f,_,accept,fail⟩ | tail)
    · exact fail (checked setup.app (List.ofFn setup.seed) f accept)
    · exact ih _ rest tail

theorem limited_no_rejected (setup : KeyInput) (schedule : ℕ → Limits) (d : ℕ) (stage : Stage setup)
    (S : ℕ) (bits : Tapes schedule d) :
    ¬CheckpointLimitedHistory.occurs setup schedule (rejected setup) d stage S bits world := by
  induction d generalizing stage S with
  | zero => exact id
  | succ d ih =>
    obtain ⟨coins,rest⟩ := bits
    rintro (⟨f,_,accept,fail⟩ | tail)
    · exact fail (checked setup.app (List.ofFn setup.seed) f accept)
    · exact ih _ _ rest tail

open HistoryChainSoundness InitialHistoryRecord AdaptiveChildStage CheckpointBlockWork Protocols.IVC in
theorem terminal (setup : KeyInput) (schedule : ℕ → Limits) (d : ℕ) (stage : Stage setup) (S : ℕ)
    (coins : Tapes schedule d) (budget : MixedBound stage S) (start : Invariant d (stateAt setup stage world))
    (recovered : ¬CheckpointLimitedHistory.occurs setup schedule (missed setup) d stage S coins world) :
    let final := stateAt setup (CheckpointLimitedHistory.finish setup schedule d stage S coins) world
    ∃ result, final.2.2 = .done result ∧ Reached setup.app (List.ofFn setup.seed) final.2.1 (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) final.2.1 :=
  CheckpointLimitedHistory.terminal setup schedule d stage S coins world budget start
    (limited_no_rejected setup schedule d stage S coins) recovered

end ProtogaLattice.Exec.IVC.CheckpointDeployedWorld
