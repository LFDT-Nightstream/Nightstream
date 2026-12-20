import ProtogaLattice.Proofs.History.Checkpoint.Honest.Calls
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Permutation
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # Acceptance of a responsive fold for every public permutation -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointBlockWork CheckpointBlockExposure CheckpointPermutation CheckpointVerifierBudget
  HistoryAddressResume HistoryChallengeSchedule OracleComp
open CheckpointBlockChosen (World Producer)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8)
local notation "X" => a.lane seed
local notation "Q" => Params.v1Modulus
variable (ps : (a.lane seed).ProverState)
open HistoryCheckpointBytes InteractiveGame.Checkpoint.Ideal.Byte Math
open OracleSpec
local notation "Ch" => Params.nega64ChallengeSet
local notation "A" => producer a seed ps
local notation "H₀" => LaneIVC.xof X
local notation "st" => foldInput a seed ps

theorem output (p : World) :
    evalWithAnswerFn (CheckpointPermutation.answers p) (simulateQ (lower a seed) A) =
      some (response a seed ps (Duplex.oracle ⟨p⟩ (tag a seed))) := by
  let H := Duplex.oracle ⟨p⟩ (tag a seed)
  rw [(mixed a seed p A).1,producer,evalWithAnswerFn_map,evalWithAnswerFn_simulateQ]
  exact congrArg some (issue_agrees a seed ps H).1

theorem pack_input (z : Draw a seed) : fileStatement a seed (pack a seed ps z).1 = st := by
  unfold fileStatement pack foldInput
  dsimp only

variable (z : Fin (a.lane seed).zw → Fin Q) (i : ℕ)
  (honest : LaneIVC.Honest Ch z i ps) (pos : 1 ≤ i) (cap : i ≤ 64)
include honest pos cap

set_option maxHeartbeats 1200000 in
theorem accepted (H : Transcript → ℕ → List UInt8) :
    let r := response a seed ps H
    checkedUnder a seed (LaneReplyFork.withOracle H₀ H) r.1 r.2 := by
  have member : ∀ y ∈ negaChallenges Q 64 2, y ∈ (Ch).C := by
    rw [Params.nega64ChallengeSet_C]
    exact fun _ h => h
  have lim : ps.run.index < (X).L := by
    change ps.run.index < 64
    rw [honest.index]
    omega
  let Y := LaneReplyFork.withOracle H₀ H
  let key := Duplex.bytesOfElems (List.ofFn (X).scheme.key)
  obtain ⟨hv,hr,_⟩ := laneHonestStep_complete (by decide : Q ≤ 2^64) (by decide : 5 ≤ Q)
    (le_refl 64) (by decide : 1 ≤ 2) Ch member Y (X).dk.cs (X).lay (X).idx (X).bits
    (X).key key (X).L ps.run ps.fresh.2 ps.w
    ((laneDecide_iff _ _ _ _ _ _ _ _).mp honest.acc) honest.norm honest.sat lim
  let step := laneHonestStep Y (X).dk.cs 2 (X).lay (X).idx (X).bits (X).key key ps.run ps.fresh.2 ps.w
  have bound : (i-1) * ((Ch).T * ((X).b-1)) + (Ch).T * (2-1) ≤ v1LaneGamma (ps.run.index+1) := by
    rw [honest.index,Nat.sub_add_cancel pos,Params.nega64ChallengeSet_T]
    have ge := v1LaneGamma_ge a.room seed a.block a.spans i cap
    change i * 128 * (2-1) ≤ v1LaneGamma i at ge
    change (i-1)*(128*(2-1))+128*(2-1) ≤ _
    omega
  refine ⟨(step.2.2.acc,step.2.2.index),?_,?_⟩
  · dsimp only [response]
    rw [pack_input]
    exact hv
  · exact (laneDecide_iff _ _ _ _ _ _ _ _).mpr (hr.mono bound)

theorem result_eq (p : World) :
    result A (environment a seed p) = some (response a seed ps (Duplex.oracle ⟨p⟩ (tag a seed))) := by
  rw [original_result]
  exact (verified_row a seed p A _).mpr
    ⟨output a seed ps p,accepted a seed ps z i honest pos cap _⟩

end ProtogaLattice.Exec.IVC.HistoryHonest
