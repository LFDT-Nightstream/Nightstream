import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalReference
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.Fresh
import ProtogaLattice.Proofs.History.Checkpoint.Tree.FixedRow

/-! # Equal responses force an invalid zero fresh opening -/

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
open Protocols

noncomputable def flat (W : HistoryAdaptiveFork.RingVector) : Openings :=
  Fin.cons W (fun _ => 0)

theorem equal_candidate {seed : List UInt8} {s : Statement seed} (b : Certificate seed s)
    (W : HistoryAdaptiveFork.RingVector)
    (left : response b (fun _ => b.c.val) = W) (right : response b (fun _ => b.d.val) = W) :
    candidate b = flat W := by
  let u : Fin 1 → Math.NegaQ Q 64 := fun _ => b.c.val
  let v : Fin 1 → Math.NegaQ Q 64 := fun _ => b.d.val
  change response b u = W at left
  change response b v = W at right
  have fresh : rewindOpening (response b) u v = fun _ => 0 := by
    funext j
    have upd : Function.update u j (v j) = v := by
      funext k
      rw [Subsingleton.elim k j,Function.update_self]
    rw [rewindOpening,upd,left,right,sub_self,smul_zero]
  change rewindExtract (response b) u v = flat W
  simp only [rewindExtract,fresh,left,smul_zero,sum_const_zero,sub_zero,flat]

variable {a : Application} {seed : List UInt8} {A : Producer a seed}
variable (x : Fork a seed A)

theorem repeated_candidate (same : x.val.second = x.val.first) (clean : ¬DigestCollision x) :
    candidate (certificate x clean) = flat (fun j => RqC.toRq (x.val.first.2 j)) := by
  obtain ⟨l,r⟩ := Byte.endpoints x clean
  rw [same] at r
  exact equal_candidate _ _ l r

theorem repeated_invalid (same : x.val.second = x.val.first) (clean : ¬DigestCollision x) :
    ¬Good seed (Byte.input x) (candidate (certificate x clean)) := by
  rw [repeated_candidate x same clean]
  intro valid
  apply CheckpointZeroFresh.invalid a seed x.val.first.1 (fun j => RqC.toRq (x.val.first.2 j))
  simp only [CheckpointPairValidity.Valid,toRqLin_laneToLinC]
  exact valid

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
