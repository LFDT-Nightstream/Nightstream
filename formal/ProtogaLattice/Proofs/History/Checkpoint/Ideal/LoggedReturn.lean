import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedReading

/-! # The entire private continuation is invariant under changing unseen public answers -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel
attribute [local irreducible] Good candidate joinForks retained visitKey joinSaved route requestedPair
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "R" => retained a seed A slack m
local notation "O" => observe a seed A slack m

theorem self_saved (x : Option (Fork a seed A)) :
    x.bind (fun r => joinForks r r) = (x.map saveFork).bind (fun r => joinSaved r r) := by
  cases x with
  | none => rfl
  | some f => exact (join_saved f f).symm

theorem cross_saved (x y : Option (Fork a seed A)) :
    x.bind (fun r => y.bind (joinForks r)) =
      (x.map saveFork).bind (fun r => (y.map saveFork).bind (joinSaved r)) := by
  cases x with
  | none => rfl
  | some f =>
    cases y with
    | none => rfl
    | some g => exact (join_saved f g).symm

variable (i j : Sample slack m) (same : observe a seed A slack m i = observe a seed A slack m j)
include same

theorem private_same (key : VisitKey) :
    privateStream a seed A slack m N k key i = privateStream a seed A slack m N k key j := by
  have eq : joinLog a seed A slack m i = joinLog a seed A slack m j := by
    funext v
    unfold joinLog
    rw [cross_saved a seed A,cross_saved a seed A,saved_same a seed A slack m i j same]
  have dec : decideReturn a seed A slack m key i = decideReturn a seed A slack m key j := by
    funext z
    unfold decideReturn select
    rw [eq]
  funext base
  rw [privateStream,privateStream,dec]

theorem logged_return :
    streamReturn a seed A slack m n N k i = streamReturn a seed A slack m n N k j := by
  have search (key : VisitKey) : streamSearch a seed A slack m N k key i (loadKey key) n =
      streamSearch a seed A slack m N k key j (loadKey key) n := by
    induction n with
    | zero => rfl
    | succ t ih =>
      simp only [streamSearch,private_same a seed A slack m N k i j same key,ih]
  unfold streamReturn
  rw [route_preserved a seed A slack m i j same]
  simp only [self_saved a seed A,
    saved_same a seed A slack m i j same,search]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
