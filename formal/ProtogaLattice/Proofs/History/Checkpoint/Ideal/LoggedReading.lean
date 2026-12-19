import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedFork

/-! # Determining the original fork data from the forward pair trace -/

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
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)

noncomputable def saveReading (r : CheckpointPairProgram.Reading a seed) : Saved a seed :=
  (r.original.1,r.alternate.1,
    (RqC.toRq (CheckpointFinalEntry.decode (finalWords r.old)),fun j => RqC.toRq (r.original.2 j)),
    (RqC.toRq (CheckpointFinalEntry.decode r.replacement),fun j => RqC.toRq (r.alternate.2 j)))

theorem counted_saved (p : World) (b : Bits slack m) (clean : ¬ escape a seed A p)
    (z : CheckpointFourExperiment.Pair a seed)
    (got : (CheckpointPhysicalPair.counted a seed A slack m b p).1 = some z) :
    saveFork (A := A) ⟨_,counted_fork a seed A slack m p b clean z got⟩ =
      saveReading a seed (CheckpointPairProgram.view a seed p z) := by
  have shared := (counted_fork a seed A slack m p b clean z got).shared
  change HistoryAdaptiveFork.checkpoint a seed z.1.1 = HistoryAdaptiveFork.checkpoint a seed z.2.2.1 at shared
  have rhs := decoded_final a seed z.2.1 z.2.2.1
  rw [← shared] at rhs
  unfold fileOutput at rhs
  rw [CheckpointPairOpening.input_matches a seed A slack m b p z got] at rhs
  simp only [saveFork,critical,decoded_final a seed p,rhs]
  rfl

local notation "O" => observe a seed A slack m
local notation "R" => retained a seed A slack m

theorem kept_reading (i : Sample slack m) (clean : ¬ escape a seed A i.1) :
    (R i).map saveFork = (O i).2.1.map (saveReading a seed) := by
  change _ = ((CheckpointPairProgram.run a seed A slack m i.2).run i.1).map _
  rw [CheckpointPairProgram.value,retained,ite_eq_right clean]
  unfold suppliedPair replayWorld
  cases h : (CheckpointPhysicalPair.counted a seed A slack m i.2 i.1).1 with
  | none => simp [idle]
  | some z =>
    let x : Fork a seed A := ⟨_,counted_fork a seed A slack m i.1 i.2 clean z h⟩
    rw [(attempt_iff A (environment a seed i.1) (environment a seed z.2.1) x).mpr ⟨rfl,rfl⟩]
    exact congrArg some (counted_saved a seed A slack m i.1 i.2 clean z h)

theorem saved_same (i j : Sample slack m) (same : O i = O j) :
    (R i).map saveFork = (R j).map saveFork := by
  have esc : escape a seed A i.1 ↔ escape a seed A j.1 := by
    unfold escape
    rw [checked_log a seed A slack m i j same]
  by_cases dirty : escape a seed A i.1
  · simp [retained,dirty,esc.mp dirty]
  rw [kept_reading a seed A slack m i dirty,same,kept_reading a seed A slack m j (mt esc.mpr dirty)]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
