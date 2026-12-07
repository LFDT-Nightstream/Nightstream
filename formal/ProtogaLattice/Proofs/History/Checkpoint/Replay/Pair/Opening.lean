import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Program

/-! # Interpolating the predecessor opening from two forward-oracle reports -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairOpening
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock
  CheckpointNestedBlock CheckpointPairProgram CheckpointBlockFamily CheckpointFourExperiment CheckpointPairOracle
open CheckpointPhysicalPair (counted recovered)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint (inspect)
variable (a : Application) (seed : List UInt8)

theorem input_matches (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n)
    (p : World) (pair : CheckpointFourExperiment.Pair a seed)
    (hit : (counted a seed A slack n inner p).1 = some pair) :
    finalInput a seed pair.2.2.1 pair.2.1 = finalInput a seed pair.1.1 p := by
  classical
  unfold counted at hit
  dsimp only at hit
  split at hit
  next => contradiction
  next original _ =>
    split at hit <;> try contradiction
    next s _ =>
      split at hit
      next live =>
        let x := finalInput a seed original.1 p
        let read := report a seed x s.next s.before
        let start : Completion s.before := ⟨p,live.1⟩
        change ((trial start live.2.1 live.2.2 read slack n inner).1.map (fun v => (original,v))) = some pair at hit
        obtain ⟨⟨q,r⟩,got,rfl⟩ := Option.map_eq_some_iff.mp hit
        have yes := (attempt_result start live.2.1 live.2.2 read n (trialTape start live.2.2 slack n inner) q r got).1
        exact ((report_iff a seed x s.next s.before q r).mp yes).2.1
      next => contradiction

noncomputable def opening (reading : Reading a seed) :=
  let row := fun (r : Row a seed) (w : Words) =>
    (RqC.toRq (CheckpointFinalEntry.decode w),fun j => RqC.toRq (r.2 j))
  let l := row reading.original (finalWords reading.old)
  let r := row reading.alternate reading.replacement
  (reading.original.1,asOpening (CheckpointPredecessor.candidate l r))

theorem view_opening (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n)
    (p : World) (pair : CheckpointFourExperiment.Pair a seed)
    (hit : (counted a seed A slack n inner p).1 = some pair) :
    opening a seed (view a seed p pair) = recovered a seed p pair := by
  have same := input_matches a seed A slack n inner p pair hit
  have orig := CheckpointBlockLeaf.leaf_challenge a seed p pair.1
  have retried := CheckpointBlockLeaf.leaf_challenge a seed pair.2.1 pair.2.2
  unfold CheckpointBlockLeaf.fileOutput at orig
  change _ = RqC.toRq (CheckpointFinalEntry.decode (finalWords (pair.2.1 (finalInput a seed pair.2.2.1 pair.2.1)))) at retried
  rw [same] at retried
  unfold opening view recovered
  dsimp only
  rw [←orig,←retried]
  rfl

noncomputable def program (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) :=
  Option.map (opening a seed) <$> CheckpointPairProgram.run a seed A slack n inner

theorem value (p : World) (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) :
    (program a seed A slack n inner).run p = (CheckpointPhysicalPair.run a seed A slack n inner p).1 := by
  rw [program,RoK.OracleComp.run_map,CheckpointPairProgram.value,CheckpointPhysicalPair.run]
  cases hit : (counted a seed A slack n inner p).1 with
  | none => rfl
  | some pair => exact congrArg some (view_opening a seed A slack n inner p pair hit)

theorem trace (F : Block → Block) (A : Producer a seed) (slack n : ℕ) (inner : Retry.Tape (Coin slack) n) :
    (program a seed A slack n inner).trace F = (CheckpointPairProgram.run a seed A slack n inner).trace F :=
  RoK.OracleComp.trace_map ..

end ProtogaLattice.Exec.IVC.CheckpointPairOpening
