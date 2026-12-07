import ProtogaLattice.Proofs.History.Checkpoint.Replay.Eight.Rows
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Sigma.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Four.Experiment

/-! # The sigma comparison for two runs of the adaptive four-leaf extractor -/

namespace ProtogaLattice.Exec.IVC.CheckpointEightRows
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointFinalBlock
  CheckpointBlockExposure CheckpointBlockMatch CheckpointBlockChosen CheckpointBlockVisit CheckpointBlockLeaf
  CheckpointAlphaBlock CheckpointNestedBlock CheckpointFourOpening CheckpointPredecessor CheckpointJointSum
  CheckpointRoundCausal CheckpointSupport OracleComp OracleSpec RoK.SelectedCheckpoint
open CheckpointSigmaBlock (rawInput)
variable (a : Application) (seed : List UInt8)

theorem two_original_runs (A : Producer a seed) (p : Bool → World) (slack n m : ℕ)
    (inner : Bool → Retry.Tape (Coin slack) n) (outer : Bool → Retry.Tape (Coin slack) m)
    (r : Bool → Row a seed) (u : Bool → World) (t : Bool → Row a seed) (w : Bool → World)
    (g : Bool → Row a seed) (v : Bool → World) (z : Bool → Row a seed)
    (hit : ∀ b, CheckpointFourExperiment.run a seed A slack n m (inner b) (outer b) (p b)
      = some ((r b,u b,t b),w b,(g b,v b,z b)))
    (s : Site Block (Option (Submission a seed)))
    (site : (inspect (rawInput a seed (r false).1 (p false)) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer (p false)) = .found s)
    (agree : RoK.Agrees (p true) s.before)
    (same : rawInput a seed (r false).1 (p false) = rawInput a seed (r true).1 (p true))
    (sep : CheckpointFinalEntry.decode (alphaWords (p false (rawInput a seed (r false).1 (p false)))) ≠
      CheckpointFinalEntry.decode (alphaWords (p true (rawInput a seed (r false).1 (p false))))) :
    let P := fun b => ![p b,u b,(w b).trans exchange.symm,v b]
    let rows := fun b => ![r b,t b,g b,z b]
    let O := fun b => leafOracle a seed (p b)
    let uv := fun b => candidate (CheckpointLeaf.read a seed (O b) (r b)) (CheckpointLeaf.read a seed (leafOracle a seed (u b)) (t b))
    Break a seed P rows ∨
      (∀ bit : Bool, witnessRow a seed (O false) (r false).1 (if bit then (uv false).2 else (uv false).1) bit = 0 ∧
        witnessRow a seed (O true) (r true).1 (if bit then (uv true).2 else (uv true).1) bit = 0) ∧
      ((r false).1.proof.F 0).toRq = 0 ∧ ((r true).1.proof.F 0).toRq = 0 := by
  intro P rows O uv
  have ev b := CheckpointFourExperiment.original_evidence a seed A slack n m (inner b) (outer b) (p b)
    (r b) (t b) (g b) (z b) (u b) (w b) (v b) (hit b)
  have key := CheckpointSigmaBlock.compatible_sigma a seed A (p false) (p true) (r false) (r true) s
    ((ev false).2.2.1 0) ((ev true).2.2.1 0) (ev false).1 (ev true).1 site agree same
  have early := CheckpointSigmaBlock.physical_prior a seed A (p false) (p true) (r false) (r true) s
    ((ev false).2.2.1 0) ((ev true).2.2.1 0) (ev false).1 (ev true).1 site agree same
  apply collapse a seed P rows A (fun b => (ev b).2.2.1) (fun b => (ev b).2.1) _ (fun _ => early) _
    (fun b => (ev b).2.2.2.2)
  · intro b i
    exact ((ev b).2.2.2.1 i).trans (by cases b <;> first | rfl | exact key.symm)
  · have decode b := (CheckpointSigmaBlock.file_challenges a seed (r b).1 (p b)).1
    exact fun equality => sep ((decode false).symm.trans (equality.trans ((decode true).trans (by rw [same]))))
end ProtogaLattice.Exec.IVC.CheckpointEightRows
