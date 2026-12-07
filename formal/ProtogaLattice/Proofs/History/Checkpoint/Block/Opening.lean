import ProtogaLattice.Proofs.History.Checkpoint.Block.Site
import ProtogaLattice.Proofs.History.Checkpoint.Block.Leaf

/-! # Opening evidence from a successful adaptive final-block retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockOpening
open CheckpointBlockChosen
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
open OracleSpec OracleComp RoK.SelectedCheckpoint
open HistoryByteSubmission CheckpointSupport Math Protocols Protocols.IVC
open scoped Matrix

variable (a : Application) (seed : List UInt8)

theorem attempt_match (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p : Completion s.before)
    (one : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (clean : Clean a seed (guardedRun a seed A) p.val)
    (site : (inspect (finalInput a seed r.1 p.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p.val) = .found s)
    (fresh : finalInput a seed r.1 p.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Params.v1Modulus^5) (n : ℕ)
    (xs : Retry.Tape (UnusedWords (key (finalInput a seed r.1 p.val) s.before p) s.before) n)
    (q : World) (t : Submission a seed)
    (hit : attempt p fresh room (report a seed (finalInput a seed r.1 p.val) s.next s.before) n xs = some (q,t)) :
    evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t ∧
      Clean a seed (guardedRun a seed A) q ∧ RoK.Agrees q s.before ∧
      HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed t.1 ∧
      alphaWords (q (finalInput a seed r.1 p.val)) = alphaWords (p.val (finalInput a seed r.1 p.val)) ∧
      CheckpointFinalEntry.decode (finalWords (fileOutput a seed p.val r.1)) ≠
        CheckpointFinalEntry.decode (finalWords (fileOutput a seed q t.1)) := by
  obtain ⟨rep,agree,alpha,diff⟩ :=
    attempt_result p fresh room (report a seed (finalInput a seed r.1 p.val) s.next s.before) n xs q t hit
  obtain ⟨whole,cleanQ,same⟩ := CheckpointBlockSite.report_site a seed A r t s p.val q one clean site agree rep
  have ok := (verified_row a seed p.val A r).1 one
  have blocks := compatible_blocks a seed A p.val q r t s one whole clean cleanQ site agree same
  have oldDepth := CheckpointFileSchedule.accepted_index a seed r.1 ok.2
  have newDepth := CheckpointFileSchedule.accepted_index a seed t.1 ((verified_row a seed q A t).mp whole).2
  have key := matching_checkpoints a seed r.1 t.1 oldDepth newDepth blocks
  refine ⟨whole,cleanQ,agree,key,alpha,?_⟩
  unfold fileOutput
  rw [← same]
  exact Ne.symm diff

theorem attempt_leaf (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p : Completion s.before)
    (one : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (clean : Clean a seed (guardedRun a seed A) p.val)
    (site : (inspect (finalInput a seed r.1 p.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p.val) = .found s)
    (fresh : finalInput a seed r.1 p.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Params.v1Modulus^5) (n : ℕ)
    (xs : Retry.Tape (UnusedWords (key (finalInput a seed r.1 p.val) s.before p) s.before) n)
    (q : World) (t : Submission a seed)
    (hit : attempt p fresh room (report a seed (finalInput a seed r.1 p.val) s.next s.before) n xs = some (q,t)) :
    let l := CheckpointLeaf.read a seed (leafOracle a seed p.val) r
    let v := CheckpointLeaf.read a seed (leafOracle a seed q) t
    let w := interpolate l.1 v.1 l.2 v.2
    let M := (a.lane seed).key.map RqC.toRq
    (Bounded a seed r.1 l ∧ Bounded a seed r.1 v ∧
      M *ᵥ w.1 = (fun i => RqC.toRq (r.1.running.cm i)) ∧ M *ᵥ w.2 = (fun i => RqC.toRq (r.1.fresh.1 i))) ∨
      (r.1.running ≠ t.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest t.1.running) := by
  obtain ⟨whole,_,_,key,_,diff⟩ := attempt_match a seed A r s p one clean site fresh room n xs q t hit
  exact interpolate_pair a seed p.val q A r t one whole key diff

end ProtogaLattice.Exec.IVC.CheckpointBlockOpening
