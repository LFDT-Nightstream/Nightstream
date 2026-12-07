import ProtogaLattice.Proofs.History.Checkpoint.Block.Chosen
import ProtogaLattice.Proofs.History.Checkpoint.Block.Match

/-! # Acceptance and trace cleanliness at a replayed final-block site -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockSite
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockChosen
open OracleSpec OracleComp RoK.SelectedCheckpoint

theorem report_site (a : Application) (seed : List UInt8)
    (A : OracleComp Mixed (Option (Submission a seed))) (r t : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p q : World)
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (clean : Clean a seed (guardedRun a seed A) p)
    (site : (inspect (finalInput a seed r.1 p) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before)
    (reportOK : report a seed (finalInput a seed r.1 p) s.next s.before q = some t) :
    evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t ∧
      Clean a seed (guardedRun a seed A) q ∧ finalInput a seed r.1 p = finalInput a seed t.1 q := by
  let B := guardedRun a seed A
  let x := finalInput a seed r.1 p
  obtain ⟨res,keyEq,cleanTail⟩ := (report_iff a seed x s.next s.before q t).mp reportOK
  obtain ⟨got,ok⟩ := (verified_row a seed p A r).mp one
  obtain ⟨site',hs,oldAgree,_,_,law⟩ := accepted_site a seed p A r got ok
  have eq : site' = s := Result.found.inj (hs.symm.trans site)
  subst site'
  have oq := law q agree
  have op := law p oldAgree
  have whole : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t :=
    (guard_value a seed q _).symm.trans (oq.1.trans res)
  have hist : RoK.known [] (s.before.reverse.map forwardEntry) = s.before :=
    (known_forward s.before []).trans (List.append_nil _)
  have preclean : ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) [] (s.before.reverse.map forwardEntry) := by
    change ¬ RoK.TraceEscapes _ [] ((forward B).trace _) at clean
    rw [op.2,RoK.traceEscapes_append] at clean
    exact fun h => clean (Or.inl h)
  have cleanQ : Clean a seed B q := by
    change ¬ RoK.TraceEscapes _ [] ((forward B).trace _)
    rw [oq.2,RoK.traceEscapes_append,hist,not_or]
    exact ⟨preclean,cleanTail⟩
  exact ⟨whole,cleanQ,keyEq.symm⟩

end ProtogaLattice.Exec.IVC.CheckpointBlockSite
