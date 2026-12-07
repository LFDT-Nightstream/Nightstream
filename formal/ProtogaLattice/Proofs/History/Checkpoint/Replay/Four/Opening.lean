import ProtogaLattice.Proofs.History.Checkpoint.Block.Alpha
import ProtogaLattice.Proofs.History.Checkpoint.Block.Site
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Fork

/-! # Fold residuals or a checked break from a successful four-leaf retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointFourOpening
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointFinalBlock
  CheckpointBlockExposure CheckpointBlockMatch CheckpointBlockChosen CheckpointBlockVisit CheckpointBlockLeaf
  CheckpointAlphaBlock CheckpointNestedBlock CheckpointBlockAlpha CheckpointBlockSite
  OracleComp OracleSpec RoK.SelectedCheckpoint
variable (a : Application) (seed : List UInt8)

theorem tree_evidence (A : OracleComp Mixed (Option (Submission a seed))) (original : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p : Completion s.before)
    (one : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some original)
    (clean : Clean a seed (guardedRun a seed A) p.val)
    (site : (inspect (finalInput a seed original.1 p.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p.val) = .found s)
    (fresh : finalInput a seed original.1 p.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Params.v1Modulus^5) (slack n m : ℕ)
    (inner : Retry.Tape (Coin slack) n) (outer : Retry.Tape (Coin slack) m)
    (r : Submission a seed) (u : World) (t : Submission a seed) (w : World)
    (g : Submission a seed) (v : World) (z : Submission a seed)
    (hit : tree fresh room (report a seed (finalInput a seed original.1 p.val) s.next s.before)
      slack n m inner outer p.val = some ((r,u,t),w,(g,v,z))) :
    let P : Fin 4 → World := ![p.val,u,w.trans exchange.symm,v]
    let rows : Fin 4 → Submission a seed := ![r,t,g,z]
    original = r ∧ RowsOrBreak a seed P rows ∧
      (∀ i, evalWithAnswerFn (answers (P i)) (simulateQ (lower a seed) (verified a seed A)) = some (rows i)) ∧
      (∀ i, CheckpointRingFork.addr a seed .sigma (rows i).1 = CheckpointRingFork.addr a seed .sigma r.1) ∧
      (CheckpointLeaf.read a seed (leafOracle a seed p.val) r).1 ≠
        (CheckpointLeaf.read a seed (leafOracle a seed u) t).1 := by
  let x := finalInput a seed original.1 p.val
  let read := report a seed x s.next s.before
  let q := w.trans exchange.symm
  obtain ⟨first,second,_,other⟩ := tree_result p fresh room read slack n m inner outer r u t w g v z hit
  have old := report_site a seed A original r s p.val p.val one clean site first.original_agrees first.original
  have eq := Option.some.inj (one.symm.trans old.1)
  subst r
  intro _ _
  let P : Fin 4 → World := ![p.val,u,q,v]
  let rows : Fin 4 → Submission a seed := ![original,t,g,z]
  have agrees (i : Fin 4) : RoK.Agrees (P i) s.before := by
    fin_cases i
    · exact first.original_agrees
    · exact first.alternate_agrees
    · exact second.original_agrees
    · exact second.alternate_agrees
  have reports (i : Fin 4) : read (P i) = some (rows i) := by
    fin_cases i
    · exact first.original
    · exact first.alternate
    · exact second.original
    · exact second.alternate
  have run i := report_site a seed A original (rows i) s p.val (P i) one clean site (agrees i) (reports i)
  have output i : fileOutput a seed (P i) (rows i).1 = P i x := congrArg (P i) (run i).2.2.symm
  refine ⟨rfl,?_,?_⟩
  · apply four_at_site a seed P rows A (fun i => (run i).1) s (fun i => (run i).2.1)
      site agrees (fun i => (run i).2.2)
    · dsimp only
      rw [output 0,output 1]
      exact congrArg CheckpointFinalEntry.decode first.same_alpha.symm
    · dsimp only
      rw [output 2,output 3]
      exact congrArg CheckpointFinalEntry.decode second.same_alpha.symm
    · dsimp only
      rw [output 0,output 2]
      exact other.symm
    · dsimp only
      rw [output 0,output 1]
      exact first.distinct_c.symm
    · dsimp only
      rw [output 2,output 3]
      exact second.distinct_c.symm
  · refine ⟨fun i => (run i).1,?_,?_⟩
    · intro i
      have oldDepth := CheckpointFileSchedule.accepted_index a seed original.1 ((verified_row a seed p.val A original).mp one).2
      have newDepth := CheckpointFileSchedule.accepted_index a seed (rows i).1 ((verified_row a seed (P i) A (rows i)).mp (run i).1).2
      have key := matching_checkpoints a seed original.1 (rows i).1 oldDepth newDepth
        (compatible_blocks a seed A p.val (P i) original (rows i) s one (run i).1 clean (run i).2.1 site (agrees i) (run i).2.2)
      have addr := (CheckpointObserved.addrs_eq a seed original.1 _ rfl).symm.trans
        (CheckpointObserved.addrs_eq a seed (rows i).1 _ key)
      have k := CheckpointRingFork.scheduled a seed .sigma original.1
      rw [addr,CheckpointRingFork.scheduled] at k
      exact Option.some.inj k
    · rw [leaf_challenge,leaf_challenge]
      change RqC.toRq (CheckpointFinalEntry.decode (finalWords (fileOutput a seed (P 0) (rows 0).1))) ≠
        RqC.toRq (CheckpointFinalEntry.decode (finalWords (fileOutput a seed (P 1) (rows 1).1)))
      rw [output 0,output 1]
      exact fun eq => first.distinct_c (RqC.toRq_injective eq).symm

theorem tree_rows (A : OracleComp Mixed (Option (Submission a seed))) (original : Submission a seed)
    (s : Site Block (Option (Submission a seed))) (p : Completion s.before)
    (one : evalWithAnswerFn (answers p.val) (simulateQ (lower a seed) (verified a seed A)) = some original)
    (clean : Clean a seed (guardedRun a seed A) p.val)
    (site : (inspect (finalInput a seed original.1 p.val) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p.val) = .found s)
    (fresh : finalInput a seed original.1 p.val ∉ s.before.map Prod.fst)
    (room : s.before.length < Params.v1Modulus^5) (slack n m : ℕ)
    (inner : Retry.Tape (Coin slack) n) (outer : Retry.Tape (Coin slack) m)
    (r : Submission a seed) (u : World) (t : Submission a seed) (w : World)
    (g : Submission a seed) (v : World) (z : Submission a seed)
    (hit : tree fresh room (report a seed (finalInput a seed original.1 p.val) s.next s.before)
      slack n m inner outer p.val = some ((r,u,t),w,(g,v,z))) :
    original = r ∧ RowsOrBreak a seed ![p.val,u,w.trans exchange.symm,v] ![r,t,g,z] := by
  have result := tree_evidence a seed A original s p one clean site fresh room slack n m inner outer r u t w g v z hit
  exact ⟨result.1,result.2.1⟩

end ProtogaLattice.Exec.IVC.CheckpointFourOpening
