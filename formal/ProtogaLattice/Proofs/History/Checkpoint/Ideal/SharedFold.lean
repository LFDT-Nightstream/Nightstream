import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PredictedLoss

/-! # The same first query and prior replies determine the accepted fold count across producers -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch RoK.SelectedCheckpoint HistoryAddressPrefixes
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointInitialBlock (absorbedOps)
open CheckpointAbsorbedSite (inputAt)

def EligibleSite (a : Application) (seed : List UInt8) (ops : File a seed → Exec.Transcript) : Prop :=
  ops = absorbedOps a seed ∨ ∃ tail, LaterSite a seed ops tail

theorem site_schedule (a : Application) (seed : List UInt8) (ops : File a seed → Exec.Transcript)
    (site : EligibleSite a seed ops) : ∃ tail : File a seed → Exec.Transcript,
      (∀ f, HistoryAdaptiveFork.checkpoint a seed f = ops f ++ tail f) ∧
      (∀ f g, (tail f).length = (tail g).length) ∧
      (∀ f (w : World) n, (inputAt a seed ops f w,w (inputAt a seed ops f w)) ∈
        rawTrace a seed w (.inl (HistoryAdaptiveFork.checkpoint a seed f,n))) := by
    rcases site with rfl | ⟨tail,h⟩
    · exact ⟨CheckpointInitialBlock.tail a seed,CheckpointInitialBlock.file_ops a seed,
        CheckpointInitialBlock.tailLen a seed,CheckpointInitialBlock.query a seed⟩
    · exact ⟨tail,h.1,h.2.1,h.2.2.2⟩

theorem shared_fold (a : Application) (seed : List UInt8) (ops : File a seed → Exec.Transcript)
    (site : EligibleSite a seed ops) (A B : Producer a seed) (p q : World) (r t : Submission a seed)
    (left : result A (environment a seed p) = some r) (right : result B (environment a seed q) = some t)
    (clean : ¬ escape a seed A p) (other : ¬ escape a seed B q)
    (same : visitKey a seed A p (inputAt a seed ops r.1 p) =
      visitKey a seed B q (inputAt a seed ops t.1 q)) : r.1.folds = t.1.folds := by
  have one := (original_result a seed A p).symm.trans left
  have two := (original_result a seed B q).symm.trans right
  have hf := CheckpointFileSchedule.accepted_index a seed r.1 ((verified_row a seed p A r).mp one).2
  have hg := CheckpointFileSchedule.accepted_index a seed t.1 ((verified_row a seed q B t).mp two).2
  obtain ⟨tail,suffix,len,seen⟩ := site_schedule a seed ops site
  obtain ⟨s,first,old,_,l,_,law⟩ := CheckpointAbsorbedSite.returned_history a seed ops tail suffix
    seen p (verified a seed A) r one clean
  obtain ⟨u,second,_,_,m,_⟩ := CheckpointAbsorbedSite.returned_history a seed ops tail suffix
    seen q (verified a seed B) t two other
  change (inspect (inputAt a seed ops r.1 p) (forward (checkedProgram a seed A)) []).run
    (RoK.PermQuery.answer p) = .found s at first
  change (inspect (inputAt a seed ops t.1 q) (forward (checkedProgram a seed B)) []).run
    (RoK.PermQuery.answer q) = .found u at second
  have before : s.before = u.before := by
    simpa only [visitKey,first,second] using congrArg Prod.snd same
  have unique := chainsUnique_before (show Clean a seed (checkedProgram a seed A) p from clean)
    (h := s.before) ⟨_, (law p old).2.2.symm⟩
  rw [← before] at m
  have blocks := CheckpointAbsorbedSite.same_blocks a seed ops r.1 t.1 p q s.before unique l m
    (congrArg Prod.fst same)
  have equal := CheckpointAbsorbedSite.matching_ops a seed ops r.1 tail suffix t.1 len hf hg blocks
  have start : absorbedOps a seed r.1 = absorbedOps a seed t.1 := by
    rcases site with rfl | ⟨_,later⟩
    · exact equal
    · exact same_initial a seed later r.1 t.1 hf hg equal
  have gamma : HistoryReplayGammaLimit.address a seed r.1 = HistoryReplayGammaLimit.address a seed t.1 := by
    rw [CheckpointInitialBlock.gamma_address,CheckpointInitialBlock.gamma_address,start]
  exact (CheckpointGammaFork.same_inputs a seed r.1 t.1 gamma hf hg).1

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
