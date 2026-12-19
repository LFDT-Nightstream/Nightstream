import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchProjection

/-! # At most one extra stage key per projection after the batch has returned -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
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
open CheckpointAbsorbedSite (inputAt)
open RoK.PermQuery (answer)
variable (a : Application) (seed : List UInt8) (B : Batch a seed)
  (ops : File a seed → Exec.Transcript)
local notation "rows" => projection a seed B
local notation "source" => simulateQ (lower a seed) B
local notation "addr" => inputAt a seed ops

noncomputable def projectedKey (p : World) (i : Fin 64) :=
  (chooseRow a seed i (batchResult a seed B p)).map fun r =>
    visitKey a seed (rows i) p (addr r.1 p)

theorem batch_cover (site : EligibleSite a seed ops) (p : World) (i : Fin 64) :
    stageKeys a seed (rows i) ops p ⊆
      (batchKeys p (source) []).toFinset ∪ (projectedKey a seed B ops p i).toFinset := by
  intro key mem
  obtain ⟨seen,q,r,ok,clean,rfl⟩ := mem_filter.mp mem
  have agree := visit_agrees a seed (rows i) p _ seen
  obtain ⟨tail,suffix,_,queried⟩ := site_schedule a seed ops site
  obtain ⟨s,found,_,_,_,_,law⟩ := CheckpointAbsorbedSite.returned_history a seed ops tail suffix
    queried q (verified a seed (rows i)) r ((original_result a seed _ q).symm.trans ok) clean
  let x := addr r.1 q
  change (inspect x (forward (checkedProgram a seed (rows i))) []).run (answer q) = .found s at found
  have eq : visitKey a seed (rows i) q x = (x,s.before) := by simp only [visitKey,found]
  change RoK.Agrees p (visitKey a seed (rows i) q x).2 at agree
  rw [eq] at agree
  change visitKey a seed (rows i) q x ∈ _
  rw [eq,mem_union]
  have again : (inspect x (forward (checkedProgram a seed (rows i))) []).run (answer p) = .found s := by
    rw [inspect,ite_eq_right (by simp)] at found ⊢
    exact locate_stable _ _ _ q p s found agree
  obtain ⟨K,splitAt⟩ := projection_prefix a seed B i
  rw [inspect,ite_eq_right (by simp),splitAt] at found
  rcases batch_prefix (source) K x [] p q s found agree with early | same
  · exact Or.inl (List.mem_toFinset.mpr early)
  · have returned : batchResult a seed B p = batchResult a seed B q := same
    right
    rw [projectedKey,returned,projection_checked a seed B i q r ok,Option.map_some,Option.toFinset_some,
      mem_singleton,(law p agree).1]
    change (x,s.before) = visitKey a seed (rows i) p x
    simp only [visitKey,again]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
