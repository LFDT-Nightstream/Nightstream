import ProtogaLattice.Proofs.History.Checkpoint.Ideal.InitialVisit

/-! # First queries which could serve a clean accepted row at a specified stage -/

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
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (ops : File a seed → Exec.Transcript)
local notation "addr" => inputAt a seed ops
local notation "P" => forward (checkedProgram a seed A)

def CanUse (key : VisitKey) : Prop :=
  ∃ (p : World) (r : Submission a seed), result A (environment a seed p) = some r ∧
    ¬escape a seed A p ∧ visitKey a seed A p (addr r.1 p) = key

noncomputable def stageKeys (p : World) :=
  (visitSet a seed A p).filter (CanUse a seed A ops)

noncomputable def stageMean := 𝔼 p, ((stageKeys a seed A ops p).card : ℝ)

def AtStage := ∀ f (p : World) n, (addr f p,p (addr f p)) ∈
    rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n))

variable (queried : AtStage a seed ops)
include queried
theorem stage_site (key : VisitKey) (possible : CanUse a seed A ops key) :
    ∃ s, s.before = key.2 ∧ key.1 ∉ s.before.map Prod.fst ∧
      (∀ p : World, RoK.Agrees p s.before → FirstVisit a seed A key.1 p s ∧ key ∈ visitSet a seed A p) ∧
      ∃ p : World, RoK.Agrees p s.before := by
  obtain ⟨p,r,hit,_,rfl⟩ := possible
  let x := addr r.1 p
  obtain ⟨s,found,agree,fresh,_,law⟩ := CheckpointAbsorbedSite.returned_site a seed ops
    queried p (verified a seed A) r ((original_result a seed A p).symm.trans hit)
  change (inspect x P []).run (answer p) = .found s at found
  refine ⟨s,?_,fresh,?_,p,agree⟩
  · change s.before = (visitKey a seed A p x).2
    simp only [visitKey,found]
  intro q ok
  have again : (inspect x P []).run (answer q) = .found s := by
    rw [inspect,ite_eq_right (by simp)] at found ⊢
    exact locate_stable _ _ _ p q s found ok
  refine ⟨again,mem_image.mpr ⟨(.inl x,q x),List.mem_toFinset.mpr ?_,?_⟩⟩
  · unfold checkedProgram
    rw [(law q ok).2]
    exact List.mem_append_right _ List.mem_cons_self
  · change visitKey a seed A q x = visitKey a seed A p x
    simp only [visitKey,again,found]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
