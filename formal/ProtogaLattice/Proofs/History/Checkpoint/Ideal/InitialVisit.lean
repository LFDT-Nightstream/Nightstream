import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Prediction
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RetryBudget

/-! # The exposed initial input and its prior permutation replies -/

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

open CheckpointInitialBlock (absorbedOps rawInput)
open RoK.PermQuery (answer)

abbrev VisitKey := Block × List (Block × Block)
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)

noncomputable def visitKey (p : World) (x : Block) : VisitKey :=
  (x,match (inspect x P []).run (answer p) with
    | .found s => s.before
    | _ => [])

noncomputable def visitSet (p : World) : Finset VisitKey :=
  ((P).trace (answer p)).toFinset.image (fun e => visitKey a seed A p (Sum.elim id id e.1))

theorem visit_limit (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (p : World) : (visitSet a seed A p).card ≤ N :=
  Finset.card_image_le.trans ((List.toFinset_card_le _).trans (trace_bound (answer p) (mixed_bound a seed _ N budget)))

theorem visit_agrees (p : World) (k : VisitKey) (mem : k ∈ visitSet a seed A p) : RoK.Agrees p k.2 := by
  obtain ⟨e,_,rfl⟩ := mem_image.mp mem
  unfold visitKey
  dsimp only
  split
  next s found => exact (inspected (by simp [RoK.Agrees]) found).1
  simp [RoK.Agrees]

variable (p : World) (r : Submission a seed)
local notation "x₀" => rawInput a seed (Prod.fst r) p

theorem initial_site (ok : result A (environment a seed p) = some r) :
    ∃ s, FirstVisit a seed A x₀ p s ∧ RoK.Agrees p s.before ∧
      x₀ ∉ s.before.map Prod.fst ∧ (visitKey a seed A p x₀).2 = s.before := by
  have out := (original_result a seed A p).symm.trans ok
  obtain ⟨s,site,ag,fr,_⟩ := CheckpointAbsorbedSite.returned_site a seed (absorbedOps a seed)
    (CheckpointInitialBlock.query a seed) p (verified a seed A) r out
  change (inspect x₀ P []).run (answer p) = .found s at site
  exact ⟨s,site,ag,fr,by simp only [visitKey,site]⟩

theorem visit_completions (ok : result A (environment a seed p) = some r) (q : World) :
    visitKey a seed A p x₀ ∈ visitSet a seed A q ↔ RoK.Agrees q (visitKey a seed A p x₀).2 := by
  refine ⟨visit_agrees a seed A q _,fun agree => ?_⟩
  obtain ⟨s,first,_,_,eq⟩ := initial_site a seed A p r ok
  rw [eq] at agree
  unfold FirstVisit at first
  have original := first
  rw [inspect,ite_eq_right (by simp)] at first
  have rerun := locate_stable _ _ _ p q s first agree
  have trace := (located_log p _ _ _ s first q agree).1
  have seen : (Sum.inl x₀,q x₀) ∈ (P).trace (answer q) := by
    simp only [List.reverse_nil,List.map_nil,List.nil_append] at trace
    rw [trace]
    exact List.mem_append_right _ List.mem_cons_self
  refine mem_image.mpr ⟨_,List.mem_toFinset.mpr seen,?_⟩
  change visitKey a seed A q x₀ = _
  have site : (inspect x₀ P []).run (answer q) = .found s := by
    rw [inspect,ite_eq_right (by simp)]
    exact rerun
  simp only [visitKey,original,site]

theorem visit_original (ok : result A (environment a seed p) = some r) :
    visitKey a seed A p x₀ ∈ visitSet a seed A p := by
  obtain ⟨s,_,ag,_,eq⟩ := initial_site a seed A p r ok
  rw [visit_completions a seed A p r ok,eq]
  exact ag

theorem visit_match (q : World) (t : Submission a seed)
    (one : result A (environment a seed p) = some r) (two : result A (environment a seed q) = some t)
    (clean : ¬escape a seed A p) (other : ¬escape a seed A q)
    (same : visitKey a seed A p x₀ = visitKey a seed A q (rawInput a seed t.1 q)) :
    statement a seed r.1 = statement a seed t.1 ∨ CheckpointTerminalRows.DigestCollision a seed r.1 t.1 := by
  obtain ⟨s,first,_,_,eq⟩ := initial_site a seed A p r one
  have agree := visit_agrees a seed A q _ (visit_original a seed A q t two)
  rw [← same,eq] at agree
  have matched := (CheckpointInitialBlock.matching a seed A p q r t s
    ((original_result a seed A p).symm.trans one) ((original_result a seed A q).symm.trans two)
    clean other first agree (congrArg Prod.fst same)).2
  rcases matched with st | bad
  · left
    simp only [HistoryFoldCollision.fileStatement] at st
    exact congrArg (fun v => (⟨a,v.index,v.acc,v.fresh,v.state⟩ : Statement seed)) st
  · exact Or.inr bad

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
