import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Permutation
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.RootedChild

/-! # Bad reads at a verifier input chosen after the public permutation queries -/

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

open HistoryAdaptiveFork.ChosenFile CheckpointRootedChild
  CheckpointNestedBlock RoK.PermQuery
open CheckpointBlockExposure (verified)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (event : World → Prop)

noncomputable def acceptedEvent (p : World) : Option (Submission a seed) :=
  if ¬ escape a seed A p ∧ event p then result A (environment a seed p) else none

theorem accepted_event (p : World) (r : Submission a seed) :
    acceptedEvent a seed A event p = some r ↔
      ¬ escape a seed A p ∧ event p ∧ result A (environment a seed p) = some r := by
  unfold acceptedEvent
  split <;> grind

theorem event_win (p : World) (accepted : event p → ∃ r, result A (environment a seed p) = some r) :
    indicator (¬ escape a seed A p ∧ event p) = win (acceptedEvent a seed A event p) := by
  by_cases h : ¬ escape a seed A p ∧ event p
  · obtain ⟨r,hit⟩ := accepted h.2
    rw [(accepted_event a seed A event p r).mpr ⟨h.1,h.2,hit⟩]
    simp [indicator,h,win]
  · simp [indicator,h,acceptedEvent,win]

variable (ops : File a seed → Exec.Transcript)
local notation "addr" => CheckpointAbsorbedSite.inputAt a seed ops

def FirstVisit (x : Block) (p : World) (site : Site Block (Option (Submission a seed))) :=
  (inspect x (forward (checkedProgram a seed A)) []).run (RoK.PermQuery.answer p) = .found site

noncomputable def visitCharge : CheckpointStageCharge.Meter a seed := fun x k h fresh fits p =>
  if FirstVisit a seed A x p.val ⟨h,k⟩ then
    base a seed addr id (acceptedEvent a seed A event) x k h fresh fits p
  else 0

theorem measure_visit (p : World) :
    CheckpointStageCharge.measured a seed addr A (base a seed addr id (acceptedEvent a seed A event)) p =
    CheckpointStageCharge.measured a seed addr A (visitCharge a seed A event ops) p := by
  unfold CheckpointStageCharge.measured
  dsimp only
  cases (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) with
  | none => rfl
  | some r =>
    dsimp only
    split
    · rfl
    · cases got : (inspect (addr r.1 p) (forward (checkedProgram a seed A)) []).run (RoK.PermQuery.answer p) with
      | found site =>
        dsimp only
        split
        · exact (ite_eq_left (show FirstVisit a seed A (addr r.1 p) p site from got)).symm
        · rfl
      | _ => rfl

theorem observed (accepted : ∀ p, event p → ∃ r, result A (environment a seed p) = some r)
    (queried : ∀ f (p : World) n, (addr f p,p (addr f p)) ∈
      rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)))
    (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (rate : ℝ) (nonneg : 0 ≤ rate)
    (fixed : ∀ x k h (fresh : x ∉ h.map Prod.fst) (fits : h.length < Q^5),
      Nonempty (CheckpointBlockVisit.Completion h) → h.length ≤ N →
      (𝔼 p, visitCharge a seed A event ops x k h fresh fits p) ≤ rate) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ event p)) ≤ N*rate := by
  have rooted (p : World) (r : Submission a seed) (got : acceptedEvent a seed A event p = some r) :
      evalWithAnswerFn (CheckpointPermutation.answers p)
        (simulateQ (lower a seed) (verified a seed A)) = some r ∧ ¬ escape a seed A p := by
    obtain ⟨clean,_,hit⟩ := (accepted_event a seed A event p r).mp got
    exact ⟨(original_result a seed A p).symm.trans hit,clean⟩
  have eq (p : World) := (event_win a seed A event p (accepted p)).trans
    (CheckpointRootedChild.source a seed A ops id (acceptedEvent a seed A event) rooted queried N
      (mixed_bound a seed _ N budget) room p)
  simp_rw [eq,measure_visit]
  apply CheckpointStageCharge.original_mean a seed addr A _ _ rate nonneg N budget room fixed
  intro x k h f l p
  unfold visitCharge base win
  split_ifs <;> norm_num

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
