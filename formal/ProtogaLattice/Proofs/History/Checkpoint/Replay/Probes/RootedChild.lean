import ProtogaLattice.Proofs.History.Checkpoint.Address.AbsorbedSite
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.StageCharge

/-! # Measuring a rooted child at an earlier absorbed checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointRootedChild
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockExposure CheckpointBlockWork CheckpointNestedBlock
  CheckpointStageCharge RoK.PermQuery RoK.SelectedCheckpoint OracleComp OracleSpec
local notation "Q" => Params.v1Modulus

variable (a : Application) (seed : List UInt8)

open scoped Classical in
noncomputable def atInput {α : Type} (address : File a seed → World → Block)
    (root : α → Row a seed) (x : Block) (child : World → Option α) (p : World) : Option α := do
  let out ← child p
  if address (root out).1 p = x then some out else none

noncomputable def base {α : Type} (address : File a seed → World → Block)
    (root : α → Row a seed) (child : World → Option α) : Meter a seed :=
  fun x _ _ _ _ p => win (atInput a seed address root x child p.val)

variable (A : Producer a seed) (ops : File a seed → Transcript)
local notation "address" => CheckpointAbsorbedSite.inputAt a seed ops

theorem source {α : Type} (root : α → Row a seed) (child : World → Option α)
    (rooted : ∀ p out, child p = some out →
      evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some (root out) ∧
        ¬ escape a seed A p)
    (queried : ∀ f (p : World) n, (address f p,p (address f p)) ∈
      rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)))
    (N : ℕ) (bound : (forward (checkedProgram a seed A)).QueryBound N) (room : N < Q^5) (p : World) :
    win (child p) = measured a seed (address) A (base a seed address root child) p := by
  classical
  unfold measured
  dsimp only
  let B := forward (checkedProgram a seed A)
  simp only [← show B = forward (checkedProgram a seed A) from rfl]
  cases hit : child p with
  | none =>
    have zero (x : Block) : win (atInput a seed address root x child p) = 0 := by simp [atInput,hit,win]
    cases out : B.run (answer p) with
    | none => rfl
    | some r =>
      dsimp only
      split
      · rfl
      · cases site : (inspect (address r.1 p) B []).run (answer p) with
        | found s => dsimp only; split <;> first | exact (zero _).symm | rfl
        | previous | inverse | absent => rfl
  | some result =>
    obtain ⟨out,good⟩ := rooted p result hit
    have raw : B.run (answer p) = some (root result) :=
      (forward_run p _).trans ((guard_value a seed p _).trans out)
    rw [raw]
    simp only [ite_eq_right good]
    let x := address (root result).1 p
    obtain ⟨s,site,ag,fr,_,_⟩ := CheckpointAbsorbedSite.returned_site a seed ops queried p (verified a seed A) (root result) out
    change (inspect x B []).run (answer p) = .found s at site
    have located := site
    rw [inspect,ite_eq_right (by simp)] at located
    have len := found_length x (checkedProgram a seed A) [] p s N bound located
    have fit : s.before.length < Q^5 := by simpa only [List.length_nil,zero_add] using lt_of_le_of_lt len (by simpa using room)
    change x ∉ s.before.map Prod.fst at fr
    simp only [← show x = address (root result).1 p from rfl,site,dite_eq_left (And.intro ag (And.intro fr fit))]
    change win (some result) = win (atInput a seed address root x child p)
    simp [atInput,hit,x]

end ProtogaLattice.Exec.IVC.CheckpointRootedChild
