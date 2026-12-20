import K30ChangeOpeningHandoff
import K30ChangeReadPages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

open K30V29W29
open Fresh24.W24Link.CanonicalData (unpack_result)

variable (s : Supply) (req : Requests) (raw : Written) (answers : Replies)
  (lastT : LastT) (lastE : LastE) (z : Response)

local notation "msg" => semantic req raw answers lastT lastE z
local notation "inputs" => pages s raw msg answers

attribute [local irreducible] pages checkLevel visible tensorPoint tensorScale scalarAt coords

def RawChecks : Prop := answers 165 none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 3) ∧
  answers 251 none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 2) ∧
  checkLevel (tier₀ s claims id) inputs answers (visible msg 166) (fun _ => 0)
    (some ((coords answers 200 28,scalarAt raw 228 "witness_evaluation"),
      (coords answers 228 23,scalarAt raw 251 "stage3.prefix_evaluation"))) ∧
  checkLevel (tier₁ s claims id) inputs answers (visible msg 252) (fun _ => 0)
    (some (coords answers 283 25,scalarAt raw 308 "witness_evaluation")) ∧
  checkLevel (tier₂ s claims id) inputs answers (visible msg 308) (fun _ => 0)
    (some (tensorPoint answers 358 21,tensorScale answers 358 21,
      scalarAt raw 380 "tensor.final_claims")) ∧
  checkLevel (tier₃ s claims id) inputs answers (visible msg 380) (fun _ => 0)
    (some (tensorPoint answers 446 18,tensorScale answers 446 18,
      scalarAt raw 465 "tensor.final_claims")) ∧
  checkLevel (tier₄ s claims id) inputs answers (visible msg 465) (fun _ => 0)
    (some (tensorPoint answers 528 17,tensorScale answers 528 17,
      scalarAt raw 546 "tensor.final_claims")) ∧
  checkLevel (tier₅ s claims id) inputs answers (visible msg 546) (fun _ => 0)
    (some (tensorPoint answers 623 16,tensorScale answers 623 16,
      scalarAt raw 640 "tensor.final_claims")) ∧
  checkLevel (tier₆ s claims id) inputs answers (visible msg 640) (fun _ => 0)
    (some (tensorPoint answers 717 16,tensorScale answers 717 16,
      scalarAt raw 734 "tensor.final_claims"))

theorem controlled_iff : Controlled s inputs msg answers ↔ RawChecks s req raw answers lastT lastE z := by
  obtain ⟨setup,witness⟩ := semantic_offload req raw answers lastT lastE z
  obtain ⟨h₁,h₂,h₃,h₄,h₅⟩ := semantic_folds req raw answers lastT lastE z
  have h₆ := (semantic_terminal req raw answers lastT lastE z).2.2.2
  constructor
  · intro ok
    refine ⟨ok.root.1,ok.offload.1,?_,?_,?_,?_,?_,?_,?_⟩
    · rw [← setup,← witness]; exact ok.level₀
    · rw [← h₁]; exact ok.level₁
    · rw [← h₂]; exact ok.level₂
    · rw [← h₃]; exact ok.level₃
    · rw [← h₄]; exact ok.level₄
    · rw [← h₅]; exact ok.level₅
    · rw [← h₆]; exact ok.level₆
  · intro ok
    obtain ⟨a,b,r₀,r₁,r₂,r₃,r₄,r₅,r₆⟩ := ok
    refine ⟨⟨a,rfl⟩,⟨b,rfl⟩,?_,?_,?_,?_,?_,?_,?_⟩
    · rw [setup,witness]; exact r₀
    · rw [h₁]; exact r₁
    · rw [h₂]; exact r₂
    · rw [h₃]; exact r₃
    · rw [h₄]; exact r₄
    · rw [h₅]; exact r₅
    · rw [h₆]; exact r₆

theorem semantic_pages_eq {req' : Requests} {answers' : Replies} {lastT' : LastT}
    {lastE' : LastE} {z' : Response} {k : ℕ} (earlier : ∀ j, j < k → answers j = answers' j)
    (commits : ∀ g, (g = 2 → 109 < k) → (req g).commitment = (req' g).commitment)
    (requests : 165 < k → req = req') (state : 641 < k → lastT = lastT')
    (partials : 734 < k → lastE = lastE') (response : 735 < k → z = z') :
    inputs k = pages s raw (semantic req' raw answers' lastT' lastE' z') answers' k := by
  apply pages_eq _ _ _ _ _ earlier
  intro j lt
  apply visible_semantic (fun _ _ => rfl) (fun i hi => earlier i (hi.trans lt))
  · exact fun g h => commits g (fun hg => lt_of_le_of_lt (h hg) lt)
  · exact fun h => requests (lt_of_le_of_lt h lt)
  · exact fun h => state (lt_of_le_of_lt h lt)
  · exact fun h => partials (lt_of_le_of_lt h lt)
  · exact fun h => response (lt_of_le_of_lt h lt)

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.RawChecks
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.controlled_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_pages_eq
