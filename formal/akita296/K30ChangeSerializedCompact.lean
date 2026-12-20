import K30ChangeSerializedLocal
import K30ChangeOpeningErasure

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open Wire
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

noncomputable section

namespace Parsed

variable (p : Parsed) (b : Setup) (a : Seed) (s : Supply) (answers : Opening.Replies)
  (t : Opening.LastT) (e : Opening.LastE) (z : Opening.Response)

local notation "D" => (b.programs.deploy a)

local notation "msg₀" => (p.message b a s answers t e z)
local notation "pages₀" => (p.pages b a s answers t e z)

theorem eOf (k : ℕ) (lo : 734 ≤ k) : Compact.eOf (pages₀ k) = e := by
  change (if 734 ≤ k then (msg₀).partials else _) Compact.last = e
  rw [ite_eq_left lo]
  rfl

theorem tOf (k : ℕ) (lo : 641 ≤ k) : Compact.tOf (pages₀ k) = t := by
  change (if 641 ≤ k then (msg₀).state else _) Compact.last = t
  rw [ite_eq_left lo]
  rfl

variable {answers' : Opening.Replies} {t' : Opening.LastT} {e' : Opening.LastE}
  {z' : Opening.Response}

theorem erased_pages_eq (k : ℕ) (same : ∀ j < k, answers j = answers' j) (hi : k < 735) :
    Compact.erase k (pages₀ k) = Compact.erase k (p.pages b a s answers' t' e' z' k) := by
  rw [p.pages_eq b a s answers t e z k same (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)]
  have cells : Opening.pages s p.opening (p.message b a s answers' t e z) answers' k =
      Opening.pages s p.opening (p.message b a s answers' t' e' z') answers' k :=
    Opening.semantic_pages_early s _ _ _ _ _ _ (fun _ _ => rfl) (fun _ _ => rfl) (fun _ => rfl)
  dsimp only [pages]
  rw [cells]
  exact Opening.erase_semantic _ _ _ _ _ _ _ _ hi t' e' z'

end Parsed

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.eOf
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.tOf
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.erased_pages_eq
