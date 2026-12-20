import K30ChangeSerializedPages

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

variable {answers' : Opening.Replies} {t' : Opening.LastT} {e' : Opening.LastE}
  {z' : Opening.Response}

private theorem unchanged (x : Wire.Argument) (key : Bytes) (r u v r' u' v' : List E)
    (c c' : Fin 2 → E) (n m : ℕ) (g : Fin 3) :
    (x.openings key r u v c n m g).commitment =
      (x.openings key r' u' v' c' n m g).commitment := by
  fin_cases g <;> rfl

theorem commitments_eq (g : Fin 3) :
    (p.requests b a s answers g).commitment = (p.requests b a s answers' g).commitment := by
  unfold requests
  rw [request_eq _ _ _ rfl, request_eq _ _ (p.file b a answers') rfl]
  unfold RegisteredReplay.requests
  exact unchanged p.x.arg _ _ _ _ _ _ _ _ _ _ _ g

theorem visible_eq (k : ℕ) (same : ∀ j < k, answers j = answers' j)
    (state : 641 ≤ k → t = t') (partials : 734 ≤ k → e = e') (response : 735 ≤ k → z = z') :
    visible (p.message b a s answers t e z) k =
      visible (p.message b a s answers' t' e' z') k := by
  refine Opening.visible_semantic (fun _ _ => rfl) same
    (fun g _ => p.commitments_eq b a s answers g) ?_ state partials response
  intro h
  have req : replies answers = replies answers' := by
    funext i
    exact congrArg Extract.view (same i.val (lt_of_lt_of_le i.isLt h))
  unfold requests file
  rw [req]

theorem prefix_eq (k : ℕ) (same : ∀ j < k, answers j = answers' j) :
    Prefix.page D (p.file b a answers) k = Prefix.page D (p.file b a answers') k :=
  Prefix.oraclePage_eq _ _ _ _ _ _ _ _ (fun i h => congrArg Extract.view (same i.val h))

theorem pages_eq (k : ℕ) (same : ∀ j < k, answers j = answers' j)
    (state : 641 ≤ k → t = t') (partials : 734 ≤ k → e = e') (response : 735 ≤ k → z = z') :
    p.pages b a s answers t e z k = p.pages b a s answers' t' e' z' k := by
  have cells := Opening.pages_eq s p.opening (p.message b a s answers t e z) answers k same
    (m' := p.message b a s answers' t' e' z') (fun j hj =>
      p.visible_eq b a s answers t e z j (fun i hi => same i (hi.trans hj))
        (fun h => state (by omega)) (fun h => partials (by omega)) (fun h => response (by omega)))
  dsimp only [pages]
  rw [p.visible_eq b a s answers t e z k same state partials response, p.prefix_eq b a answers k same,
    cells]
  rfl

end Parsed

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.commitments_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.visible_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.prefix_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.pages_eq
