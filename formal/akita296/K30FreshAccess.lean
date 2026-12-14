import K30FreshCoupling
import K30FreshPivots

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

namespace Book

variable {I K Addr Z : Type} [Fintype I] [Field K] [LinearOrder I]
    (φ : Z → I → K)

def after : Book I K → List (Addr ⊕ Z) → Book I K
  | b, [] => b
  | b, .inl _ :: qs => b.after qs
  | b, .inr z :: qs => (b.step (φ z)).after qs

def access (decode : I → Option Addr) : Book I K → List (Addr ⊕ Z) → List Addr
  | _, [] => []
  | b, .inl p :: qs => p :: b.access decode qs
  | b, .inr z :: qs =>
    ((b.pick (φ z)).bind decode).toList ++ (b.step (φ z)).access decode qs

theorem access_le (decode : I → Option Addr) (b : Book I K) (qs : List (Addr ⊕ Z)) :
    (b.access φ decode qs).length ≤ qs.length := by
  induction qs generalizing b with
  | nil => exact le_rfl
  | cons q qs ih =>
    cases q with
    | inl p => exact Nat.succ_le_succ (ih b)
    | inr z =>
      have next := ih (b.step (φ z))
      rw [access, List.length_append, List.length_cons]
      cases ((b.pick (φ z)).bind decode) <;> simp <;> omega

theorem after_frozen (b : Book I K) (qs : List (Addr ⊕ Z))
    (i : I) (hi : i ∈ b.used) : (b.after φ qs).coeff i = b.coeff i := by
  induction qs generalizing b with
  | nil => rfl
  | cons q qs ih =>
    cases q with
    | inl => exact ih b hi
    | inr z =>
      exact (ih _ (b.subset_step (φ z) hi)).trans (b.frozen (φ z) i hi)

theorem after_preserve (b : Book I K) (qs : List (Addr ⊕ Z)) {s : Finset I}
    {v : I → K} (sub : s ⊆ b.used) (ok : b.represents s v) :
    (b.after φ qs).represents s v := by
  induction qs generalizing b with
  | nil => exact ok
  | cons q qs ih =>
    cases q with
    | inl => exact ih _ sub ok
    | inr z =>
      exact ih _ (sub.trans (b.subset_step (φ z))) (b.preserve (φ z) sub ok)

theorem next_reply (b : Book I K) (z : Z) (qs : List (Addr ⊕ Z))
    (M : Mask I K) (d : I → K) :
    let c := b.step (φ z)
    reply (M + shift d (c.after φ qs).coeff) c.coeff (visible c.used d) (φ z) =
      value M d (φ z) := by
  intro c
  exact coupled _ _ _ _ _ _ (c.after_frozen φ qs) (c.after φ qs).diag
    (c.after_preserve φ qs (Finset.Subset.refl _) (b.cover (φ z)))

end Book

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.after
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.access
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.access_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.after_frozen
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.after_preserve
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Book.next_reply
