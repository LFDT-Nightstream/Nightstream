import NightstreamFPrime.Spec.Compression.Akita.Extract.Compose
import W24OpeningSuffixCost

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Opening

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Lib (mle)
open NightstreamFPrime.Spec.Checkpoint

variable {Wire Coord Slot E : Type} [Field E] [Algebra Zq E] {start total : ℕ}

/-- Akita (173) with the key, W and V in groups 0, 1 and 2. -/
structure Valid (B : Batch (Fin 3)) (key : (g : Fin 3) → Key (B.shape g))
    (commit : Wire → (g : Fin 3) → (B.shape g).Payload)
    (value : Wire → Fin 3 → E) (place : Wire → Fin 3 → List E) (m : Wire) (w : B.Weak) : Prop where
  decommit : ∀ g, (w.certified g).Opens 62 ((B.fold g).sourceBound (B.shape g)) (key g)
    (commit m g) ((B.shape g).decode (w.certified g).source)
  evaluation : ∀ g, mle (place m g) (lifted E (Batch.tablesOf (some w) g)) = value m g

theorem Valid.of_opens {B : Batch (Fin 3)} {key : (g : Fin 3) → Key (B.shape g)}
    {commit : Wire → (g : Fin 3) → (B.shape g).Payload}
    {value : Wire → Fin 3 → E} {place : Wire → Fin 3 → List E}
    {point : Prefix Wire (Option Coord → Slot) total} {w : B.Weak}
    (h : OpensAt (B := B) start commit value place key (fun _ => 31) point (some w)) :
    Valid B key commit value place (point.wire start) w := by
  obtain ⟨⟨u, eq, opened⟩, eval⟩ := h
  cases eq
  rw [Prefix.wire_take le_rfl] at eval
  exact ⟨opened, congrFun eval⟩

end ProtogaLattice.Akita.K30.Opening

#audit_axioms ProtogaLattice.Akita.K30.Opening.Valid.of_opens
