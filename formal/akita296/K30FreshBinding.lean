import K30FreshPCS

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace PCS

open Classical

abbrev Entry (Proof : Type) := F × Samples × Proof

variable {Root Proof Link : Type} (P : Commitment Root Proof Link)

def opens (n : ℕ) (r : Root) (p : Entry Proof) : Prop := P.verify n r p.1 p.2.1 p.2.2 = true

def twin (n : ℕ) (r : Root) (l : Finset (Entry Proof)) : Prop :=
  ∃ p ∈ l, ∃ p' ∈ l, p.1 = p'.1 ∧ p ≠ p' ∧ opens P n r p ∧ opens P n r p'

def authentic (n : ℕ) (r : Root) (l : Finset (Entry Proof))
    (xs : Finset F) (y : F → Samples) : Prop :=
  ∀ x ∈ xs, ∃ π, (x, y x, π) ∈ l ∧ opens P n r (x, y x, π)

def rebind (n : ℕ) (pos : 0 < n) (r : Root) (l : Finset (Entry Proof))
    (xs : Finset F) (y : F → Samples) : Prop :=
  (first n xs).card = n ∧ authentic P n r l (first n xs) y ∧ P.commit (fit n pos xs y) ≠ r

def differentImage (L : Grid →ₗ[F] Image) (r : Root) (V : Image) (π : Link)
    (V' : Image) (π' : Link) : Prop :=
  V ≠ V' ∧ P.verifyMap L r V π = true ∧ P.verifyMap L r V' π' = true

def response {n : ℕ} (w : Rows n) (x : F) : Entry Proof := (x, w.atPoint x, P.prove w x)

theorem opens_response {n : ℕ} (w : Rows n) (x : F) :
    opens P n (P.commit w) (response P w x) :=
  P.complete w x

def extended (n : ℕ) (pos : 0 < n) (l : Finset (Entry Proof))
    (xs : Finset F) (y : F → Samples) : Finset (Entry Proof) :=
  l ∪ xs.image (response P (fit n pos xs y))

theorem twin_mono {n : ℕ} {r : Root} {l m : Finset (Entry Proof)}
    (sub : l ⊆ m) (bad : twin P n r l) : twin P n r m := by
  obtain ⟨p, hp, q, hq, ok⟩ := bad
  exact ⟨p, sub hp, q, sub hq, ok⟩

theorem decode (n : ℕ) (pos : 0 < n) (r : Root) (l : Finset (Entry Proof))
    (xs : Finset F) (y : F → Samples) (many : n ≤ xs.card)
    (ok : authentic P n r l xs y)
    (single : ¬ twin P n r (extended P n pos l xs y))
    (interpolates : ¬ rebind P n pos r l xs y) :
    P.commit (fit n pos xs y) = r ∧ ∀ x ∈ xs, (fit n pos xs y).atPoint x = y x := by
  have same : P.commit (fit n pos xs y) = r := by
    by_contra ne
    exact interpolates ⟨(first_card ..).trans (min_eq_left many),
      fun x hx => ok x (first_subset n xs hx), ne⟩
  refine ⟨same, ?_⟩
  intro x hx
  obtain ⟨π, hπ, valid⟩ := ok x hx
  have honest := opens_response P (fit n pos xs y) x
  rw [same] at honest
  by_contra ne
  exact single ⟨_, Finset.mem_union_right _ (Finset.mem_image_of_mem _ hx),
    _, Finset.mem_union_left _ hπ, rfl, fun eq => ne (congrArg (fun p => p.2.1) eq),
    honest, valid⟩

theorem image_eq (L : Grid →ₗ[F] Image) (r : Root) (V : Image) (π : Link)
    (m : Rows Width) (same : P.commit m = r) (cert : P.verifyMap L r V π = true)
    (unique : ¬ differentImage P L r V π (L m.grid) (P.link L m)) :
    L m.grid = V := by
  have honest := P.completeMap L m
  rw [same] at honest
  exact (Classical.byContradiction fun ne => unique ⟨ne, cert, honest⟩ : V = L m.grid).symm

end PCS

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.opens
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.twin
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.authentic
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.rebind
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.differentImage
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.response
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.opens_response
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.extended
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.twin_mono
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.decode
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.image_eq
