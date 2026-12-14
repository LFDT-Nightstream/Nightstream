import K30FreshProtocol
import Mathlib.Data.Finset.Sort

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

open Polynomial

structure Rows (n : ℕ) where
  polynomials : Fin Height → F[X]
  small : ∀ i, (polynomials i).natDegree < n

def Rows.atPoint {n : ℕ} (w : Rows n) (x : F) : Samples :=
  fun i => (w.polynomials i).eval x

def Rows.grid (w : Rows Width) : Grid := fun i j => w.atPoint (node j) i

def main (w : Word) : Rows Width :=
  ⟨fun i => (w i).main, fun i => (w i).main_lt⟩

def aux (w : Word) : Rows (2 * Width) :=
  ⟨fun i => (w i).quotient, fun i => (w i).quotient_lt⟩

def join (m : Rows Width) (q : Rows (2 * Width)) : Word := fun i =>
  ⟨m.polynomials i, q.polynomials i, m.small i, q.small i⟩

theorem grid_main (w : Word) : (main w).grid = columns w := rfl

theorem sample_join (m : Rows Width) (q : Rows (2 * Width)) (x : F) :
    sample (join m q) x = (m.atPoint x, q.atPoint x) := rfl

def projection (A : Key) : Grid →ₗ[F] Image :=
  IsLinearMap.mk' (project A) (project_linear A)

theorem projection_eq (A : Key) (t : Grid) : projection A t = project A t := by
  unfold projection
  exact IsLinearMap.mk'_apply (project_linear A) t

section

local instance fieldOrder : LinearOrder F := LinearOrder.lift' ZMod.val (ZMod.val_injective _)

def first (n : ℕ) (xs : Finset F) : Finset F :=
  ((xs.sort (· ≤ ·)).take n).toFinset

theorem first_subset (n : ℕ) (xs : Finset F) : first n xs ⊆ xs := by
  intro x hx
  exact (Finset.mem_sort _).mp (List.mem_of_mem_take (List.mem_toFinset.mp hx))

theorem first_card (n : ℕ) (xs : Finset F) : (first n xs).card = min n xs.card := by
  unfold first
  rw [List.toFinset_card_of_nodup, List.length_take, Finset.length_sort]
  exact (Finset.sort_nodup _ _).sublist (List.take_sublist _ _)

end

def fit (n : ℕ) (pos : 0 < n) (xs : Finset F) (y : F → Samples) : Rows n where
  polynomials := interpolate (first n xs) y
  small i := by
    by_cases hz : interpolate (first n xs) y i = 0
    · simpa only [hz, natDegree_zero] using pos
    apply (natDegree_lt_iff_degree_lt hz).mpr
    have h := Lagrange.degree_interpolate_lt (s := first n xs) (fun x => y x i) (Set.injOn_id _)
    exact h.trans_le (WithBot.coe_le_coe.mpr ((first_card n xs).le.trans (min_le_left _ _)))

theorem fit_at (n : ℕ) (pos : 0 < n) (xs : Finset F) (y : F → Samples)
    (x : F) (hx : x ∈ first n xs) : (fit n pos xs y).atPoint x = y x :=
  funext fun i => Lagrange.eval_interpolate_at_node (fun t => y t i) (Set.injOn_id _) hx

structure Commitment (Root Proof Link : Type) where
  commit : {n : ℕ} → Rows n → Root
  prove : {n : ℕ} → Rows n → F → Proof
  verify : ℕ → Root → F → Samples → Proof → Bool
  complete : ∀ {n} (w : Rows n) x, verify n (commit w) x (w.atPoint x) (prove w x) = true
  link : (Grid →ₗ[F] Image) → Rows Width → Link
  verifyMap : (Grid →ₗ[F] Image) → Root → Image → Link → Bool
  completeMap : ∀ L w, verifyMap L (commit w) (L w.grid) (link L w) = true

abbrev Roots (Root Link : Type) := Root × Root × Link

variable {Root Proof Link : Type} (P : Commitment Root Proof Link)

def test : Test (Roots Root Link) (Proof × Proof) where
  commit A w := (P.commit (main w), P.commit (aux w), P.link (projection A) (main w))
  prove _ w x := (P.prove (main w) x, P.prove (aux w) x)
  check A V r x y p :=
    P.verify Width r.1 x y.1 p.1 && P.verify (2 * Width) r.2.1 x y.2 p.2 &&
    P.verifyMap (projection A) r.1 V r.2.2
  complete A w x := by
    have map := P.completeMap (projection A) (main w)
    rw [projection_eq, grid_main] at map
    exact Bool.and_eq_true_iff.mpr
      ⟨Bool.and_eq_true_iff.mpr ⟨P.complete (main w) x, P.complete (aux w) x⟩, map⟩

end PCS

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.Rows
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.Rows.atPoint
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.Rows.grid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.main
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.aux
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.join
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.grid_main
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.sample_join
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.projection
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.projection_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.first
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.first_subset
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.first_card
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.fit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.fit_at
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.Commitment
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.test
