import ProtogaLattice.Proofs.Compression.Batch.Degree
import ProtogaLattice.Proofs.Compression.Batch.Scan
import ProtogaLattice.Proofs.Compression.Batch.Replay

/-! # One address for a batch of masked Ajtai openings and degree-seven checks -/

namespace ProtogaLattice.RoK.Batch

open Math Relations Matrix Finset
open scoped Classical

structure Tag (R : Type) (κ r : ℕ) where
  mask : Fin r → Fin κ → R
  witness : Fin κ → R

structure Header (F R X I J : Type) [Field F] (κ r : ℕ) where
  statement : X
  checks : Fin r → I → Code F
  commitments : J → Tag R κ r

abbrev Answer (J R : Type) (r w : ℕ) := Fin r → J → Fin w → R

variable {F R X I J : Type} [Field F] [CommRing R] [Algebra F R]
  {κ w B r d m : ℕ}

def Along (P : (J → Fin w → R) → I → F) : Prop :=
  ∀ u v i, HasDegree 7 fun t : F => P (u + t • v) i

theorem point_ne_zero {q : ℕ} [Fact q.Prime] (small : d < q) (i : Fin d) :
    point (ZMod q) i ≠ 0 := by
  intro h
  have e := congrArg ZMod.val h
  rw [point, ZMod.val_natCast_of_lt (show i.val + 1 < q by omega), ZMod.val_zero] at e
  omega

variable (N : NormModel R) (A : Matrix (Fin κ) (Fin w) R)
  (allowed : X → Prop) (P : X → (J → Fin w → R) → I → F)

def Check (B : ℕ) (H : Header F R X I J κ r) (x : Draw r d) (y : Answer J R r w) : Prop :=
  allowed H.statement ∧ ∀ i,
    (∀ j, Opens N A ((H.commitments j).mask i) (H.commitments j).witness F B ⟨x i,y i j⟩) ∧
    ∀ a, P H.statement ((point F (x i))⁻¹ • y i) a =
      (H.checks i a).poly.eval (point F (x i))⁻¹

noncomputable section

variable [NeZero d] (B : ℕ) (H : Header F R X I J κ r)
  (T : Fin m → Draw r d) (Y : Fin m → Answer J R r w)

def series (i : Fin r) (j : J) (l : Fin m) : Sample R w d :=
  ⟨T l i,Y l i j⟩

def recover (i : Fin r) (j : J) :=
  read N A ((H.commitments j).mask i) (H.commitments j).witness (series T Y i j) F B

def masks (i : Fin r) (j : J) :=
  intercept N A ((H.commitments j).mask i) (H.commitments j).witness (series T Y i j) F B

def evidence (i : Fin r) (j : J) :=
  kernel N A ((H.commitments j).mask i) (H.commitments j).witness (series T Y i j) F B

theorem extract (inj : Function.Injective (point F (d := d)))
    (nz : ∀ x : Fin d, point F x ≠ 0) (deg : Along (P H.statement))
    (accept : Draw r d → Prop) (seen : ∀ l, accept (T l) → Check N A allowed P B H (T l) (Y l))
    (i : Fin r) (many : 7 < (values accept T i).card)
    (no : ∀ j, ¬IsMSISSolution N A (8*d*B) (evidence N A B H T Y i j)) :
    ∀ a, P H.statement (recover N A B H T Y i) a = 0 := by
  have line (l) (hl : accept (T l)) :
      (point F (T l i))⁻¹ • Y l i =
        recover N A B H T Y i + (point F (T l i))⁻¹ • masks N A B H T Y i := by
    have all : Y l i = masks N A B H T Y i + point F (T l i) • recover N A B H T Y i := by
      funext j
      have two (a : Fin d) : ∃ k, Opens N A ((H.commitments j).mask i)
          (H.commitments j).witness F B (series T Y i j k) ∧ (series T Y i j k).1 ≠ a := by
        obtain ⟨v,hv,ne⟩ := exists_mem_ne (show 1 < (values accept T i).card by omega) a
        obtain ⟨k,hk,rfl⟩ := mem_image.mp hv
        exact ⟨k,((seen k (mem_filter.mp hk).2).2 i).1 j, ne⟩
      exact readback N A _ _ (series T Y i j) inj two (no j) l (((seen l hl).2 i).1 j)
    rw [all,smul_add,inv_smul_smul₀ (nz _),add_comm]
  intro a
  have h := Code.at_zero (H.checks i a) (deg (recover N A B H T Y i) (masks N A B H T Y i) a)
    (fun x => (point F x)⁻¹) (inv_injective.comp inj) (values accept T i) many
  suffices eq : P H.statement (recover N A B H T Y i + (0:F) • masks N A B H T Y i) a = 0 by
    simpa using eq
  apply h
  intro x hx
  obtain ⟨l,hk,rfl⟩ := mem_image.mp hx
  have acceptl := (mem_filter.mp hk).2
  rw [← line l acceptl]
  exact ((seen l acceptl).2 i).2 a

end

end ProtogaLattice.RoK.Batch
