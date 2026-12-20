import ProtogaLattice.Proofs.Compression.Batch.Affine

/-! # Finding a short collision using only the matrix and the sampled openings -/

namespace ProtogaLattice.RoK.Batch

open Math Relations
open scoped Classical

noncomputable section

variable {α F R : Type} {d w κ B m : ℕ}

def scan (test : α → Prop) (fallback : α) (xs : List α) : α :=
  xs.foldr (fun x next => if test x then x else next) fallback

theorem scan_spec {test : α → Prop} {xs : List α} (fallback : α)
    (hit : ∃ x ∈ xs, test x) : test (scan test fallback xs) := by
  induction xs with
  | nil => simp at hit
  | cons x xs ih =>
    by_cases hx : test x
    · simp [scan,hx]
    · have h : ∃ y ∈ xs, test y := by simpa [hx] using hit
      simpa [scan,hx] using ih h

variable [Field F] [CommRing R] [Algebra F R] [NeZero d]
  (N : NormModel R) (A : Matrix (Fin κ) (Fin w) R) (U D : Fin κ → R)
  (T : Fin m → Sample R w d)

def fallback := if h : 0 < m then T ⟨0,h⟩ else ⟨0,0⟩

def pick (test : Sample R w d → Prop) :=
  scan test (fallback T) (List.ofFn T)

theorem pick_spec {test : Sample R w d → Prop} (hit : ∃ i, test (T i)) :
    test (pick T test) := by
  obtain ⟨i,hi⟩ := hit
  exact scan_spec _ ⟨_, List.mem_ofFn.mpr ⟨i,rfl⟩, hi⟩

def first (F : Type) [Field F] [Algebra F R] (B : ℕ) :=
  pick T (Opens N A U D F B)

def second (F : Type) [Field F] [Algebra F R] (B : ℕ) :=
  let u := first N A U D T F B
  pick T fun v => Opens N A U D F B v ∧ v.1 ≠ u.1

def third (F : Type) [Field F] [Algebra F R] (B : ℕ) :=
  let u := first N A U D T F B
  let v := second N A U D T F B
  pick T fun z => Opens N A U D F B z ∧ discrepancy F u v z ≠ 0

def kernel (F : Type) [Field F] [Algebra F R] (B : ℕ) :=
  discrepancy F (first N A U D T F B) (second N A U D T F B) (third N A U D T F B)

def intercept (F : Type) [Field F] [Algebra F R] (B : ℕ) :=
  let u := first N A U D T F B
  let v := second N A U D T F B
  origin (point F u.1) (point F v.1) u.2 v.2

def read (F : Type) [Field F] [Algebra F R] (B : ℕ) :=
  let u := first N A U D T F B
  let v := second N A U D T F B
  slope (point F u.1) (point F v.1) u.2 v.2

theorem readback (inj : Function.Injective (point F (d := d)))
    (many : ∀ a, ∃ i, Opens N A U D F B (T i) ∧ (T i).1 ≠ a)
    (no : ¬IsMSISSolution N A (8*d*B) (kernel N A U D T F B)) (i : Fin m)
    (ok : Opens N A U D F B (T i)) :
    (T i).2 = intercept N A U D T F B + point F (T i).1 • read N A U D T F B := by
  let u := first N A U D T F B
  let v := second N A U D T F B
  have hu : Opens N A U D F B u := pick_spec T ⟨i,ok⟩
  have hv : Opens N A U D F B v ∧ v.1 ≠ u.1 :=
    pick_spec T (test := fun s => Opens N A U D F B s ∧ s.1 ≠ u.1) (many u.1)
  apply on_line _ _ _ _ _ _ (inj.ne hv.2)
  by_contra off
  have hz : Opens N A U D F B (third N A U D T F B) ∧
      discrepancy F u v (third N A U D T F B) ≠ 0 :=
    pick_spec T (test := fun z => Opens N A U D F B z ∧ discrepancy F u v z ≠ 0) ⟨i,ok,off⟩
  exact no (discrepancy_solution N A U D hu hv.1 hz.1 hz.2)

end

end ProtogaLattice.RoK.Batch
