import ProtogaLattice.Proofs.Compression.Batch.Check
import ProtogaLattice.Proofs.Compression.Batch.Tests

/-! # Agreement across different masks of the same committed row -/

namespace ProtogaLattice.RoK.Batch

open Gates Matrix Finset Math
open scoped Classical
set_option maxRecDepth 4096

abbrev Secant := Trial × Trial

namespace Secant

noncomputable section

def dx (p : Secant) : Base := point Base p.2.1 - point Base p.1.1
def dy (p : Secant) : Column := p.2.2 - p.1.2
def value (p : Secant) : Column := p.dx⁻¹ • p.dy

def Valid (M : Key) (D : Image17) (p : Secant) : Prop :=
  p.2.1 ≠ p.1.1 ∧ norm64.vecNorm p.1.2 ≤ 2^14 ∧ norm64.vecNorm p.2.2 ≤ 2^14 ∧
    M *ᵥ p.dy = p.dx • D

def cross (p q : Secant) : Column := p.dx • q.dy - q.dx • p.dy

variable {M : Key} {D : Image17} {p q : Secant}

theorem Valid.nonzero (ok : Valid M D p) : p.dx ≠ 0 :=
  sub_ne_zero.mpr ((point_injective (by decide)).ne ok.1)

theorem Valid.opens (ok : Valid M D p) : M *ᵥ p.value = D := by
  rw [value,mulVec_smul,ok.2.2.2,inv_smul_smul₀ ok.nonzero]

theorem from_openings {U : Image17} (ne : p.2.1 ≠ p.1.1)
    (a : Opens norm64 M U D Base (2^14) p.1) (b : Opens norm64 M U D Base (2^14) p.2) :
    Valid M D p := by
  refine ⟨ne,a.1,b.1,?_⟩
  rw [dy,mulVec_sub,b.2,a.2,add_sub_add_left_eq_sub,← sub_smul]
  rfl

theorem kernel (a : Valid M D p) (b : Valid M D q) (nz : cross p q ≠ 0) :
    Wins M (cross p q) := by
  refine ⟨nz,?_,?_⟩
  · rw [cross,mulVec_sub,mulVec_smul,mulVec_smul,a.2.2.2,b.2.2.2,smul_comm,sub_self]
  · exact (norm64.vecNorm_sub_le _ _).trans
      (Nat.add_le_add (difference_bound norm64 Base p.2.1 p.1.1 _ _ b.2.2.1 b.2.1)
        (difference_bound norm64 Base q.2.1 q.1.1 _ _ a.2.2.1 a.2.1))

theorem agree (a : Valid M D p) (b : Valid M D q) (no : ¬Wins M (cross p q)) :
    p.value = q.value := by
  have eq : p.dx • q.dy = q.dx • p.dy :=
    sub_eq_zero.mp (Classical.byContradiction fun nz => no (kernel a b nz))
  have h := congrArg (fun x => q.dx⁻¹ • (p.dx⁻¹ • x)) eq
  rw [inv_smul_smul₀ a.nonzero,smul_comm p.dx⁻¹,inv_smul_smul₀ b.nonzero] at h
  exact h.symm

variable (M : Key) (U D : Image17) {m : ℕ} (T : Fin m → Trial)

def take : Secant :=
  (first norm64 M U D T Base (2^14),second norm64 M U D T Base (2^14))

theorem take_valid (many : ∀ a, ∃ l, Opens norm64 M U D Base (2^14) (T l) ∧ (T l).1 ≠ a) :
    Valid M D (take M U D T) := by
  let u := first norm64 M U D T Base (2^14)
  obtain ⟨i,hi,_⟩ := many 0
  have s := pick_spec T (test := fun v => Opens norm64 M U D Base (2^14) v ∧ v.1 ≠ u.1) (many u.1)
  exact from_openings s.2 (pick_spec T ⟨i,hi⟩) s.1

def choose (S : Fin 9 → Secant) : Secant :=
  scan (Valid M D) 0 ((List.finRange 9).map S)

theorem choose_valid (S : Fin 9 → Secant) (i : Fin 9) (ok : Valid M D (S i)) :
    Valid M D (choose M D S) :=
  scan_spec _ ⟨_,List.mem_map.mpr ⟨i,List.mem_finRange _,rfl⟩,ok⟩

end

end Secant
end ProtogaLattice.RoK.Batch
