import K30RomAjtaiFrame

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 390000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Origin

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Block := Fin (2 ^ 19)

def EmptyBase (v : Unmix.Vector) : Prop :=
  ∀ (j : Block) (t : Fin 64), 1353 ≤ 64*j.val+t.val → 64*j.val+t.val < 45961 →
    Nega.cf Fresh.F 64 (v j) t = 0

def outside (j : Block) : Prop := j.val < 21 ∨ 718 < j.val

def key (A : Fresh.Key) : Fresh.Key :=
  Matrix.of fun i j => if outside j then A i j else 0

def margin (v : Unmix.Vector) : Fresh.R :=
  (Nega.cf Fresh.F 64).symm fun t => Nega.cf Fresh.F 64 (v (if t.val < 9 then 21 else 718)) t

def left (e : Fresh.R) : Fresh.R :=
  (Nega.cf Fresh.F 64).symm fun t => if t.val < 9 then Nega.cf Fresh.F 64 e t else 0

def right (e : Fresh.R) : Fresh.R :=
  (Nega.cf Fresh.F 64).symm fun t => if t.val < 9 then 0 else Nega.cf Fresh.F 64 e t

def shift (A : Fresh.Key) (V : Fresh.Image) (e : Fresh.R) : Fresh.Image :=
  fun i => V i - (A i 21 * left e + A i 718 * right e)

def restore (e : Fresh.R) (v : Unmix.Vector) : Unmix.Vector :=
  fun j => if outside j then v j else
    if j = 21 then left e else if j = 718 then right e else 0

variable (A : Fresh.Key) (V : Fresh.Image) (e : Fresh.R) (v : Unmix.Vector)

theorem empty : EmptyBase (restore e v) := by
  have edge₁ : (21 : Block).val = 21 := rfl
  have edge₂ : (718 : Block).val = 718 := rfl
  intro j t lo hi
  have h : ¬ outside j := by unfold outside; omega
  rw [restore, ite_eq_right h]
  split
  · subst j
    simp only [left, LinearEquiv.apply_symm_apply, ite_eq_right (by omega : ¬ t.val < 9)]
  split
  · subst j
    simp only [right, LinearEquiv.apply_symm_apply, ite_eq_left (by omega : t.val < 9)]
  simp

theorem original (h : EmptyBase v) : restore (margin v) v = v := by
  have edge₁ : (21 : Block).val = 21 := rfl
  have edge₂ : (718 : Block).val = 718 := rfl
  funext j
  by_cases out : outside j
  · exact ite_eq_left out
  apply (Nega.cf Fresh.F 64).injective
  funext t
  rw [restore, ite_eq_right out]
  unfold outside at out
  split
  · subst j
    by_cases low : t.val < 9
    · simp [left, margin, low]
    · simp [left, low, h 21 t (by omega) (by omega)]
  split
  · subst j
    by_cases low : t.val < 9
    · simp [right, low, h 718 t (by omega) (by omega)]
    · simp [right, margin, low]
  simp [h j t (by omega) (by omega)]

theorem moves :
    A *ᵥ restore e v = key A *ᵥ v + (fun i => A i 21 * left e + A i 718 * right e) := by
  let w : Unmix.Vector := fun j => if outside j then v j else 0
  have split : restore e v = w + (Pi.single 21 (left e) + Pi.single 718 (right e)) := by
    funext j
    by_cases low : j = 21
    · subst j
      simp [restore, w, outside]
    by_cases high : j = 718
    · subst j
      simp [restore, w, outside]
    simp [restore, w, low, high]
  have eq : A *ᵥ w = key A *ᵥ v := by
    funext i
    simp only [Matrix.mulVec, dotProduct]
    apply Finset.sum_congr rfl
    intro j _
    by_cases out : outside j <;> simp [w, key, out]
  rw [split, Matrix.mulVec_add, Matrix.mulVec_add, eq, Matrix.mulVec_single, Matrix.mulVec_single]
  rfl

theorem recovers (he : negaInfNorm e ≤ 1) (ok : Fresh.solves (key A) (shift A V e) v) :
    Fresh.solves A V (restore e v) := by
  refine ⟨(negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr ?_, ?_⟩
  · intro j
    unfold restore
    split
    · exact (negaNorm Params.v1Modulus 64).vecNorm_le_iff.mp ok.1 j
    rw [negaNorm_norm, negaInfNorm_le_iff]
    intro t
    have small := negaInfNorm_le_iff.mp he t
    split_ifs <;> by_cases low : t.val < 9 <;> simp [left, right, low, cabs_zero, small]
  · rw [moves, ok.2]
    exact sub_add_cancel V _

theorem supports (zero : EmptyBase v) (ok : Fresh.solves A V v) :
    negaInfNorm (margin v) ≤ 1 ∧ Fresh.solves (key A) (shift A V (margin v)) v := by
  refine ⟨negaInfNorm_le_iff.mpr ?_, ok.1, ?_⟩
  · intro t
    have bound := (negaNorm Params.v1Modulus 64).vecNorm_le_iff.mp ok.1
      (if t.val < 9 then 21 else 718)
    rw [negaNorm_norm, negaInfNorm_le_iff] at bound
    simp only [margin, LinearEquiv.apply_symm_apply]
    exact bound t
  · have eq := moves A (margin v) v
    rw [original v zero, ok.2] at eq
    exact eq_sub_of_add_eq eq.symm

end
end ProtogaLattice.Akita.K30.Change.Rom.Origin

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.Block
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.EmptyBase
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.outside
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.key
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.margin
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.left
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.right
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.shift
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.restore
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.empty
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.original
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.moves
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.recovers
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.supports
