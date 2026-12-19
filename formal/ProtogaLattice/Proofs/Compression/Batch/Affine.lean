import Mathlib.FieldTheory.Finite.Basic
import ProtogaLattice.Proofs.Folding.SlackFold.Extract
import ProtogaLattice.Foundations.Commitments.Ajtai

/-! # Interpolation and a denominator-cleared Module-SIS witness -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Relations Matrix

variable {F R : Type} [Field F] [CommRing R] [Algebra F R]
  {d w κ B : ℕ}

def point (F : Type) [Field F] (i : Fin d) : F := (↑(i.val + 1) : F)

theorem point_injective {q : ℕ} [Fact q.Prime] (small : d < q) :
    Function.Injective (point (ZMod q) (d := d)) := by
  intro i j eq
  have h := congrArg ZMod.val eq
  rw [point,point,ZMod.val_natCast_of_lt (show i.val + 1 < q by omega),
    ZMod.val_natCast_of_lt (show j.val + 1 < q by omega)] at h
  exact Fin.ext (by omega)

section Line

variable {V : Type} [AddCommGroup V] [Module F V]
  (a b c : F) (u v z : V)

noncomputable def slope := (b - a)⁻¹ • (v - u)

noncomputable def origin := u - a • slope a b u v

def delta := (b - a) • (z - u) - (c - a) • (v - u)

theorem on_line (h : b ≠ a) (e : delta a b c u v z = 0) :
    z = origin a b u v + c • slope a b u v := by
  have hz := congrArg ((b-a)⁻¹ • ·) (sub_eq_zero.mp e)
  rw [inv_smul_smul₀ (sub_ne_zero.mpr h), smul_comm, sub_smul] at hz
  unfold origin slope
  exact sub_eq_iff_eq_add.mp hz |>.trans (by abel)

end Line

abbrev Sample (R : Type) (w d : ℕ) := Fin d × (Fin w → R)

variable (N : NormModel R) (A : Matrix (Fin κ) (Fin w) R) (U D : Fin κ → R)

def Opens (F : Type) [Field F] [Algebra F R] (B : ℕ) (s : Sample R w d) : Prop :=
  N.vecNorm s.2 ≤ B ∧ A *ᵥ s.2 = U + point F s.1 • D

def discrepancy (F : Type) [Field F] [Algebra F R] (u v z : Sample R w d) :=
  delta (point F u.1) (point F v.1) (point F z.1)
    u.2 v.2 z.2

theorem difference_bound (F : Type) [Field F] [Algebra F R] (x y : Fin d) (u v : Fin w → R)
    (hu : N.vecNorm u ≤ B) (hv : N.vecNorm v ≤ B) :
    N.vecNorm ((point F x - point F y) • (u - v)) ≤ 4*d*B := by
  have h : N.vecNorm (u-v) ≤ 2*B :=
    (N.vecNorm_sub_le _ _).trans (by omega)
  have one (i : Fin d) : N.vecNorm (point F i • (u-v)) ≤ d*(2*B) := by
    rw [← algebraMap_smul R, point, map_natCast]
    exact (vecNorm_natCast_smul_le _ _).trans (Nat.mul_le_mul i.isLt h)
  rw [sub_smul]
  exact (N.vecNorm_sub_le _ _).trans
    ((Nat.add_le_add (one x) (one y)).trans (by rw [show d*(2*B)+d*(2*B) = 4*d*B by ring]))

theorem discrepancy_solution {u v z : Sample R w d}
    (hu : Opens N A U D F B u) (hv : Opens N A U D F B v) (hz : Opens N A U D F B z)
    (ne : discrepancy F u v z ≠ 0) :
    IsMSISSolution N A (8*d*B) (discrepancy F u v z) := by
  refine ⟨ne, ?_, ?_⟩
  · unfold discrepancy delta
    rw [mulVec_sub, mulVec_smul, mulVec_smul, mulVec_sub, mulVec_sub, hz.2, hv.2, hu.2,
      add_sub_add_left_eq_sub, add_sub_add_left_eq_sub, ← sub_smul, ← sub_smul, smul_comm,
      sub_self]
  · refine (N.vecNorm_sub_le _ _).trans ?_
    refine (Nat.add_le_add (difference_bound N F _ _ _ _ hz.1 hu.1)
      (difference_bound N F _ _ _ _ hv.1 hu.1)).trans ?_
    rw [show 4*d*B + 4*d*B = 8*d*B by ring]

end ProtogaLattice.RoK.Batch
