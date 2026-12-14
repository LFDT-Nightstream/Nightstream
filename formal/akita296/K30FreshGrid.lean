import K30RawDirect
import K30FreshCode

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

abbrev F := ZMod Params.v1Modulus
abbrev R := NegaQ Params.v1Modulus 64
abbrev Height := 512
abbrev Width := 2 ^ 16
abbrev Grid := Fin Height → Fin Width → F
abbrev Image := Fin 17 → R
abbrev Key := Matrix (Fin 17) (Fin (2 ^ 19)) R

def node : Fin Width ↪ F where
  toFun j := (j.val : F)
  inj' := by
    intro i j eq
    have lt (k : Fin Width) : k.val < Params.v1Modulus := k.isLt.trans_le (by decide)
    apply Fin.ext
    simpa only [ZMod.val_natCast_of_lt (lt i), ZMod.val_natCast_of_lt (lt j)] using
      (congrArg ZMod.val eq)

def coord : Fin (2 ^ 19) × Fin 64 ≃ Fin Height × Fin Width :=
  finProdFinEquiv.trans (@finProdFinEquiv Height Width).symm

def grid (v : Unmix.Vector) : Grid := fun i j =>
  let p := coord.symm (i,j)
  Nega.cf F 64 (v p.1) p.2

def flatten (t : Grid) : Unmix.Vector := fun i =>
  (Nega.cf F 64).symm (fun j => t (coord (i,j)).1 (coord (i,j)).2)

theorem flatten_grid (v : Unmix.Vector) : flatten (grid v) = v := by
  funext i
  apply (Nega.cf F 64).injective
  funext j
  simp only [flatten, LinearEquiv.apply_symm_apply, grid, Prod.mk.eta,
    Equiv.symm_apply_apply]

theorem grid_flatten (t : Grid) : grid (flatten t) = t := by
  funext i j
  simp only [grid, flatten, LinearEquiv.apply_symm_apply, Prod.mk.eta,
    Equiv.apply_symm_apply]

def pack : Grid ≃ₗ[F] Unmix.Vector where
  toFun := flatten
  invFun := grid
  left_inv := grid_flatten
  right_inv := flatten_grid
  map_add' x y := by
    funext i
    apply (Nega.cf F 64).injective
    simp only [Pi.add_apply, flatten, map_add, LinearEquiv.apply_symm_apply]
    rfl
  map_smul' c x := by
    funext i
    apply (Nega.cf F 64).injective
    simp only [Pi.smul_apply, flatten, map_smul, LinearEquiv.apply_symm_apply, RingHom.id_apply]
    rfl

def project (A : Key) (t : Grid) : Image := A *ᵥ pack t

theorem project_linear (A : Key) : IsLinearMap F (project A) where
  map_add _ _ := by unfold project; rw [map_add, Matrix.mulVec_add]
  map_smul _ _ := by unfold project; rw [map_smul, Matrix.mulVec_smul]

theorem ternary_iff (x : F) : Code.ternary x ↔ cabs x ≤ 1 := by
  constructor
  · rintro (rfl | rfl | rfl)
    · rw [cabs_zero]
      exact Nat.zero_le _
    · exact cabs_one_le
    · rw [cabs_neg]
      exact cabs_one_le
  · intro h
    unfold cabs at h
    have e := ZMod.coe_valMinAbs x
    have t : x.valMinAbs = 0 ∨ x.valMinAbs = 1 ∨ x.valMinAbs = -1 := by omega
    rcases t with t | t | t <;> rw [t] at e <;> simp [Code.ternary, ← e]

theorem short_grid (v : Unmix.Vector) :
    (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ↔
      ∀ i j, Code.ternary (grid v i j) := by
  rw [NormModel.vecNorm_le_iff]
  simp only [negaNorm_norm, negaInfNorm_le_iff, ternary_iff]
  constructor
  · exact fun h i j => h _ _
  · intro h i j
    simpa only [grid, Prod.mk.eta, Equiv.symm_apply_apply] using
      h (coord (i,j)).1 (coord (i,j)).2

theorem short_pack (t : Grid) :
    (negaNorm Params.v1Modulus 64).vecNorm (pack t) ≤ 1 ↔
      ∀ i j, Code.ternary (t i j) := by
  change (negaNorm Params.v1Modulus 64).vecNorm (flatten t) ≤ 1 ↔ _
  rw [short_grid, grid_flatten]

variable (a : Application) (seed : List UInt8)

def key : Key := (a.lane seed).key.map RqC.toRq

def target (fresh : (a.lane seed).types.Fresh) : Image :=
  fun i => RqC.toRq (fresh.1 i)

def Short (V : Image) (v : Unmix.Vector) : Prop :=
  (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧ key a seed *ᵥ v = V

theorem short_iff (f : FoldClaim (a.lane seed).types) (v : Unmix.Vector) :
    Short a seed (target a seed f.fresh) v ↔
      Raw.ShortFresh a seed (Raw.input a seed f).pre v := Iff.rfl

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.node
#audit_axioms ProtogaLattice.Akita.K30.Fresh.coord
#audit_axioms ProtogaLattice.Akita.K30.Fresh.grid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.flatten
#audit_axioms ProtogaLattice.Akita.K30.Fresh.flatten_grid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.grid_flatten
#audit_axioms ProtogaLattice.Akita.K30.Fresh.pack
#audit_axioms ProtogaLattice.Akita.K30.Fresh.project
#audit_axioms ProtogaLattice.Akita.K30.Fresh.project_linear
#audit_axioms ProtogaLattice.Akita.K30.Fresh.key
#audit_axioms ProtogaLattice.Akita.K30.Fresh.target
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Short
#audit_axioms ProtogaLattice.Akita.K30.Fresh.short_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ternary_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.short_grid
#audit_axioms ProtogaLattice.Akita.K30.Fresh.short_pack
