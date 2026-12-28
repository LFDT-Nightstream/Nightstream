import tests.Whiteout.ForkProcedure

/-! # Base-ring scalars and coordinates of extension-ring outputs -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

abbrev ExtRing := Nega E 64

def baseMap : ChallengeRing →+* ExtRing where
  toFun a := (Nega.cf E 64).symm fun k => algebraMap (ZMod Q) E (Nega.cf (ZMod Q) 64 a k)
  map_zero' := by
    apply (Nega.cf E 64).injective
    funext k
    simp
  map_one' := by
    apply (Nega.cf E 64).injective
    funext k
    simp only [LinearEquiv.apply_symm_apply, Nega.cf_one]
    split <;> simp
  map_add' a b := by
    apply (Nega.cf E 64).injective
    funext k
    simp
  map_mul' a b := by
    apply (Nega.cf E 64).injective
    funext k
    simp only [LinearEquiv.apply_symm_apply, Nega.cf_mul_eq_sum_negaSign, map_sum,
      map_mul, map_intCast]

theorem cf_baseMap (a : ChallengeRing) (k : Fin 64) :
    Nega.cf E 64 (baseMap a) k = algebraMap (ZMod Q) E (Nega.cf (ZMod Q) 64 a k) := by
  simp [baseMap]

theorem baseMap_injective : Function.Injective baseMap := by
  intro a b h
  apply (Nega.cf (ZMod Q) 64).injective
  funext k
  apply (algebraMap (ZMod Q) E).injective
  rw [← cf_baseMap, ← cf_baseMap, h]

abbrev baseModule : Module ChallengeRing ExtRing := Module.compHom ExtRing baseMap

attribute [local instance] baseModule

theorem base_smul (a : ChallengeRing) (x : ExtRing) : a • x = baseMap a * x := rfl

private theorem coord_mul (a : ZMod Q) (x : E) (z : ℤ) (i : Fin 2) :
    Fq2.coordEquiv (algebraMap (ZMod Q) E a * x * (z : E)) i =
      a * Fq2.coordEquiv x i * (z : ZMod Q) := by
  rw [← Algebra.smul_def, mul_comm, ← zsmul_eq_mul, map_zsmul, map_smul,
    Pi.smul_apply, Pi.smul_apply, zsmul_eq_mul, smul_eq_mul, mul_comm]

def project (i : Fin 2) : ExtRing →ₗ[ChallengeRing] ChallengeRing where
  toFun x := (Nega.cf (ZMod Q) 64).symm fun k => Fq2.coordEquiv (Nega.cf E 64 x k) i
  map_add' x y := by
    apply (Nega.cf (ZMod Q) 64).injective
    funext k
    simp
  map_smul' a x := by
    apply (Nega.cf (ZMod Q) 64).injective
    funext k
    simp only [RingHom.id_apply, base_smul, smul_eq_mul, LinearEquiv.apply_symm_apply,
      Nega.cf_mul_eq_sum_negaSign, cf_baseMap, map_sum, Finset.sum_apply, coord_mul]

theorem cf_project (i : Fin 2) (x : ExtRing) (k : Fin 64) :
    Nega.cf (ZMod Q) 64 (project i x) k = Fq2.coordEquiv (Nega.cf E 64 x k) i := by
  simp [project]

theorem project_ext {x y : ExtRing} (h : ∀ i, project i x = project i y) : x = y := by
  apply (Nega.cf E 64).injective
  funext k
  apply Fq2.coordEquiv.injective
  funext i
  rw [← cf_project, ← cf_project, h]

theorem cf_zero_of_project {x : ExtRing} {k : Fin 64}
    (h : ∀ i, Nega.cf (ZMod Q) 64 (project i x) k = 0) : Nega.cf E 64 x k = 0 := by
  apply Fq2.coordEquiv.injective
  funext i
  rw [← cf_project, h, map_zero, Pi.zero_apply]

end
end Whiteout.Native
