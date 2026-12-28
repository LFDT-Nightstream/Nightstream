import tests.Whiteout.NativeBase

/-! # Native ring linear forms on the homogeneous Group 0 witness -/

namespace Whiteout.Native
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

abbrev Vec (n : ℕ) := Fin n → ChallengeRing
abbrev Input (n : ℕ) := ChallengeRing × Vec n
abbrev Term (n : ℕ) := Input n →ₗ[ChallengeRing] ExtRing
abbrev Quad (n : ℕ) := Input n →ₗ[ChallengeRing] Term n

def coeff (i : Fin 64) : ExtRing →ₗ[E] E :=
  (LinearMap.proj i).comp (Nega.cf E 64).toLinearMap

def ct := coeff 0

def scalar (k : E) := algebraMap E ExtRing k

theorem coeff_scalar_mul (i : Fin 64) (k : E) (z : ExtRing) :
    coeff i (scalar k * z) = k * coeff i z := by
  rw [scalar,← Algebra.smul_def,map_smul,smul_eq_mul]

theorem ct_scalar (k : E) : ct (scalar k) = k := by
  rw [ct,← mul_one (scalar k),coeff_scalar_mul]
  change k * Nega.cf E 64 1 0 = _
  rw [Nega.cf_one]
  simp

theorem ct_dot (a : Fin 64 → E) (z : ExtRing) :
    ct (negaTwR a * z) = ∑ i, a i * coeff i z := cf_negaTwR_mul a z

variable {n : ℕ}

def block (j : ℕ) : Term n where
  toFun v := if h : j < n then baseMap (v.2 ⟨j,h⟩) else 0
  map_add' v w := by split <;> simp [*]
  map_smul' a v := by simp only [RingHom.id_apply,base_smul]; split <;> simp [*]

def unitTerm : Term n where
  toFun v := baseMap v.1
  map_add' v w := by simp
  map_smul' a v := by simp [base_smul]

def scale (k : ExtRing) (x : Term n) : Term n where
  toFun v := k * x v
  map_add' v w := by rw [map_add,mul_add]
  map_smul' a v := by rw [map_smul,RingHom.id_apply,base_smul,base_smul,mul_left_comm]

def product (x y : Term n) : Quad n where
  toFun v := scale (x v) y
  map_add' a b := by
    apply LinearMap.ext; intro t
    simp [scale,add_mul]
  map_smul' a v := by
    apply LinearMap.ext; intro t
    simp [scale,base_smul,mul_assoc]

def affine (x : Term n) : Quad n := product unitTerm x

def times (a : E) (x : Term n) : Term n := scale (scalar a) x

theorem times_apply (a : E) (x : Term n) (v : Input n) :
    times a x v = scalar a * x v := rfl

theorem product_apply (x y : Term n) (v w : Input n) :
    product x y v w = x v * y w := rfl

theorem affine_apply (x : Term n) (s : Vec n) : affine x (1,s) (1,s) = x (1,s) := by
  rw [affine,product_apply]
  change baseMap 1 * _ = _
  rw [map_one,one_mul]

theorem unit_apply (s : Vec n) : unitTerm (1,s) = 1 := map_one baseMap

def constant (k : E) : Term n := times k unitTerm

theorem constant_apply (k : E) (s : Vec n) : constant k (1,s) = scalar k := by
  rw [constant,times_apply,unit_apply,mul_one]

def sliceIndex (i : ℕ) := i / 256 * 4 + i % 4
def coordinate (i : ℕ) : Fin 64 := ⟨i / 4 % 64, by omega⟩

def digit (s : Vec n) (j : ℕ) : ZMod Q :=
  if h : sliceIndex j < n then Nega.cf (ZMod Q) 64 (s ⟨sliceIndex j,h⟩) (coordinate j) else 0

theorem digit_eq (s : Vec n) (j : ℕ) :
    coeff (coordinate j) (block (sliceIndex j) (1,s)) = algebraMap (ZMod Q) E (digit s j) := by
  change Nega.cf E 64 _ _ = _
  simp only [block,LinearMap.coe_mk,AddHom.coe_mk,digit]
  split
  · rw [cf_baseMap]
  · simp

end
end Whiteout.Native
