import tests.Whiteout.NativeLinear

/-! # Stride-four projection of balanced radix-16 pads and the mask polynomial -/

namespace Whiteout.Native
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Math FiatShamir Finset
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {n : ℕ}

-- akita-zk-common/src/pad_commit/setup.rs, radix_weights and const_op_scalar_offset.
def radix (h : Fin 32) : E :=
  (Fq2.coordEquiv (q := Q) (r := 2)).symm
    (fun k => if k.val = h.val / 16 then 16 ^ (h.val % 16) else 0)

def decodeDigits (d : Fin 32 → ZMod Q) : E :=
  ∑ h, radix h * algebraMap (ZMod Q) E (d h)

theorem decode_coordinate (d : Fin 32 → ZMod Q) (k : Fin 2) :
    Fq2.coordEquiv (decodeDigits d) k =
      ∑ h : Fin 32, if k.val = h.val / 16 then d h * 16 ^ (h.val % 16) else 0 := by
  simp only [decodeDigits,map_sum,Finset.sum_apply]
  apply sum_congr rfl
  intro h _
  rw [mul_comm,← Algebra.smul_def,map_smul,Pi.smul_apply,smul_eq_mul,radix,
    LinearEquiv.apply_symm_apply,mul_ite,mul_zero]

def padStart := 983040 + 307200 + 20736

def regularIndex (slot : ℕ) (h : Fin 32) := padStart + slot * 32 + h.val

def packedIndex (cols op : ℕ) (h : Fin 32) (t : Fin 64) :=
  padStart + cols * 256 + op * 2048 + h.val / 4 * 256 + t.val * 4 + h.val % 4

def sliceOf (cols op : ℕ) (h : Fin 32) :=
  padStart / 64 + cols * 4 + op * 32 + h.val

theorem packed_location (cols op : ℕ) (h : Fin 32) (t : Fin 64) :
    sliceIndex (packedIndex cols op h t) = sliceOf cols op h ∧
    coordinate (packedIndex cols op h t) = t := by
  rw [Fin.ext_iff]
  dsimp only [packedIndex,sliceIndex,sliceOf,coordinate,padStart]
  omega

theorem regular_location (slot : ℕ) (h : Fin 32) :
    let i := slot * 32 + h.val
    sliceIndex (regularIndex slot h) = padStart / 64 + i / 256 * 4 + i % 4 ∧
    (coordinate (regularIndex slot h)).val = i % 256 / 4 := by
  dsimp [sliceIndex,regularIndex,coordinate,padStart]
  omega

def packed (cols op : ℕ) : Term n :=
  ∑ h, times (radix h) (block (sliceOf cols op h))

def packedValue (cols op : ℕ) (s : Vec n) (t : Fin 64) :=
  decodeDigits fun h => digit s (packedIndex cols op h t)

theorem packed_coeff (cols op : ℕ) (s : Vec n) (t : Fin 64) :
    coeff t (packed cols op (1,s)) = packedValue cols op s t := by
  simp only [packed,LinearMap.sum_apply,map_sum,packedValue,decodeDigits]
  apply sum_congr rfl
  intro h _
  rw [times_apply,coeff_scalar_mul]
  have eqn := digit_eq s (packedIndex cols op h t)
  rw [(packed_location cols op h t).1,(packed_location cols op h t).2] at eqn
  rw [eqn]

def axis (j : Fin 64) : Fin 64 → E := fun t => if j = t then 1 else 0

def regular (slot : ℕ) : Term n :=
  ∑ h : Fin 32, let j := regularIndex slot h
    times (radix h) (scale (negaTwR (axis (coordinate j))) (block (sliceIndex j)))

theorem regular_ct (slot : ℕ) (s : Vec n) :
    ct (regular slot (1,s)) = decodeDigits (fun h => digit s (regularIndex slot h)) := by
  rw [regular,LinearMap.sum_apply,map_sum]
  apply sum_congr rfl
  intro h _
  let j := regularIndex slot h
  change coeff 0 (scalar (radix h) * (negaTwR (axis (coordinate j)) *
    block (sliceIndex j) (1,s))) = _
  rw [coeff_scalar_mul]
  have dot := ct_dot (axis (coordinate j)) (block (sliceIndex j) (1,s))
  simp only [axis,ite_mul,one_mul,zero_mul,Fintype.sum_ite_eq,digit_eq] at dot
  exact congrArg (radix h * ·) dot

theorem scalar_of_tail {x : ExtRing} (h : ∀ t : Fin 64, t ≠ 0 → coeff t x = 0) :
    x = scalar (ct x) := by
  apply (Nega.cf E 64).injective
  funext t
  change coeff t x = coeff t (scalar (ct x))
  rw [← mul_one (scalar _),coeff_scalar_mul]
  change _ = _ * Nega.cf E 64 1 t
  rw [Nega.cf_one]
  by_cases eq : t = 0
  · subst t; simp [ct]
  · have ne : t.val ≠ 0 := fun z => eq (Fin.ext z)
    simp [h t eq,ne]

end
end Whiteout.Native
