import Aeneas

open Aeneas Aeneas.Std Result

namespace Nightstream.RowWeight

private theorem shiftCast (s : Usize) (h : s.val < UScalarTy.Usize.numBits) :
    (UScalar.cast .U32 s).val = s.val := by
  rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt]
  change s.val < 2^32
  rw [UScalarTy.Usize_numBits_eq] at h
  rcases System.Platform.numBits_eq with bits | bits <;> rw [bits] at h <;> omega

theorem highIndex (row bits : Usize) (h : bits.val < UScalarTy.Usize.numBits) :
    (row.wrapping_shr (UScalar.cast .U32 bits)).val = row.val / 2^bits.val := by
  change (row.wrapping_shr _).bv.toNat = _
  rw [Usize.wrapping_shr_bv_eq]
  change (row.bv >>> ((UScalar.cast .U32 bits).val % UScalarTy.Usize.numBits)).toNat = _
  rw [shiftCast _ h, Nat.mod_eq_of_lt h, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  rfl

theorem lowIndex (row bits : Usize) (h : bits.val < UScalarTy.Usize.numBits) :
    (row &&& Usize.wrapping_sub (Usize.wrapping_shl 1#usize (UScalar.cast .U32 bits)) 1#usize).val = row.val % 2^bits.val := by
  have small : 2 ^ bits.val < UScalar.size .Usize := by
    rw [UScalar.size_def]
    exact Nat.pow_lt_pow_right (by decide : 1 < 2) h
  have shift : (Usize.wrapping_shl 1#usize (UScalar.cast .U32 bits)).val = 2^bits.val := by
    change (Usize.wrapping_shl 1#usize (UScalar.cast .U32 bits)).bv.toNat = _
    rw [Usize.wrapping_shl_bv_eq]
    change ((1#usize).bv <<< ((UScalar.cast .U32 bits).val % UScalarTy.Usize.numBits)).toNat = _
    rw [shiftCast _ h, Nat.mod_eq_of_lt h, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
    rw [show (1#usize).bv.toNat = 1 by rfl, one_mul, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) h)]
  let mask : Usize := Usize.wrapping_sub (Usize.wrapping_shl 1#usize (UScalar.cast .U32 bits)) 1#usize
  have maskVal : mask.val = 2^bits.val - 1 := by
    unfold mask
    rw [Usize.wrapping_sub_val_eq, shift]
    have pos : 0 < 2^bits.val := by positivity
    change (2^bits.val + (UScalar.size .Usize - 1)) % UScalar.size .Usize = _
    rw [show 2^bits.val + (UScalar.size .Usize - 1) = (2^bits.val-1) + UScalar.size .Usize by omega,
      Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  change (row.bv &&& mask.bv).toNat = _
  rw [BitVec.toNat_and]
  change row.val &&& mask.val = _
  rw [maskVal, Nat.and_two_pow_sub_one_eq_mod]

end Nightstream.RowWeight
