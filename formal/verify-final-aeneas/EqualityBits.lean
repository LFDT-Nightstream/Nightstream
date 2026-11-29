import Aeneas

open Aeneas Aeneas.Std

namespace Nightstream.BlockEquality

theorem cube (n : Usize) :
    n.val ≤ 2^(UScalar.cast .Usize
      (U32.wrapping_sub core.num.Usize.BITS (core.num.Usize.leading_zeros (core.num.Usize.saturating_sub n 1#usize)))).val := by
  let m := core.num.Usize.saturating_sub n 1#usize
  let b := UScalarTy.Usize.numBits
  have length (u : Usize) : u.val < 2^b := by
    have h := u.hSize
    rw [UScalar.size_def] at h
    exact h
  have mv : m.val = n.val - 1 := by
    change ((BitVec.ofNat b (max 0 (n.val - 1))).toNat) = _
    rw [BitVec.toNat_ofNat, Nat.zero_max, Nat.mod_eq_of_lt]
    exact Nat.lt_of_le_of_lt (Nat.sub_le ..) (length n)
  have bw : b < 2^32 := by
    unfold b
    rw [UScalarTy.Usize_numBits_eq]
    rcases System.Platform.numBits_eq with h | h <;> rw [h] <;> decide
  have platform : System.Platform.numBits = b := by simp [b]
  have mod32 : UScalar.size .U32 = 2^32 := by rw [UScalar.size_def]; rfl
  have bits : core.num.Usize.BITS.val = b := by simp [core.num.Usize.BITS, b]
  have z (t : Usize) : (core.num.Usize.leading_zeros t).val =
      if t.val = 0 then b else b - Nat.log 2 t.val - 1 := by
    change (BitVec.ofNat 32 (Aeneas.Std.BitVec.leadingZeros t.bv)).toNat = _
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt]
    · unfold Aeneas.Std.BitVec.leadingZeros
      split
      next h =>
        have v : t.val = 0 := by change t.bv.toNat = 0; rw [h]; rfl
        rw [ite_eq_left v]
        exact platform
      next h =>
        have v : t.val ≠ 0 := by
          intro eq; apply h; exact BitVec.eq_of_toNat_eq eq
        rw [ite_eq_right v]; rfl
    · unfold Aeneas.Std.BitVec.leadingZeros
      split <;> omega
  change n.val ≤ 2^(UScalar.cast .Usize (U32.wrapping_sub core.num.Usize.BITS (core.num.Usize.leading_zeros m))).val
  rw [U32.cast_Usize_val_eq, U32.wrapping_sub_val_eq, bits, z, mod32]
  by_cases h : m.val = 0
  · rw [ite_eq_left h]
    rw [show b + (2^32 - b) = 2^32 by omega, Nat.mod_self]
    omega
  · rw [ite_eq_right h]
    have log : Nat.log 2 m.val < b := Nat.log_lt_of_lt_pow h (length m)
    change n.val ≤ 2 ^ ((b + (2^32 - (b - Nat.log 2 m.val - 1))) % 2^32)
    rw [show b + (2^32 - (b - Nat.log 2 m.val - 1)) = (Nat.log 2 m.val + 1) + 2^32 by omega,
      Nat.add_mod_right, Nat.mod_eq_of_lt (by omega : Nat.log 2 m.val + 1 < 2^32)]
    have bound := Nat.lt_pow_succ_log_self (b := 2) (by decide) m.val
    omega

end Nightstream.BlockEquality
