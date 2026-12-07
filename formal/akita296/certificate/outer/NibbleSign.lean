import NibbleLaw
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace Nibble32
open LaneMath
set_option maxHeartbeats 1900000
set_option maxRecDepth 6000
set_option exponentiation.threshold 1024
attribute [local irreducible] ones units

theorem boundedByte (x : Nat) (u : Fin 16) : Bounded 128 16 (byte x u) := by
  rw [byte_def]
  exact planeB (k:=4) (r:=4*u.val) (by have := u.isLt; omega) (by decide)

theorem positive_scalar {e i : Nat} (he : Bounded 128 16 e) (hi : i < 128) :
    Kron.digit (positive e) i = ((Kron.digit e i : Int)-8).toNat := by
  have h1 := planeB (d:=128) (x:=e) (r:=3) (k:=1) (by decide) (by decide)
  have h0 : Bounded 128 1 0 := by
    constructor
    · exact Nat.pow_pos (by decide)
    · intro i _;simp [Kron.digit]
  have h := linear (a:=7) (b:=0) h1 h0 (by decide) hi
  simp only [Nat.zero_mul, Nat.add_zero] at h
  have heq : (e >>> 3 &&& ones) = LaneMath.plane e 128 3 1 := by
    rw [LaneMath.plane,maskNat, ← ones_eq];simp
  rw [positive,heq,digit_and,h,plane_digit hi (by decide)]
  have sl := he.small i hi
  by_cases less : Kron.digit e i < 8
  · have z : Kron.digit e i / 8 = 0 := Nat.div_eq_of_lt less
    norm_num only [Nat.reducePow]
    rw [z];simp;omega
  · have z : Kron.digit e i / 2^3 = 1 := by omega
    rw [z];simp only [Nat.reducePow,Nat.reduceMod,Nat.mul_one]
    have rem : Kron.digit e i &&& 7 = Kron.digit e i % 8 := Nat.and_two_pow_sub_one_eq_mod _ 3
    omega

theorem positiveB {e : Nat} (he : Bounded 128 16 e) : Bounded 128 8 (positive e) := by
  constructor
  · exact lt_of_le_of_lt Nat.and_le_left he.fits
  · intro i hi; rw [positive_scalar he hi];have := he.small i hi;omega

theorem negative_scalar {e i : Nat} (he : Bounded 128 16 e) (hi : i < 128) :
    Kron.digit (negative e) i = (8-(Kron.digit e i : Int)).toNat := by
  have hp := positiveB he
  have ep : 8 * ones + positive e = positive e + 8 * units 128 := by rw [ones_eq,Nat.add_comm]
  have hl := coef_addB (a:=8) hp (unitsB 128) (by decide)
  have val {j} (hj : j<128) : Kron.digit (positive e + 8*units 128) j = ((Kron.digit e j : Int)-8).toNat + 8 := by
    rw [coef_add hp (unitsB 128) (by decide) hj,units_digit hj,Nat.mul_one, positive_scalar he hj]
  rw [negative,ep,diff hl he (fun j hj => by rw [val hj];omega) i hi,val hi]
  omega

theorem negative_fits {e : Nat} (he : Bounded 128 16 e) : negative e < Kron.base^128 := by
  have hl := coef_addB (a:=8) (positiveB he) (unitsB 128) (by decide)
  unfold negative
  have eq : 8*ones + positive e = positive e + 8*units 128 := by rw [ones_eq,Nat.add_comm]
  rw [eq]
  exact lt_of_le_of_lt (Nat.sub_le _ _) hl.fits

end Nibble32
