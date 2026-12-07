import ByteLaw
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace Inner32
open LaneMath
set_option maxHeartbeats 1900000
set_option maxRecDepth 6000
set_option exponentiation.threshold 1024
attribute [local irreducible] ones units

theorem boundedByte (x : Nat) (u : Fin 8) : Bounded 512 256 (byte x u) := by
  rw [byte_def]
  exact planeB (k:=8) (r:=8*u.val) (by have := u.isLt; omega) (by decide)

theorem positive_scalar {e i : Nat} (he : Bounded 512 256 e) (hi : i < 512) :
    Kron.digit (positive e) i = ((Kron.digit e i : Int)-128).toNat := by
  have h1 := planeB (d:=512) (x:=e) (r:=7) (k:=1) (by decide) (by decide)
  have h0 : Bounded 512 1 0 := by
    constructor
    · exact Nat.pow_pos (by decide)
    · intro i _;simp [Kron.digit]
  have h := linear (a:=127) (b:=0) h1 h0 (by decide) hi
  simp only [Nat.zero_mul, Nat.add_zero] at h
  have heq : (e >>> 7 &&& ones) = LaneMath.plane e 512 7 1 := by
    rw [LaneMath.plane,maskNat, ← ones_eq];simp
  rw [positive,heq,digit_and,h,plane_digit hi (by decide)]
  have sl := he.small i hi
  by_cases less : Kron.digit e i < 128
  · have z : Kron.digit e i / 128 = 0 := Nat.div_eq_of_lt less
    norm_num only [Nat.reducePow]
    rw [z];simp;omega
  · have z : Kron.digit e i / 2^7 = 1 := by omega
    rw [z];simp only [Nat.reducePow,Nat.reduceMod,Nat.mul_one]
    have rem : Kron.digit e i &&& 127 = Kron.digit e i % 128 := Nat.and_two_pow_sub_one_eq_mod _ 7
    omega

theorem positiveB {e : Nat} (he : Bounded 512 256 e) : Bounded 512 128 (positive e) := by
  constructor
  · exact lt_of_le_of_lt Nat.and_le_left he.fits
  · intro i hi; rw [positive_scalar he hi];have := he.small i hi;omega

theorem negative_scalar {e i : Nat} (he : Bounded 512 256 e) (hi : i < 512) :
    Kron.digit (negative e) i = (128-(Kron.digit e i : Int)).toNat := by
  have hp := positiveB he
  have ep : 128 * ones + positive e = positive e + 128 * units 512 := by rw [ones_eq,Nat.add_comm]
  have hl := coef_addB (a:=128) hp (unitsB 512) (by decide)
  have val {j} (hj : j<512) : Kron.digit (positive e + 128*units 512) j = ((Kron.digit e j : Int)-128).toNat + 128 := by
    rw [coef_add hp (unitsB 512) (by decide) hj,units_digit hj,Nat.mul_one, positive_scalar he hj]
  rw [negative,ep,diff hl he (fun j hj => by rw [val hj];omega) i hi,val hi]
  omega

theorem negative_fits {e : Nat} (he : Bounded 512 256 e) : negative e < Kron.base^512 := by
  have hl := coef_addB (a:=128) (positiveB he) (unitsB 512) (by decide)
  unfold negative
  have eq : 128*ones + positive e = positive e + 128*units 512 := by rw [ones_eq,Nat.add_comm]
  rw [eq]
  exact lt_of_le_of_lt (Nat.sub_le _ _) hl.fits

end Inner32
