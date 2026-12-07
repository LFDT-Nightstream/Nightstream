import NibbleSign
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace Nibble32
open LaneMath
set_option maxHeartbeats 1900000
set_option maxRecDepth 6000
set_option exponentiation.threshold 1024
attribute [local irreducible] ones units

theorem az_fits {x : Nat} (u : Fin 16) (neg : Bool) : az x u neg < Kron.base^128 := by
  cases neg <;> simp only [az, Bool.false_eq_true, ↓reduceIte] <;> first | exact (positiveB (boundedByte x u)).fits | exact negative_fits (boundedByte x u)

private theorem select {e i : Nat} (he : Bounded 128 16 e) (idx : i<128) (neg : Bool) :
    Kron.digit (if neg then negative e else positive e) i =
      (if neg then -((Kron.digit e i : Int)-8) else (Kron.digit e i : Int)-8).toNat := by
  cases neg
  · exact positive_scalar he idx
  · change Kron.digit (negative e) i = (-((Kron.digit e i : Int)-8)).toNat
    rw [neg_sub]; exact negative_scalar he idx
attribute [local irreducible] byte positive negative balancedDigit
theorem az_scalar {x i : Nat} (hx : Bounded 128 (2^64) x) (idx : i<128)
    (canon : Kron.digit x i < 18446744073709551557) (u : Fin 16) (neg : Bool) :
    Kron.digit (az x u neg) i =
      (if neg then -(balancedDigit 16 (lift 16 16 (Fq.mk (Kron.digit x i).toUInt64).toZq) u)
       else balancedDigit 16 (lift 16 16 (Fq.mk (Kron.digit x i).toUInt64).toZq) u).toNat := by
  exact (select (boundedByte x u) idx neg).trans (congrArg (fun z : Int => (if neg then -z else z).toNat) (byte_scalar hx idx canon u).symm)
end Nibble32
