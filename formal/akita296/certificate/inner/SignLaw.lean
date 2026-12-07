import SignCore
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace Inner32
open LaneMath
set_option maxHeartbeats 1900000
set_option maxRecDepth 6000
set_option exponentiation.threshold 1024
attribute [local irreducible] ones units

theorem az_fits {x : Nat} (u : Fin 8) (neg : Bool) : az x u neg < Kron.base^512 := by
  cases neg <;> simp only [az, Bool.false_eq_true, ↓reduceIte] <;> first | exact (positiveB (boundedByte x u)).fits | exact negative_fits (boundedByte x u)

private theorem select {e i : Nat} (he : Bounded 512 256 e) (idx : i<512) (neg : Bool) :
    Kron.digit (if neg then negative e else positive e) i =
      (if neg then -((Kron.digit e i : Int)-128) else (Kron.digit e i : Int)-128).toNat := by
  cases neg
  · exact positive_scalar he idx
  · change Kron.digit (negative e) i = (-((Kron.digit e i : Int)-128)).toNat
    rw [neg_sub]; exact negative_scalar he idx
attribute [local irreducible] byte positive negative balancedDigit
theorem az_scalar {x i : Nat} (hx : Bounded 512 (2^64) x) (idx : i<512)
    (canon : Kron.digit x i < 18446744073709551557) (u : Fin 8) (neg : Bool) :
    Kron.digit (az x u neg) i =
      (if neg then -(balancedDigit 256 (lift 256 8 (Fq.mk (Kron.digit x i).toUInt64).toZq) u)
       else balancedDigit 256 (lift 256 8 (Fq.mk (Kron.digit x i).toUInt64).toZq) u).toNat := by
  exact (select (boundedByte x u) idx neg).trans (congrArg (fun z : Int => (if neg then -z else z).toNat) (byte_scalar hx idx canon u).symm)
end Inner32
