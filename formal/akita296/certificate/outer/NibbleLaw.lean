import AddLane
import NibbleCalc
import OuterCommon
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace Nibble32
open LaneMath
set_option maxHeartbeats 2500000
set_option maxRecDepth 24000

theorem ones_eq : ones = units 128 := rfl
attribute [local irreducible] ones

theorem coef_add {d x a y k m i : Nat} (hx : Bounded d k x) (hy : Bounded d m y)
    (safe : (k-1)+a*(m-1)<Kron.base) (idx : i<d) :
    Kron.digit (x+a*y) i = Kron.digit x i + a*Kron.digit y i := by
  simpa only [Nat.one_mul] using linear hx hy 1 a (by simpa only [Nat.one_mul] using safe) idx

theorem coef_addB {d x a y k m : Nat} (hx : Bounded d k x) (hy : Bounded d m y)
    (safe : (k-1)+a*(m-1)<Kron.base) : Bounded d ((k-1)+a*(m-1)+1) (x+a*y) := by
  simpa only [Nat.one_mul] using linearB (a:=1) (b:=a) hx hy (by simpa only [Nat.one_mul] using safe)

def biased (x : Nat) := x+9838263505978427528*units 128
def wrapped (x : Nat) := plane (biased x) 128 0 64
def carry (x : Nat) := plane (biased x) 128 64 1
def corrected (x : Nat) := wrapped x + 59*carry x

theorem byte_def (x u : Nat) : byte x u = plane (corrected x) 128 (4*u) 4 := by
  simp [byte,corrected,wrapped,carry,biased,LaneMath.plane,maskNat,ones_eq]

theorem corrected_eq {x i : Nat} (hx : Bounded 128 (2^64) x) (idx : i<128)
    (canonical : Kron.digit x i < 18446744073709551557) :
    (Kron.digit (corrected x) i : Int) = OuterReceipt.center (Kron.digit x i) + 9838263505978427528 := by
  have be := coef_add (a:=9838263505978427528) hx (unitsB 128) (by decide) idx
  rw [units_digit idx,Nat.mul_one] at be
  have base : Kron.digit (biased x) i = Kron.digit x i+9838263505978427528 := be
  have cur := coef_add (a:=59) (planeB (x:=biased x) (d:=128) (r:=0) (k:=64) (by decide) (by decide))
    (planeB (x:=biased x) (d:=128) (r:=64) (k:=1) (by decide) (by decide)) (by decide) idx
  rw [corrected,wrapped,carry,cur,plane_digit idx (by decide),plane_digit idx (by decide),base]
  unfold OuterReceipt.center OuterReceipt.limit
  have small := hx.small i idx
  rw [Nat.mod_eq_of_lt small,Nat.mod_eq_of_lt canonical]
  norm_num only [Nat.reducePow, Nat.div_one]
  split <;> omega

theorem byte_scalar {x i : Nat} (hx : Bounded 128 (2^64) x) (idx : i<128)
    (canonical : Kron.digit x i < 18446744073709551557) (u : Fin 16) :
    balancedDigit 16 (lift 16 16 (Fq.mk (Kron.digit x i).toUInt64).toZq) u =
      (Kron.digit (byte x u) i : Int) - 8 := by
  rw [OuterReceipt.center_eq,OuterReceipt.nibble_eq, OuterReceipt.nibble, byte_def,plane_digit idx (by have := u.isLt; omega), ← corrected_eq hx idx canonical]
  fin_cases u <;> norm_num [OuterReceipt.nibble]

end Nibble32
