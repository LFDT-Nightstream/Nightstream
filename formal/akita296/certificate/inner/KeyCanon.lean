import ByteLaw
open NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace Inner32
open LaneMath
set_option maxRecDepth 60000
set_option exponentiation.threshold 2048
set_option maxHeartbeats 1500000
attribute [local irreducible] ones units

def keyOk (x : Nat) : Bool := decide (x < Kron.base^512 ∧ x &&& (ones*18446744073709551615) = x ∧
    ((x+59*ones) >>> 64 &&& ones) = 0)
def blockOk (g : Nat) := (List.range 64).all fun i => keyOk (MatrixWords.source (64*g+i))

theorem keyBound {x : Nat} (h : keyOk x) :
    Bounded 512 (2^64) x ∧ ∀ i < 512, Kron.digit x i < 18446744073709551557 := by
  obtain ⟨sz,sm,c⟩ := of_decide_eq_true h
  have hx := bounded (d:=512) (k:=64) (x:=x) (by decide) sz (by rw [maskNat,← ones_eq]; exact sm)
  refine ⟨hx,fun i hi => ?_⟩
  have carry : LaneMath.plane (x+59*units 512) 512 64 1 = 0 := by
    simpa [LaneMath.plane,maskNat,← ones_eq] using c
  have hd := congrArg (Kron.digit · i) carry
  rw [plane_digit hi (by decide),coef_add hx (unitsB 512) (by decide) hi,units_digit hi,Nat.mul_one] at hd
  have z : Kron.digit 0 i = 0 := by simp [Kron.digit]
  rw [z] at hd
  have lim := hx.small i hi
  omega
end Inner32
