import PackedView
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open PackedView
open NightstreamFPrime.Spec

namespace PackedView

def centered (w : Nat) : Int :=
  let n : Nat := (w % 2^64) % 18446744073709551557
  if (n : Int) ≤ 9187201950435737471 then n else (n : Int) - 18446744073709551557

theorem center_eq (w : Nat) :
    lift 256 8 (Fq.mk w.toUInt64).toZq = centered w := by
  rw [lift, Fq.toZq, ZMod.val_natCast]
  have ht : min ((((256 / 2 : ℕ) : ℤ) - 1) * ∑ u ∈ Finset.range 8, ((256 : ℕ) : ℤ) ^ u)
      (fieldModulus / 2 : ℕ) = 9187201950435737471 := by decide
  rw [ht]
  rfl

def bias (base : Nat) : Nat → Int
  | 0 => 0
  | j+1 => (base/2 : Nat) + bias base j * base

theorem biasedDigit (b : Nat) (hb : 0 < b) (u : Nat) : ∀ y : Int,
    balancedDigit b y u = ((y + bias b u) / (b:Int)^u + (b/2:Nat)) % b - (b/2:Nat) := by
  have nonzero : (b : Int) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hb)
  induction u with
  | zero => intro y; simp [balancedDigit, bias]
  | succ u ih =>
    intro y
    rw [balancedDigit, ih, bias, ← Int.add_mul_ediv_right _ _ nonzero, Int.ediv_ediv_of_nonneg (by omega),
      pow_succ', add_assoc]

end PackedView
