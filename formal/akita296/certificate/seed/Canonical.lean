import Broadcast
open Sweep NightstreamFPrime.Spec.Compression.Akita.Replay
set_option exponentiation.threshold 20000
namespace Canonical
def common (x : Wide) : Nat → Nat
  | 0 => 2^256-1
  | n+1 => common x n &&& (x.toNat >>> (256*(32+n)))

theorem commonBit {p : Fin 256} {x : Wide} {y : UInt64} (h : Rep p x y) (n : Nat)
    (bound : 32+n ≤ 64) (ones : ∀ i < n, y.toBitVec.getLsbD (32+i) = true) :
    (common x n).testBit p.val = true := by
  induction n with
  | zero => exact (Nat.testBit_two_pow_sub_one 256 p.val).trans (decide_eq_true p.isLt)
  | succ n ih =>
    have prior := ih (by omega) (fun i hi => ones i (by omega))
    have next := (h (32+n) (by omega)).trans (ones n (by omega))
    simp only [common,Nat.testBit_and,Nat.testBit_shiftRight,prior,Bool.true_and]
    exact next

theorem word {p : Fin 256} {x : Wide} {y : UInt64}
    (rep : Rep p x y) (mask : common x 32 = 0) :
    Fq.ofWord? y = some ⟨y⟩ := by
  unfold Fq.ofWord?
  split
  · rfl
  · next bad =>
    exfalso
    change ¬ y.toNat < 18446744073709551557 at bad
    have yl := y.toBitVec.isLt
    change y.toNat < 18446744073709551616 at yl
    let z := 18446744073709551615 - y.toNat
    have zl : z < 64 := by dsimp [z]; omega
    have zy : y.toNat = 2^64-(z+1) := by dsimp [z]; omega
    have bit (i : Nat) (hi : i < 32) : y.toBitVec.getLsbD (32+i) = true := by
      change y.toNat.testBit (32+i) = true
      rw [zy, Nat.testBit_two_pow_sub_succ (by omega)]
      have hp : 2 ^ 6 ≤ 2 ^ (32+i) := Nat.pow_le_pow_right (by decide) (by omega)
      rw [Nat.testBit_lt_two_pow (by omega : z < 2^(32+i))]
      simp [show 32+i < 64 by omega]
    have all := commonBit rep 32 (by decide) bit
    simp [mask] at all

end Canonical
