import Rounds
namespace Sweep
set_option exponentiation.threshold 20000
def fill (x : UInt64) : Nat → Nat
  | 0 => 0
  | n+1 => fill x n ||| ((if x.toBitVec.getLsbD n then 2^256-1 else 0) <<< (256*n))

theorem fill_ok (p : Fin 256) (x : UInt64) (i n : Nat) :
    (fill x n).testBit (256*i+p.val) = (decide (i<n) && x.toBitVec.getLsbD i) := by
  induction n with
  | zero => simp [fill]
  | succ n ih =>
    rw [fill, Nat.testBit_or, ih, Nat.testBit_shiftLeft]
    by_cases before : i < n
    · have inactive : ¬256*i+p.val ≥ 256*n := by omega
      simp [before, inactive, show i<n+1 by omega]
    · by_cases eq : i=n
      · subst i
        have active : 256*n+p.val ≥ 256*n := by omega
        simp only [Nat.lt_irrefl, decide_false, Bool.false_and, active, decide_true,
          Bool.true_and, Bool.false_or, Nat.lt_succ_self, Nat.add_sub_cancel_left]
        split
        · next h => rw [Nat.testBit_two_pow_sub_one]; simp [h, p.isLt]
        · next h => simp [h]
      · have active : 256*i+p.val ≥ 256*n := by omega
        have past : ¬256*i+p.val - 256*n < 256 := by omega
        simp only [before, decide_false, Bool.false_and, active, decide_true,
          Bool.true_and, Bool.false_or, show ¬i<n+1 by omega]
        split
        · rw [Nat.testBit_two_pow_sub_one]; exact decide_eq_false past
        · simp

def fastBroadcast (x : UInt64) : Wide := BitVec.ofNat 16384 (fill x 64)
theorem fast_ok (p : Fin 256) (x : UInt64) : Rep p (fastBroadcast x) x := by
  intro i hi
  rw [fastBroadcast,BitVec.getLsbD_ofNat,fill_ok]
  simp [hi, show 256*i+p.val<16384 by omega]

theorem perm_fast {p s t} (h : Good p s t) : Good p
    (ProtogaLattice.Compression.Akita.AjtaiSetupV1.Shake128.roundConstants.foldl
      (fun q x => wround q (fastBroadcast x)) s)
    (ProtogaLattice.Compression.Akita.AjtaiSetupV1.Shake128.permute t) := by
  unfold ProtogaLattice.Compression.Akita.AjtaiSetupV1.Shake128.permute
  induction ProtogaLattice.Compression.Akita.AjtaiSetupV1.Shake128.roundConstants generalizing s t with
  | nil => exact h
  | cons c cs ih => exact ih (round_ok h (fast_ok p c))
#print axioms perm_fast
end Sweep
