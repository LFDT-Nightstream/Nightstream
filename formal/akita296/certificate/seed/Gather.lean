import Word
namespace MatrixLink
open Sweep
set_option maxRecDepth 8000
set_option maxHeartbeats 1200000

def mask : Nat → Nat
  | 0 => 0
  | n+1 => 1 ||| (mask n <<< 256)

def strand (x : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => (x%2) + 2 * strand (x >>> 256) n

theorem mask_split (x : Nat) (n : Nat) :
    x &&& mask (n+1) = (x%2) + 2^256 * ((x >>> 256) &&& mask n) := by
  have low : x%2 < 2^256 := by have := Nat.mod_lt x (by decide : 0<2); omega
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [mask, Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft]
  rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ low]
  by_cases zi : i = 0
  · subst i
    have modbit : (x%2).testBit 0 = x.testBit 0 := by simp
    simp [modbit]
  · have one : (1:Nat).testBit i = false := by
      have h := Nat.testBit_two_pow (n := 0) (m := i)
      simpa [zi, Ne.symm zi] using h
    by_cases hi : i < 256
    · have hsmall : x%2 < 2^i := lt_of_lt_of_le (Nat.mod_lt x (by decide : 0<2)) (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 1 ≤ i))
      simp [hi, one,Nat.not_le_of_lt hi,Nat.testBit_lt_two_pow hsmall]
    · simp only [hi, ↓reduceIte, Nat.le_of_not_gt hi, decide_true, Bool.true_and,
          Nat.testBit_and, Nat.testBit_shiftRight]
      have : 256+(i-256)=i := by omega
      simp [this,one]

def modulus : Nat := 2^255-1

theorem mask_mod (x n : Nat) : Nat.ModEq modulus (x &&& mask n) (strand x n) := by
  induction n generalizing x with
  | zero => simp [mask,strand,Nat.ModEq]
  | succ n ih =>
    rw [mask_split, strand]
    exact Nat.ModEq.add_left _ ((show Nat.ModEq modulus (2^256) 2 by decide +kernel).mul (ih _))

theorem strand_lt (x n : Nat) : strand x n < 2^n := by
  induction n generalizing x with
  | zero => simp [strand]
  | succ n ih =>
    rw [strand, pow_succ]
    have := ih (x >>> 256)
    have := Nat.mod_lt x (by decide : 0<2)
    omega

theorem strand_bit (x n i : Nat) (small : i < n) :
    (strand x n).testBit i = x.testBit (256*i) := by
  induction n generalizing i x with
  | zero => omega
  | succ n ih =>
    rw [strand, Nat.add_comm]
    change (2^1 * strand (x >>> 256) n + x%2).testBit i = _
    rw [Nat.testBit_two_pow_mul_add _ (Nat.mod_lt _ (by decide : 0<2))]
    cases i with
    | zero => simp
    | succ i =>
      rw [ite_eq_right (by omega), Nat.succ_sub_one, ih _ i (by omega), Nat.testBit_shiftRight, Nat.mul_succ, Nat.add_comm 256]

attribute [local irreducible] strand mask

def gather (x p : Nat) := ((x >>> p) &&& mask 64) % modulus

theorem gather_eq (x p : Nat) : gather x p = strand (x >>> p) 64 := by
  have h : strand (x >>> p) 64 < modulus := lt_trans (strand_lt _ _) (by decide +kernel)
  change ((x >>> p) &&& mask 64) % modulus = _
  exact Eq.trans (mask_mod (x >>> p) 64 : _ % modulus = _ % modulus) (Nat.mod_eq_of_lt h)

theorem unlane_gather (p : Fin 256) (x : Wide) :
    unlane p x = (gather x.toNat p.val).toUInt64 := by
  apply unlane_eq
  intro i hi
  rw [gather_eq]
  change x.toNat.testBit (256*i+p.val) = (BitVec.ofNat 64 (strand (x.toNat >>> p.val) 64)).getLsbD i
  rw [BitVec.getLsbD_ofNat]
  simp only [hi, decide_true, Bool.true_and]
  rw [strand_bit _ _ i hi, Nat.testBit_shiftRight]
  congr 1
  omega

end MatrixLink
