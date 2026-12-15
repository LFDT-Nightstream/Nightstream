import ProtogaLattice.Implementation.Nebula.Circuit.JointRouting
import Mathlib.Data.Nat.Log

/-!
# Witness layout of the DR-038 routing network

The recursive offsets count the same switches as the closed formula in
`crates/protogalattice/src/circuit/memory/joint/waksman.rs`.
-/

namespace ProtogaLattice.Exec.Memory.Joint

theorem switchCount_depth (d n : ℕ) (lo : 2^d ≤ n * 2) (hi : n ≤ 2^d) :
    switchCount n + 2^d = n * d + 1 := by
  induction d generalizing n with
  | zero =>
    norm_num at lo hi
    obtain rfl : n = 1 := by omega
    rw [switchCount, dite_eq_left (by decide)]
    norm_num
  | succ d ih =>
    rw [pow_succ] at lo hi ⊢
    by_cases h : n < 2
    · have a := Nat.lt_two_pow_self (n := d)
      have s : d = 0 := by omega
      have e : n = 1 := by omega
      subst n d
      rw [switchCount, dite_eq_left (by decide)]
      norm_num
    by_cases hd : d = 0
    · subst d
      norm_num at hi
      obtain rfl : n = 2 := by omega
      rw [switchCount, dite_eq_right h]
      norm_num [show switchCount 1 = 0 by rw [switchCount, dite_eq_left (by decide)]]
    obtain ⟨k,hk⟩ := Nat.exists_eq_succ_of_ne_zero hd
    have even : 2^d = 2^k * 2 := by rw [hk, pow_succ]
    have left := ih ((n+1)/2) (by omega) (by omega)
    have right := ih (n/2) (by omega) (by omega)
    have sum := congrArg (· * d) (show (n+1)/2 + n/2 = n by omega)
    rw [Nat.add_mul] at sum
    rw [switchCount, dite_eq_right h, Nat.mul_succ n d]
    omega

theorem switchCount_rust (n : ℕ) :
    switchCount n = if n < 2 then 0 else
      let depth := (n-1).log2 + 1
      n * depth - 2^depth + 1 := by
  split
  · next h => rw [switchCount, dite_eq_left h]
  · next h =>
    simp only [Nat.log2_eq_log_two]
    let d := Nat.log 2 (n-1)
    have lo : 2^d ≤ n-1 := Nat.pow_log_le_self _ (by omega)
    have hi : n-1 < 2^(d+1) := Nat.lt_pow_succ_log_self (by decide) _
    have b := switchCount_depth (d+1) n (by rw [pow_succ]; omega) (by omega)
    have pos : 0 < switchCount n := by rw [switchCount, dite_eq_right h]; omega
    change switchCount n = n * (d+1) - 2^(d+1) + 1
    omega

end ProtogaLattice.Exec.Memory.Joint
