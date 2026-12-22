import ProtogaLattice.Foundations.Ring.Rq.Digits
import ProtogaLattice.Spec.Parameters.Modulus

/-! # Balanced base-7 steps and the signed 64-bit inverse test -/

namespace ProtogaLattice.Exec.RadixSeven

def inv7 : ℤ := 0x6DB6DB6DB6DB6DB7

def quotientLimit : ℤ := (2^63 - 1) / 7

def signedProduct (x : ℤ) : ℤ :=
  (x * inv7 + 2^63) % 2^64 - 2^63

private theorem product_eq (x : ℤ) :
    ∃ k : ℤ, 7 * signedProduct x = x + 2^64 * (3 * x - 7 * k) := by
  refine ⟨(x * inv7 + 2^63) / 2^64, ?_⟩
  unfold signedProduct inv7
  rw [Int.emod_def]
  ring

theorem inv7_divisible (x : ℤ) (hx : |x| ≤ 2^63 - 1) :
    (7 ∣ x ↔ |signedProduct x| ≤ quotientLimit) ∧
    (7 ∣ x → signedProduct x = x / 7) := by
  obtain ⟨k, hk⟩ := product_eq x
  have hq : -(2^63) ≤ signedProduct x ∧ signedProduct x < 2^63 := by
    unfold signedProduct
    omega
  rw [abs_le] at hx
  have exactDiv (h : 7 ∣ x) : signedProduct x = x / 7 := by
    obtain ⟨j, hj⟩ := h
    have small : -4 ≤ 3 * x - 7 * k ∧ 3 * x - 7 * k ≤ 4 := by omega
    have zero : 3 * x - 7 * k = 0 := by omega
    rw [zero, mul_zero, add_zero] at hk
    omega
  rw [abs_le]
  unfold quotientLimit
  refine ⟨⟨fun h => ?_, fun h => ?_⟩, exactDiv⟩
  · have := exactDiv h
    omega
  · have zero : 3 * x - 7 * k = 0 := by omega
    rw [zero, mul_zero, add_zero] at hk
    exact ⟨_, hk.symm⟩

theorem inv7_candidates (c d : ℤ) (hc : |c| ≤ 2^63 - 1) (hd : |d| ≤ 3) :
    (|signedProduct (c - d)| ≤ quotientLimit ↔ 7 ∣ c - d ∨ |c - d| = 2^63 + 1) ∧
    (7 ∣ c - d → signedProduct (c - d) = (c - d) / 7) := by
  by_cases h : |c - d| ≤ 2^63 - 1
  · have := inv7_divisible (c - d) h
    omega
  rw [abs_le] at hc hd h
  have : c - d = 2^63 ∨ c - d = -(2^63) ∨ c - d = 2^63 + 1 ∨
      c - d = -(2^63 + 1) ∨ c - d = 2^63 + 2 ∨ c - d = -(2^63 + 2) := by omega
  rcases this with h | h | h | h | h | h <;> rw [h] <;> decide

theorem inv7_centre (a : Fin Params.v1Modulus) (d : ℤ) (hd : |d| ≤ 3) :
    (7 ∣ centre a - d ↔ |signedProduct (centre a - d)| ≤ quotientLimit) ∧
    (7 ∣ centre a - d → signedProduct (centre a - d) = (centre a - d) / 7) := by
  apply inv7_divisible
  rw [abs_le] at hd ⊢
  have ha := a.isLt
  unfold centre
  unfold Params.v1Modulus at *
  split <;> omega

def balancedDigit (c : ℤ) : ℤ :=
  let r := c.tmod 7
  let residue := if r < 0 then r + 7 else r
  if 3 < residue then residue - 7 else residue

theorem septenary_step (c : ℤ) (hc : |c| ≤ 2^63 - 1) :
    let d := balancedDigit c
    |d| ≤ 3 ∧ 7 ∣ c - d ∧ |signedProduct (c - d)| ≤ quotientLimit ∧
      signedProduct (c - d) = (c - d) / 7 ∧ (c - d) / 7 = (c + 3) / 7 := by
  intro d
  have h : |d| ≤ 3 ∧ 7 ∣ c - d ∧ (c - d) / 7 = (c + 3) / 7 := by
    unfold d balancedDigit
    simp only [Int.tmod_eq_emod, abs_le, show (7 : ℤ).natAbs = 7 by decide]
    split_ifs <;> omega
  have hinv := inv7_candidates c d hc h.1
  exact ⟨h.1, h.2.1, hinv.1.mpr (.inl h.2.1), hinv.2 h.2.1, h.2.2⟩

def inv7Test (x : ℤ) : Bool :=
  decide ((x * inv7 + quotientLimit) % 2^64 ≤ 2 * quotientLimit)

theorem inv7Test_iff (x : ℤ) :
    inv7Test x = true ↔ |signedProduct x| ≤ quotientLimit := by
  rw [inv7Test, decide_eq_true_eq, signedProduct, abs_le]
  unfold quotientLimit
  generalize x * inv7 = y
  have range := Int.emod_nonneg (y + 2^63) (by decide : (2:ℤ)^64 ≠ 0)
  have upper := Int.emod_lt_of_pos (y + 2^63) (by decide : (0:ℤ) < 2^64)
  generalize h : (y + 2^63) % 2^64 = z at *
  have eq : (y + (2^63 - 1) / 7) % 2^64 = (z - 2^63 + (2^63 - 1) / 7) % 2^64 := by
    rw [← Int.emod_add_emod (z - 2^63), ← h, Int.emod_sub_emod, add_sub_cancel_right,
      Int.emod_add_emod]
  rw [eq]
  by_cases hz : 0 ≤ z - 2^63 + (2^63 - 1) / 7
  · rw [Int.emod_eq_of_lt hz (by omega)]
    omega
  rw [← Int.add_emod_right (z - 2^63 + (2^63 - 1) / 7) (2^64),
    Int.emod_eq_of_lt (by omega) (by omega)]
  omega

def wordProduct (x : BitVec 64) := x * BitVec.ofInt 64 inv7

def wordTest (x : BitVec 64) : Bool :=
  decide (wordProduct x + BitVec.ofInt 64 quotientLimit ≤ BitVec.ofInt 64 (2 * quotientLimit))

theorem wordProduct_eq (x : ℤ) :
    (wordProduct (BitVec.ofInt 64 x)).toInt = signedProduct x := by
  rw [wordProduct, ← BitVec.ofInt_mul, BitVec.toInt_ofInt, Int.bmod_def, signedProduct]
  generalize x * inv7 = y
  norm_num
  split <;> omega

theorem wordTest_eq (x : ℤ) : wordTest (BitVec.ofInt 64 x) = inv7Test x := by
  unfold wordTest wordProduct inv7Test
  rw [← BitVec.ofInt_mul, ← BitVec.ofInt_add]
  rw [Bool.eq_iff_iff, decide_eq_true_eq, decide_eq_true_eq, BitVec.le_def,
    BitVec.toNat_ofInt, BitVec.toNat_ofInt]
  unfold quotientLimit
  generalize x * inv7 = y
  norm_num

theorem wordTest_candidate (c d : ℤ) (hc : |c| ≤ 2^63 - 1) (hd : |d| ≤ 3) :
    let x := BitVec.ofInt 64 c - BitVec.ofInt 64 d
    (wordTest x = true ↔ 7 ∣ c - d ∨ |c - d| = 2^63 + 1) ∧
    (7 ∣ c - d → (wordProduct x).toInt = (c - d) / 7) := by
  have h : BitVec.ofInt 64 (c - d) = BitVec.ofInt 64 c - BitVec.ofInt 64 d := by
    rw [sub_eq_add_neg, BitVec.ofInt_add, BitVec.ofInt_neg, BitVec.sub_eq_add_neg]
  dsimp only
  rw [← h, wordTest_eq, inv7Test_iff, wordProduct_eq]
  exact inv7_candidates c d hc hd

theorem inv7_select (a : Fin Params.v1Modulus) (d : ℤ) (hd : |d| ≤ 3) :
    inv7Test (centre a - d) = true ↔ d = balancedDigit (centre a) := by
  rw [inv7Test_iff, ← (inv7_centre a d hd).1]
  have hc : |centre a| ≤ 2^63 - 1 := by
    have ha := a.isLt
    rw [abs_le, centre]
    unfold Params.v1Modulus at *
    split <;> omega
  obtain ⟨bound, divides, _⟩ := septenary_step (centre a) hc
  rw [abs_le] at hd bound
  omega

theorem septenary_balDigits (c : ℤ) (s : ℕ) (hc : |c| ≤ 2^63 - 1)
    (fits : |c| ≤ balReach 7 3 (s + 1)) :
    balDigits 7 3 (s + 1) c =
      balancedDigit c :: balDigits 7 3 s (signedProduct (c - balancedDigit c)) := by
  obtain ⟨_, div, _, exactDiv, next⟩ := septenary_step c hc
  rw [balReach_succ, abs_le] at fits
  rw [balDigits, exactDiv, next, min_eq_right (by omega), max_eq_right (by omega)]
  congr 1
  omega

end ProtogaLattice.Exec.RadixSeven
