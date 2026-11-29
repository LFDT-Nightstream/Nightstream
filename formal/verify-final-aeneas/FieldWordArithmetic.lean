import Aeneas
import NightstreamFPrime.Spec.Poseidon2

open Aeneas.Std NightstreamFPrime.Spec

namespace Nightstream.FieldWordArithmetic

private theorem modTwice (n m : Nat) (small : n < 2*m) :
    n % m = if n < m then n else n - m := by
  split
  · exact Nat.mod_eq_of_lt ‹_›
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]

private theorem addWords (a b s r : Nat) (ha : a < fieldModulus) (hb : b < fieldModulus)
    (hs : s = (a + b) % 18446744073709551616) (hr : r = (s + 59) % 18446744073709551616) :
    (if s < a then r else if fieldModulus ≤ s then r else s) = (a + b) % fieldModulus := by
  unfold fieldModulus at *
  by_cases carry : 18446744073709551616 ≤ a+b
  · have hs' : s = a+b-18446744073709551616 := by
      rw [hs, modTwice _ _ (by omega), ite_eq_right (by omega)]
    rw [ite_eq_left (by omega), hr, Nat.mod_eq_of_lt (by omega), modTwice _ _ (by omega),
      ite_eq_right (by omega)]
    omega
  · have hs' : s = a+b := hs.trans (Nat.mod_eq_of_lt (by omega))
    rw [ite_eq_right (by omega), modTwice _ _ (by omega)]
    by_cases above : 18446744073709551557 ≤ s
    · rw [ite_eq_left above, ite_eq_right (by omega), hr, modTwice _ _ (by omega), ite_eq_right (by omega)]
      omega
    · rw [ite_eq_right above, ite_eq_left (by omega), hs']

def add (x y : U64) : Result U64 :=
  let sum := U64.wrapping_add x y
  let reduced := U64.wrapping_sub sum 18446744073709551557#u64
  if sum < x then .ok reduced else if sum >= 18446744073709551557#u64 then .ok reduced else .ok sum

theorem add_value (x y out : U64) (hx : x.val < fieldModulus) (hy : y.val < fieldModulus)
    (accepted : add x y = .ok out) :
    out.val = (x.val + y.val) % fieldModulus := by
  let sum := U64.wrapping_add x y
  let reduced := U64.wrapping_sub sum 18446744073709551557#u64
  have hs : sum.val = (x.val + y.val) % 18446744073709551616 := by
    rw [U64.wrapping_add_val_eq, UScalar.size_def]
    rfl
  have hr : reduced.val = (sum.val + 59) % 18446744073709551616 := by
    rw [U64.wrapping_sub_val_eq, UScalar.size_def]
    rfl
  change (if sum.val < x.val then Result.ok reduced else if 18446744073709551557 ≤ sum.val
    then .ok reduced else .ok sum) = .ok out at accepted
  have math := addWords x.val y.val sum.val reduced.val hx hy hs hr
  by_cases carry : sum.val < x.val <;> by_cases above : fieldModulus ≤ sum.val <;>
    simp only [fieldModulus] at above math <;>
    simp only [carry, above, ↓reduceIte, Result.ok.injEq] at accepted math <;> simpa only [← accepted, fieldModulus] using math

private abbrev wordSize : Nat := 18446744073709551616

private def foldWord (n : Nat) : Nat := n / wordSize * 59 + n % wordSize

private theorem fold_mod (n : Nat) : foldWord n % fieldModulus = n % fieldModulus := by
  have partition := Nat.mod_add_div n wordSize
  have eq : n = foldWord n + fieldModulus * (n / wordSize) := by
    unfold foldWord fieldModulus wordSize at *
    omega
  exact (Nat.add_mul_mod_self_left (foldWord n) fieldModulus (n / wordSize)).symm.trans
    (congrArg (· % fieldModulus) eq.symm)

private theorem high_word (n : U128) :
    (U128.wrapping_shr n 64#u32).val = n.val / wordSize := by
  change (U128.wrapping_shr n 64#u32).bv.toNat = _
  rw [U128.wrapping_shr_bv_eq]
  change (n.bv >>> (64 : Nat)).toNat = _
  rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  rfl

def foldedWord (n : U128) : U128 :=
  U128.wrapping_add
    (U128.wrapping_mul (U128.wrapping_shr n 64#u32) (UScalar.cast .U128 59#u64))
    (UScalar.cast .U128 (UScalar.cast .U64 n))

private theorem folded_value (n : U128) : (foldedWord n).val = foldWord n.val := by
  have bound := U128.le_max n
  change n.val ≤ 340282366920938463463374607431768211455 at bound
  simp only [foldedWord, U128.wrapping_add_val_eq, U128.wrapping_mul_val_eq, high_word,
    UScalar.cast_val_eq, UScalar.size_def]
  change ((n.val / wordSize * 59) % (2^128) + (n.val % wordSize) % (2^128)) % (2^128) = _
  unfold foldWord wordSize
  omega

def correction (f : U128) : U64 :=
  U64.wrapping_mul (UScalar.cast .U64 (U128.wrapping_shr f 64#u32)) 59#u64

private theorem correction_value (n : U128) :
    (correction (foldedWord n)).val = foldWord n.val / wordSize * 59 := by
  have bound := U128.le_max n
  change n.val ≤ 340282366920938463463374607431768211455 at bound
  simp only [correction, U64.wrapping_mul_val_eq, UScalar.cast_val_eq, high_word, folded_value, UScalar.size_def]
  change ((foldWord n.val / wordSize) % wordSize * 59) % wordSize = _
  unfold foldWord wordSize
  omega

def reduce (n : U128) : Result U64 :=
  let f := foldedWord n
  let word := UScalar.cast .U64 f
  let low := U64.wrapping_add word (correction f)
  let wrapped := U64.wrapping_add low 59#u64
  if low < word then .ok wrapped else if wrapped < low then .ok wrapped else .ok low

theorem reduce_value (n : U128) (out : U64) (accepted : reduce n = .ok out) :
    out.val = n.val % fieldModulus := by
  let f := foldedWord n
  let word := UScalar.cast .U64 f
  let low := U64.wrapping_add word (correction f)
  let wrapped := U64.wrapping_add low 59#u64
  let step := foldWord (foldWord n.val)
  have wordVal : word.val = foldWord n.val % wordSize := by
    rw [UScalar.cast_val_eq, folded_value]
    rfl
  have lowVal : low.val = step % wordSize := by
    rw [U64.wrapping_add_val_eq, wordVal, correction_value]
    unfold step foldWord wordSize
    rw [Nat.add_comm, UScalar.size_def]
    rfl
  have wrappedVal : wrapped.val = (low.val + 59) % wordSize := by
    rw [U64.wrapping_add_val_eq, UScalar.size_def]
    rfl
  have bound := U128.le_max n
  change n.val ≤ 340282366920938463463374607431768211455 at bound
  have smallCorrection : (correction f).val < wordSize := (correction f).bv.isLt
  have splitStep : step = word.val + (correction f).val := by
    rw [wordVal, correction_value, Nat.add_comm]
    rfl
  have wordBound : word.val < wordSize := word.bv.isLt
  have correctionBound : (correction f).val ≤ 3481 := by
    rw [correction_value]
    unfold foldWord wordSize
    omega
  have goalMod : n.val % fieldModulus = step % fieldModulus :=
    ((fold_mod _).trans (fold_mod n.val)).symm
  rw [goalMod]
  change (if low.val < word.val then Result.ok wrapped else if wrapped.val < low.val then .ok wrapped
    else .ok low) = .ok out at accepted
  unfold fieldModulus wordSize at *
  repeat' split at accepted
  all_goals rw [← Result.ok_injective accepted]
  all_goals omega

def mul (x y : U64) : Result U64 :=
  reduce (U128.wrapping_mul (UScalar.cast .U128 x) (UScalar.cast .U128 y))

theorem mul_value (x y out : U64) (accepted : mul x y = .ok out) :
    out.val = (x.val * y.val) % fieldModulus := by
  unfold mul at accepted
  rw [reduce_value _ out accepted, U128.wrapping_mul_val_eq, U64.cast_U128_val_eq,
    U64.cast_U128_val_eq]
  have bound : x.val * y.val < UScalar.size .U128 :=
    lt_of_le_of_lt (Nat.mul_le_mul (U64.le_max x) (U64.le_max y)) (by rw [UScalar.size_def]; decide)
  rw [Nat.mod_eq_of_lt bound]

end Nightstream.FieldWordArithmetic
