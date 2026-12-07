import ProtogaLattice.Foundations.Field.Fq2.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Wide reduction and carries for extension-field products
-/
set_option maxRecDepth 4096

namespace ProtogaLattice.Exec.Fq2

local instance : NeZero Native.P := ⟨by decide⟩

/-- The low 128 bits and carry count of one addition. -/
def add128 (x y : ℕ) : ℕ × ℕ := ((x + y) % (2 ^ 128), (x + y) / (2 ^ 128))

/-- Reduction of `lo + hi * 2^128` using `2^128 = 59^2 (mod q)`. -/
def reduceWide (lo hi : ℕ) : ℕ := (lo % Native.P + hi * 59 ^ 2) % Native.P

theorem add128_value (x y : ℕ) : (add128 x y).1 + (add128 x y).2 * 2 ^ 128 = x + y := by
  change (x + y) % (2 ^ 128) + (x + y) / (2 ^ 128) * (2 ^ 128) = x + y
  rw [Nat.mul_comm]
  exact Nat.mod_add_div (x + y) (2 ^ 128)

theorem add128_carry_le_one {x y : ℕ} (hx : x < 2 ^ 128) (hy : y < 2 ^ 128) :
    (add128 x y).2 ≤ 1 := by
  simp only [add128]
  omega

theorem reduceWide_eq (lo hi : ℕ) : reduceWide lo hi = (lo + hi * 2 ^ 128) % Native.P := by
  have h : 2 ^ 128 % Native.P = 59 ^ 2 := by norm_num [Native.P]
  simp only [reduceWide, Nat.add_mod, Nat.mul_mod, Nat.mod_mod, h]

/-- The real coordinate's two wrapping additions and the sum of their carries. -/
def fusedReal (a b c d : ℕ) : ℕ :=
  let bd := b * d
  let x := add128 (a * c) bd
  let y := add128 x.1 bd
  reduceWide y.1 (x.2 + y.2)

/-- The imaginary coordinate's one wrapping addition and its carry. -/
def fusedImag (a b c d : ℕ) : ℕ :=
  let x := add128 (a * d) (b * c)
  reduceWide x.1 x.2

theorem fusedReal_eq (a b c d : ℕ) : fusedReal a b c d = (a * c + 2 * (b * d)) % Native.P := by
  unfold fusedReal
  rw [reduceWide_eq]
  have x := add128_value (a * c) (b * d)
  have y := add128_value (add128 (a * c) (b * d)).1 (b * d)
  apply congrArg (fun x : ℕ => x % Native.P)
  calc
    (add128 (add128 (a * c) (b * d)).1 (b * d)).1 +
        ((add128 (a * c) (b * d)).2 + (add128 (add128 (a * c) (b * d)).1 (b * d)).2) * 2 ^ 128 =
      ((add128 (add128 (a * c) (b * d)).1 (b * d)).1 +
        (add128 (add128 (a * c) (b * d)).1 (b * d)).2 * 2 ^ 128) +
          (add128 (a * c) (b * d)).2 * 2 ^ 128 := by ring
    _ = ((add128 (a * c) (b * d)).1 + (add128 (a * c) (b * d)).2 * 2 ^ 128) + b * d := by rw [y]; omega
    _ = a * c + 2 * (b * d) := by rw [x]; omega

theorem fusedImag_eq (a b c d : ℕ) : fusedImag a b c d = (a * d + b * c) % Native.P := by
  unfold fusedImag
  rw [reduceWide_eq, add128_value]

theorem product_lt_128 (a b : Fin Native.P) : a.val * b.val < 2 ^ 128 := by
  have ha : a.val ≤ 2 ^ 64 - 1 := by have := a.isLt; simp only [Native.P] at *; omega
  have hb : b.val ≤ 2 ^ 64 - 1 := by have := b.isLt; simp only [Native.P] at *; omega
  have bound := Nat.mul_le_mul ha hb
  have constant : (2 ^ 64 - 1) * (2 ^ 64 - 1) < 2 ^ 128 := by decide
  exact Nat.lt_of_le_of_lt bound constant

/-- The additions in the fused multiply each return a single carry bit. -/
theorem fused_carries_le_one (a b c d : Fin Native.P) :
    (add128 (a.val * c.val) (b.val * d.val)).2 ≤ 1 ∧
    (add128 (add128 (a.val * c.val) (b.val * d.val)).1 (b.val * d.val)).2 ≤ 1 ∧
    (add128 (a.val * d.val) (b.val * c.val)).2 ≤ 1 := by
  refine ⟨add128_carry_le_one (product_lt_128 a c) (product_lt_128 b d), ?_,
    add128_carry_le_one (product_lt_128 a d) (product_lt_128 b c)⟩
  apply add128_carry_le_one _ (product_lt_128 b d)
  exact Nat.mod_lt _ (by decide)

/-- The fused coordinate calculation, as an extension field element. The reduction uses a natural-number
remainder. The word-level model agrees with it by `reducedWords_agrees` below. -/
def mulFused (x y : Fq2 Native.P 2) : Fq2 Native.P 2 :=
  ⟨Fin.ofNat Native.P (fusedReal x.re.val x.im.val y.re.val y.im.val),
    Fin.ofNat Native.P (fusedImag x.re.val x.im.val y.re.val y.im.val)⟩

theorem mulFused_eq (x y : Fq2 Native.P 2) : mulFused x y = x * y := by
  cases x with
  | mk a b =>
    cases y with
    | mk c d =>
      have real : Fin.ofNat Native.P ((a.val * c.val + 2 * (b.val * d.val)) % Native.P) =
          a * c + (2 : Fin Native.P) * (b * d) := by
        apply Fin.ext
        simp only [Fin.val_ofNat, Fin.val_add, Fin.val_mul]
        have two : ((2 : Fin Native.P) : ℕ) = 2 := by decide
        simp [Nat.add_mod, Nat.mul_mod, two]
      have imag : Fin.ofNat Native.P ((a.val * d.val + b.val * c.val) % Native.P) =
          a * d + b * c := by
        apply Fin.ext
        simp only [Fin.val_ofNat, Fin.val_add, Fin.val_mul]
        simp [Nat.add_mod, Nat.mul_mod]
      change Fq2.mk (Fin.ofNat Native.P (fusedReal a.val b.val c.val d.val))
          (Fin.ofNat Native.P (fusedImag a.val b.val c.val d.val)) =
        Fq2.mk (a * c + (2 : Fin Native.P) * (b * d)) (a * d + b * c)
      rw [fusedReal_eq, fusedImag_eq, real, imag]

/-- Low-word additions and discarded carries in the Rust pseudo-Mersenne reduction.
The input is the natural value of the supplied 128-bit word. -/
def foldedWord (p : ℕ) : ℕ :=
  let t := (p / 2^64) * 59 + p % 2^64
  let u := t % 2^64 + (t / 2^64) * 59
  let corrected := u % 2^64 + (if 2^64 ≤ u then 59 else 0)
  if corrected < Native.P then corrected else corrected - Native.P

theorem foldedWord_eq (p : ℕ) (hp : p < 2^128) : foldedWord p = p % Native.P := by
  let m : ℕ := 18446744073709551616
  let t := (p / m) * 59 + p % m
  let u := t % m + (t / m) * 59
  let z := u % m + (if m ≤ u then 59 else 0)
  change (if z < 18446744073709551557 then z else z - 18446744073709551557) = p % 18446744073709551557
  apply Native.mod_of_key (K := p / m + t / m + u / m)
  · dsimp [z, u, t, m]
    norm_num at hp ⊢
    split <;> omega
  · dsimp [z, u, t, m]
    norm_num at hp ⊢
    split <;> omega

/-- Model the final canonical word addition in the wide-product accumulator. -/
def reducedWords (p : ℕ) (carry : UInt64) : UInt64 :=
  Native.addmod (foldedWord p).toUInt64 (carry * 3481)

theorem reducedWords_eq (p : ℕ) (h : UInt64) (hp : p < 2^128) (hh : h.toNat ≤ 2^52) :
    (reducedWords p h).toNat = (p + h.toNat * 2^128) % Native.P := by
  have hz : foldedWord p < Native.P := by
    rw [foldedWord_eq p hp]
    exact Nat.mod_lt _ (by decide)
  have hc : h.toNat * 3481 < Native.P := by norm_num [Native.P] at hh ⊢; omega
  have hw : (foldedWord p).toUInt64.toNat = foldedWord p := by
    simp only [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (show foldedWord p < 2^64 by
      norm_num [Native.P] at hz ⊢; omega)]
  have hh' : (h * (3481 : UInt64)).toNat = h.toNat * 3481 := by
    simp only [UInt64.toNat_mul, UInt64.reduceToNat, Nat.mod_eq_of_lt (show h.toNat * 3481 < 2^64 by
      norm_num [Native.P] at hc ⊢; omega)]
  unfold reducedWords
  rw [Native.addmod_toNat _ _ (by simpa only [hw] using hz) (by simpa only [hh'] using hc), hw, hh', foldedWord_eq p hp]
  exact reduceWide_eq p h.toNat

/-- The modeled word implementation agrees with the accumulator's field-level reducer for its
full carry bound. The field equality follows from the carry correction and canonical word sum. -/
theorem reducedWords_agrees (p : ℕ) (h : UInt64) (hp : p < 2^128) (hh : h.toNat ≤ 2^52) :
    (reducedWords p h).toNat = reduceWide p h.toNat :=
  (reducedWords_eq p h hp hh).trans (reduceWide_eq p h.toNat).symm


/-- The first fold in the merged high-word reduction. -/
def mergedT (lo hi : ℕ) : ℕ :=
  lo / 2^64 * 59 + lo % 2^64 + hi * 3481

/-- The second fold and the carry correction before canonical subtraction. -/
def mergedCorrected (t : ℕ) : ℕ :=
  let u := t % 2^64 + (t / 2^64) * 59
  u % 2^64 + (if 2^64 ≤ u then 59 else 0)

def mergedWide (lo hi : ℕ) : ℕ :=
  let z := mergedCorrected (mergedT lo hi)
  if z < Native.P then z else z - Native.P

theorem merged_bounds (lo hi : ℕ) (hlo : lo < 2^128) (hhi : hi ≤ 2^52) :
    let t := mergedT lo hi
    let u := t % 2^64 + (t / 2^64) * 59
    hi * 3481 < 2^64 ∧ t < 61 * 2^64 ∧ t < 2^128 ∧ t / 2^64 ≤ 60 ∧
      (t / 2^64) * 59 < 2^64 ∧ u < 2 * 2^64 ∧ mergedCorrected t < 2^64 := by
  dsimp only
  have hmod := Nat.mod_lt lo (by decide : 0 < 2^64)
  have hdiv : lo / 2^64 < 2^64 := by
    apply Nat.div_lt_of_lt_mul
    simpa only [← pow_add] using hlo
  have ht : mergedT lo hi < 61 * 2^64 := by
    dsimp [mergedT]
    norm_num at *
    omega
  have hd : mergedT lo hi / 2^64 ≤ 60 := by
    apply Nat.le_of_lt_succ
    apply Nat.div_lt_of_lt_mul
    norm_num at ht ⊢
    omega
  have hu0 := Nat.mod_lt (mergedT lo hi) (by decide : 0 < 2^64)
  have hu : mergedT lo hi % 2^64 + mergedT lo hi / 2^64 * 59 < 2^64 + 3540 := by omega
  have hc : mergedCorrected (mergedT lo hi) < 2^64 := by
    dsimp [mergedCorrected]
    split <;> norm_num at * <;> omega
  refine ⟨?_, ht, ?_, hd, ?_, ?_, hc⟩ <;> norm_num at * <;> omega

theorem merged_corrected_mod (t : ℕ) (ht : t < 61 * 2^64) :
    (if mergedCorrected t < Native.P then mergedCorrected t else mergedCorrected t - Native.P) = t % Native.P := by
  let m : ℕ := 18446744073709551616
  let u := t % m + (t / m) * 59
  let z := u % m + (if m ≤ u then 59 else 0)
  change (if z < 18446744073709551557 then z else z - 18446744073709551557) = t % 18446744073709551557
  apply Native.mod_of_key (K := t / m + u / m)
  · dsimp [z, u, m]
    norm_num at ht ⊢
    split <;> omega
  · dsimp [z, u, m]
    norm_num at ht ⊢
    split <;> omega

theorem mergedT_mod (lo hi : ℕ) : (mergedT lo hi) % Native.P = reduceWide lo hi := by
  have he := Nat.mod_add_div lo (2^64)
  have hm : 2^64 = Native.P + 59 := by norm_num [Native.P]
  have h : lo = (lo % 2^64 + lo / 2^64 * 59) + Native.P * (lo / 2^64) := by
    calc
      lo = lo % 2^64 + 2^64 * (lo / 2^64) := he.symm
      _ = _ := by rw [hm]; ring
  have hc : lo % Native.P = (lo % 2^64 + lo / 2^64 * 59) % Native.P := by
    calc
      lo % Native.P = ((lo % 2^64 + lo / 2^64 * 59) + Native.P * (lo / 2^64)) % Native.P := congrArg (fun x => x % Native.P) h
      _ = _ := by simp [Nat.add_mod, Nat.mul_mod]
  unfold mergedT reduceWide
  rw [hc]
  simp only [Nat.add_mod, Nat.mul_mod, Nat.mod_mod]
  norm_num [pow_two]
  ac_rfl


theorem merged_mul_word (h : UInt64) (hh : h.toNat ≤ 2^52) :
    (h * (3481 : UInt64)).toNat = h.toNat * 3481 := by
  have hlt : h.toNat * 3481 < 2^64 := by norm_num at hh ⊢; omega
  simp only [UInt64.toNat_mul, UInt64.reduceToNat, Nat.mod_eq_of_lt hlt]

theorem merged_carry (lo hi : ℕ) (hlo : lo < 2^128) (hhi : hi ≤ 2^52) :
    let t := mergedT lo hi
    let a := t % 2^64
    let b := (t / 2^64) * 59
    let s := (a + b) % 2^64
    (s < a ↔ 2^64 ≤ a + b) ∧
      (s + (if 2^64 ≤ a + b then 59 else 0)) % 2^64 = mergedCorrected t := by
  dsimp only
  have hb := (merged_bounds lo hi hlo hhi).2.2.2.2.1
  have ha := Nat.mod_lt (mergedT lo hi) (by decide : 0 < 2^64)
  have hc := (merged_bounds lo hi hlo hhi).2.2.2.2.2.2
  have hsum : mergedT lo hi % 2^64 + mergedT lo hi / 2^64 * 59 < 2 * 2^64 := by omega
  have hcarry : ((mergedT lo hi % 2^64 + mergedT lo hi / 2^64 * 59) % 2^64 < mergedT lo hi % 2^64) ↔
      2^64 ≤ mergedT lo hi % 2^64 + mergedT lo hi / 2^64 * 59 := by omega
  refine ⟨hcarry, ?_⟩
  exact Nat.mod_eq_of_lt hc

theorem mergedWide_eq (lo hi : ℕ) (hlo : lo < 2^128) (hhi : hi ≤ 2^52) :
    mergedWide lo hi = (lo + hi * 2^128) % Native.P := by
  rw [mergedWide, merged_corrected_mod _ (merged_bounds lo hi hlo hhi).2.1, mergedT_mod, reduceWide_eq]


/-- The merged reduction using Rust's wrapping word additions and carry test. -/
def mergedWords (lo : ℕ) (hi : UInt64) : UInt64 :=
  let t := lo / 2^64 * 59 + lo % 2^64 + (hi * 3481).toNat
  let a := (t % 2^64).toUInt64
  let b := (t / 2^64).toUInt64 * 59
  let sum := a + b
  let corrected := sum + (if sum < a then 59 else 0)
  if corrected < (18446744073709551557 : UInt64) then corrected else corrected - (18446744073709551557 : UInt64)

theorem mergedWords_eq (lo : ℕ) (hi : UInt64) (hlo : lo < 2^128) (hhi : hi.toNat ≤ 2^52) :
    (mergedWords lo hi).toNat = (lo + hi.toNat * 2^128) % Native.P := by
  let t := mergedT lo hi.toNat
  let a := (t % 2^64).toUInt64
  let b := (t / 2^64).toUInt64 * (59 : UInt64)
  let s := a + b
  let z := s + (if s < a then 59 else 0)
  have bounds := merged_bounds lo hi.toNat hlo hhi
  have ha : a.toNat = t % 2^64 := by
    simp [a, Nat.toUInt64_eq]
  have hb : b.toNat = t / 2^64 * 59 := by
    have hd : t / 2^64 < 2^64 := by dsimp [t]; omega
    have hm : t / 2^64 * 59 < 2^64 := bounds.2.2.2.2.1
    simp only [b, UInt64.toNat_mul, Nat.toUInt64_eq, UInt64.toNat_ofNat', UInt64.reduceToNat]
    rw [Nat.mod_eq_of_lt hd, Nat.mod_eq_of_lt hm]
  have hs : s.toNat = (t % 2^64 + t / 2^64 * 59) % 2^64 := by
    simp [s, UInt64.toNat_add, ha, hb]
  have carry : s < a ↔ 2^64 ≤ t % 2^64 + t / 2^64 * 59 := by
    rw [UInt64.lt_iff_toNat_lt, hs, ha]
    exact (merged_carry lo hi.toNat hlo hhi).1
  have hz : z.toNat = mergedCorrected t := by
    simp only [z, UInt64.toNat_add, hs]
    rw [show (if s < a then (59 : UInt64) else 0).toNat =
        (if 2^64 ≤ t % 2^64 + t / 2^64 * 59 then 59 else 0) by
      by_cases h : s < a
      · simp only [ite_eq_left h, ite_eq_left (carry.mp h), UInt64.reduceToNat]
      · simp only [ite_eq_right h, ite_eq_right ((not_congr carry).mp h), UInt64.reduceToNat]]
    exact (merged_carry lo hi.toNat hlo hhi).2
  have ht : lo / 2^64 * 59 + lo % 2^64 + (hi * 3481).toNat = t := by
    simp [t, mergedT, merged_mul_word hi hhi]
  unfold mergedWords
  rw [ht]
  change (if z < (18446744073709551557 : UInt64) then z else z - (18446744073709551557 : UInt64)).toNat = _
  rw [Native.canon_toNat, hz]
  exact mergedWide_eq lo hi.toNat hlo hhi

end ProtogaLattice.Exec.Fq2
