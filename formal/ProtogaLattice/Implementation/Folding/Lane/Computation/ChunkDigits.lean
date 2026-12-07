import ProtogaLattice.Implementation.Folding.Lane.Computation.Encode

/-!
# Chunked balanced-ternary digits

The wide encoder adds the reach of 40 balanced digits to the absolute centred value, reads five
base-`3^8` chunks, and restores the sign. `laneDigitsFast_eq` proves that its mathematical digits
and outside flag equal `laneDigitsR` at every width. `outsideFast_eq` and
`LaneLayoutC.outsideCountFast_eq` prove the separate reach-table test and guarded total.

`centreWord_correct` and `absCentreWord_correct` establish the centering and absolute-value word
arithmetic. The shift and xor sign restoration for a small digit are 64-bit identities. The model
does not cover Rust's `Fq::from_i64` implementation.
-/

namespace ProtogaLattice.Exec

variable {q : ℕ}

/-- Base-three digits of the offset magnitude, shifted from 0,1,2 to -1,0,1. -/
def offsetRounds : ℕ → ℤ → List ℤ × ℤ
  | 0, u => ([], u)
  | n + 1, u =>
    ((u % 3 - 1) :: (offsetRounds n (u / 3)).1, (offsetRounds n (u / 3)).2)

/-- Adding the reach of `n` balanced digits maps ordinary to balanced digits. -/
theorem offsetRounds_eq (n : ℕ) (c : ℤ) :
    offsetRounds n (c + balReach 3 1 n) = ternaryRounds n c := by
  induction n generalizing c with
  | zero => simp [offsetRounds, balReach_zero, ternaryRounds]
  | succ n ih =>
    rw [balReach_three_succ]
    have hd : (c + (1 + 3 * balReach 3 1 n)) % 3 - 1 = c - 3 * ((c + 1) / 3) := by omega
    have hr : (c + (1 + 3 * balReach 3 1 n)) / 3 = (c + 1) / 3 + balReach 3 1 n := by omega
    rw [offsetRounds, ternaryRounds_succ, hd, hr, ih]

/-- Balanced ternary is odd, including its remaining carry. -/
theorem ternaryRounds_neg (n : ℕ) (c : ℤ) :
    ternaryRounds n (-c) = ((ternaryRounds n c).1.map (- ·), -(ternaryRounds n c).2) := by
  induction n generalizing c with
  | zero => simp [ternaryRounds]
  | succ n ih =>
    have hdiv : (-c + 1) / 3 = -((c + 1) / 3) := by omega
    rw [ternaryRounds_succ, ternaryRounds_succ, hdiv, ih]
    simp only [List.map_cons]
    congr 2
    omega

/-- Each offset digit is the corresponding ordinary base-three digit minus one. -/
theorem offsetRounds_get (n i : ℕ) (u : ℤ) (hi : i < n) :
    (offsetRounds n u).1.getD i 0 = (u / 3 ^ i) % 3 - 1 := by
  induction n generalizing i u with
  | zero => omega
  | succ n ih =>
    cases i with
    | zero => simp [offsetRounds]
    | succ i =>
      rw [offsetRounds, List.getD_cons_succ, ih i (u / 3) (by omega)]
      rw [Int.ediv_ediv]
      simp only [show ¬((3 : ℤ) < 0 ∧ ¬3 ^ i ∣ u / 3) by omega, ↓reduceIte, sub_zero]
      rw [pow_succ]
      ring_nf

/-- Extracting a digit from an eight-trit chunk matches its digit in the source. -/
theorem chunk8_digit (u i : ℕ) (hi : i < 8) :
    (u % 6561) / 3 ^ i % 3 = u / 3 ^ i % 3 := by
  interval_cases i <;> norm_num at * <;> omega

/-- The analogous identity for a four-trit chunk. -/
theorem chunk4_digit (u i : ℕ) (hi : i < 4) :
    (u % 81) / 3 ^ i % 3 = u / 3 ^ i % 3 := by
  interval_cases i <;> norm_num at * <;> omega

/-- A digit from chunk `block` is the corresponding global digit. -/
theorem chunk8_global (u block i : ℕ) (hi : i < 8) :
    ((u / 6561 ^ block) % 6561) / 3 ^ i % 3 = u / 3 ^ (8 * block + i) % 3 := by
  rw [chunk8_digit _ _ hi, Nat.div_div_eq_div_mul]
  congr 2
  simp only [pow_add, pow_mul]
  norm_num

/-- The same global-index identity for four-trit chunks. -/
theorem chunk4_global (u block i : ℕ) (hi : i < 4) :
    ((u / 81 ^ block) % 81) / 3 ^ i % 3 = u / 3 ^ (4 * block + i) % 3 := by
  rw [chunk4_digit _ _ hi, Nat.div_div_eq_div_mul]
  congr 2
  simp only [pow_add, pow_mul]
  norm_num

/-- After extracting `n` ordinary digits, the remaining word is the quotient by `3^n`. -/
theorem offsetRounds_rest (n : ℕ) (u : ℤ) : (offsetRounds n u).2 = u / 3 ^ n := by
  induction n generalizing u with
  | zero => simp [offsetRounds]
  | succ n ih =>
    rw [offsetRounds, ih, Int.ediv_ediv]
    simp only [show ¬((3 : ℤ) < 0 ∧ ¬3 ^ n ∣ u / 3) by omega, ↓reduceIte, sub_zero]
    rw [pow_succ]
    ring_nf

/-- The Rust eight-trit quotient and remainder produce the offset round's digit. -/
theorem chunk8_offset_digit (n u block i : ℕ) (hi : i < 8) (hn : 8 * block + i < n) :
    (offsetRounds n (u : ℤ)).1.getD (8 * block + i) 0 =
      (((u / 6561 ^ block % 6561) / 3 ^ i % 3 : ℕ) : ℤ) - 1 := by
  rw [offsetRounds_get n (8 * block + i) (u : ℤ) hn, chunk8_global u block i hi]
  rw [Int.natCast_mod, Int.natCast_ediv, Int.natCast_pow]
  norm_num

/-- The four-trit form has the same meaning. -/
theorem chunk4_offset_digit (n u block i : ℕ) (hi : i < 4) (hn : 4 * block + i < n) :
    (offsetRounds n (u : ℤ)).1.getD (4 * block + i) 0 =
      (((u / 81 ^ block % 81) / 3 ^ i % 3 : ℕ) : ℤ) - 1 := by
  rw [offsetRounds_get n (4 * block + i) (u : ℤ) hn, chunk4_global u block i hi]
  rw [Int.natCast_mod, Int.natCast_ediv, Int.natCast_pow]
  norm_num

def offset40 (m : ℕ) : ℕ := m + 6078832729528464400

theorem reach40 : balReach 3 1 40 = 6078832729528464400 := by
  simp only [balReach, Finset.sum_range_succ, Finset.sum_range_zero]
  norm_num

/-- Each low digit of the positive-magnitude implementation equals a balanced round. -/
theorem chunk40_low (m i : ℕ) (hi : i < 40) :
    (ternaryRounds 40 (m : ℤ)).1.getD i 0 =
      (((offset40 m / 6561 ^ (i / 8) % 6561) / 3 ^ (i % 8) % 3 : ℕ) : ℤ) - 1 := by
  have he : 8 * (i / 8) + i % 8 = i := by omega
  have hu : ((offset40 m : ℕ) : ℤ) = (m : ℤ) + balReach 3 1 40 := by
    simp [offset40, reach40]
  have h := chunk8_offset_digit 40 (offset40 m) (i / 8) (i % 8) (by omega) (by omega)
  rw [he, hu, offsetRounds_eq] at h
  exact h

/-- The quotient after the five eight-trit chunks is the balanced high carry. -/
theorem chunk40_high (m : ℕ) :
    (ternaryRounds 40 (m : ℤ)).2 = ((offset40 m / 6561 ^ 5 : ℕ) : ℤ) := by
  have hu : ((offset40 m : ℕ) : ℤ) = (m : ℤ) + balReach 3 1 40 := by simp [offset40, reach40]
  have h := offsetRounds_rest 40 (offset40 m : ℤ)
  rw [hu, offsetRounds_eq] at h
  rw [h, ← hu, Int.natCast_ediv, Int.natCast_pow]
  norm_num

theorem ternaryRounds_length (n : ℕ) (c : ℤ) : (ternaryRounds n c).1.length = n := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih => simp [ternaryRounds, ih]

/-- For centred u64 residues, the high quotient is a valid balanced digit. -/
theorem chunk40_high_le_one (m : ℕ) (hm : m ≤ 2 ^ 63) : offset40 m / 6561 ^ 5 ≤ 1 := by
  simp only [offset40]
  norm_num at *
  omega

/-- The 41st balanced digit is the final quotient of the five chunks. -/
theorem chunk41_high (m : ℕ) (hm : m ≤ 2 ^ 63) :
    (ternaryRounds 41 (m : ℤ)).1.getD 40 0 = ((offset40 m / 6561 ^ 5 : ℕ) : ℤ) := by
  have hl : (ternaryRounds 40 (m : ℤ)).1.length = 40 := ternaryRounds_length _ _
  rw [show 41 = 40 + 1 by decide, ternaryRounds_add, List.getD_append_right _ _ _ _ (by omega), hl]
  rw [Nat.sub_self, ternaryRounds_succ, List.getD_cons_zero, chunk40_high]
  have h := chunk40_high_le_one m hm
  have hh : ((offset40 m / 6561 ^ 5 : ℕ) : ℤ) ≤ 1 := by exact_mod_cast h
  have hz : (0 : ℤ) ≤ ((offset40 m / 6561 ^ 5 : ℕ) : ℤ) := by omega
  omega

/-- Inserting the high digit does not change any of the low forty digits. -/
theorem chunk41_low (m i : ℕ) (hi : i < 40) :
    (ternaryRounds 41 (m : ℤ)).1.getD i 0 =
      (((offset40 m / 6561 ^ (i / 8) % 6561) / 3 ^ (i % 8) % 3 : ℕ) : ℤ) - 1 := by
  have hl : (ternaryRounds 40 (m : ℤ)).1.length = 40 := ternaryRounds_length _ _
  rw [show 41 = 40 + 1 by decide, ternaryRounds_add, List.getD_append _ _ _ _ (by omega)]
  exact chunk40_low m i hi

def chunkMagnitudeDigit (m i : ℕ) : ℤ :=
  if i < 40 then (((offset40 m / 6561 ^ (i / 8) % 6561) / 3 ^ (i % 8) % 3 : ℕ) : ℤ) - 1
  else if i = 40 then ((offset40 m / 6561 ^ 5 : ℕ) : ℤ) else 0

def chunkSignedDigit (c : ℤ) (i : ℕ) : ℤ :=
  if c < 0 then -chunkMagnitudeDigit c.natAbs i else chunkMagnitudeDigit c.natAbs i

theorem chunkMagnitudeDigit_eq (m i : ℕ) (hm : m ≤ 2 ^ 63) :
    chunkMagnitudeDigit m i = (ternaryRounds 41 (m : ℤ)).1.getD i 0 := by
  by_cases h : i < 40
  · rw [chunkMagnitudeDigit, ite_eq_left h]
    exact (chunk41_low m i h).symm
  · by_cases h40 : i = 40
    · subst i
      simp only [chunkMagnitudeDigit, show ¬ 40 < 40 by decide, ite_false, ite_true]
      exact (chunk41_high m hm).symm
    · have hlen : (ternaryRounds 41 (m : ℤ)).1.length ≤ i := by rw [ternaryRounds_length]; omega
      rw [List.getD_eq_default _ _ hlen]
      simp [chunkMagnitudeDigit, h, h40]

theorem chunkSignedDigit_eq (c : ℤ) (i : ℕ) (hm : c.natAbs ≤ 2 ^ 63) :
    chunkSignedDigit c i = (ternaryRounds 41 c).1.getD i 0 := by
  unfold chunkSignedDigit
  by_cases hc : c < 0
  · rw [ite_eq_left hc, chunkMagnitudeDigit_eq _ _ hm]
    have hneg : c = -((c.natAbs : ℕ) : ℤ) := by rw [Int.natCast_natAbs, abs_of_neg hc]; omega
    rw [hneg, ternaryRounds_neg]
    simpa using (List.getD_map (ternaryRounds 41 (c.natAbs : ℤ)).1 0 (n := i) (fun x : ℤ => -x)).symm
  · rw [ite_eq_right hc, chunkMagnitudeDigit_eq _ _ hm, Int.natAbs_of_nonneg (by omega)]

/-- All centered residues at the v1 field size have a magnitude that fits signed 64 bits. -/
theorem centre_natAbs_le [NeZero q] (hq : q ≤ 2 ^ 64) (z : Fin q) :
    (centre z).natAbs ≤ 2 ^ 63 := by
  have ha := z.isLt
  have bound : |centre z| ≤ (2 ^ 63 : ℤ) := by
    rw [abs_le]
    unfold centre
    split_ifs <;> omega
  have cast : ((centre z).natAbs : ℤ) ≤ (2 ^ 63 : ℤ) := by
    rw [Int.natCast_natAbs]
    exact bound
  exact_mod_cast cast

/-- The fast 40+1 encoding gives the existing digits on every width at least 41. -/
theorem chunkWide_eq [Fact q.Prime] (hq : q ≤ 2 ^ 64) (w : ℕ) (z : Fin q) (hw : 41 ≤ w) :
    (fun i => chunkSignedDigit (centre z) i, (0 : Fin q)) = laneDigitsR w z := by
  have hfit : |centre z| ≤ balReach 3 1 w :=
    (abs_centre_le_balReach41_of_le hq z).trans (balReach_three_mono hw)
  have hrest : (ternaryRounds 41 (centre z)).2 = 0 :=
    (ternaryRounds_of_le 41 _ (abs_centre_le_balReach41_of_le hq z)).symm ▸ rfl
  have hmin : 41 ≤ min w 64 := by omega
  apply Prod.ext
  · funext i
    change chunkSignedDigit (centre z) i = (laneDigitsR w z).1 i
    rw [chunkSignedDigit_eq _ _ (centre_natAbs_le hq z)]
    change (ternaryRounds 41 (centre z)).1.getD i 0 =
      (ternaryRounds (min w 64) (centre z)).1.getD i 0
    have h := getD_ternaryRounds_add hrest (min w 64 - 41) i
    rw [show 41 + (min w 64 - 41) = min w 64 by omega] at h
    exact h.symm
  · exact (laneDigitsR_of_fits hq hfit).2.symm

/-- The signed xor-and-subtract idiom used on the small extracted digit. -/
theorem xorSign_small (d : ℤ) (negative : Bool) (hd : d = -1 ∨ d = 0 ∨ d = 1) :
    (((BitVec.ofInt 64 d).xor (BitVec.ofInt 64 (if negative then -1 else 0))) -
      BitVec.ofInt 64 (if negative then -1 else 0)).toInt = if negative then -d else d := by
  rcases hd with rfl | rfl | rfl <;> cases negative <;> decide

/-- The recurrence used to build the u64 reach table. -/
def reachFast : ℕ → ℕ
  | 0 => 0
  | n + 1 => 3 * reachFast n + 1

theorem reachFast_eq (n : ℕ) : (reachFast n : ℤ) = balReach 3 1 n := by
  induction n with
  | zero => simp [reachFast, balReach_zero]
  | succ n ih =>
    rw [reachFast, balReach_three_succ]
    push_cast
    rw [ih]
    ring

/-- Every table entry used by the implementation fits a u64 without wrapping. -/
theorem reachFast_word (n : ℕ) (hn : n ≤ 40) : reachFast n < 2 ^ 64 := by
  have bound : balReach 3 1 n ≤ balReach 3 1 40 := balReach_three_mono hn
  rw [reach40, ← reachFast_eq] at bound
  have b : reachFast n ≤ 6078832729528464400 := by exact_mod_cast bound
  omega

def outsideFast [NeZero q] (w : ℕ) (z : Fin q) : Fin q :=
  if w < 41 ∧ reachFast w < (centre z).natAbs then 1 else 0

/-- The table comparison equals the old nonzero-remainder predicate at every width. -/
theorem outsideFast_eq [Fact q.Prime] (hq : q ≤ 2 ^ 64) (w : ℕ) (z : Fin q) :
    outsideFast w z = (laneDigitsR w z).2 := by
  have hcmp : reachFast w < (centre z).natAbs ↔ balReach 3 1 w < |centre z| := by
    have hc : ((reachFast w : ℕ) : ℤ) < ((centre z).natAbs : ℤ) ↔
        balReach 3 1 w < |centre z| := by rw [reachFast_eq, Int.natCast_natAbs]
    exact_mod_cast hc
  by_cases hf : |centre z| ≤ balReach 3 1 w
  · have no : ¬ (w < 41 ∧ reachFast w < (centre z).natAbs) := by
      intro h
      exact (not_lt_of_ge hf) (hcmp.mp h.2)
    rw [outsideFast, ite_eq_right no, (laneDigitsR_of_fits hq hf).2]
  · have hw : w < 41 := by
      by_contra h
      have bound := (abs_centre_le_balReach41_of_le hq z).trans (balReach_three_mono (show 41 ≤ w by omega))
      exact hf bound
    have hl : reachFast w < (centre z).natAbs := hcmp.mpr (lt_of_not_ge hf)
    have hn : (laneDigitsR w z).2 ≠ 0 := fun h => hf ((laneDigitsR_outside_eq_zero_iff hq w z).mp h)
    have hr : (ternaryRounds (min w 64) (centre z)).2 ≠ 0 := by
      intro h
      apply hn
      simp [laneDigitsR, h]
    simp [outsideFast, hw, hl, laneDigitsR, hr]

/-- The offset is below `2^64`, so the optimized addition cannot wrap. -/
theorem offset40_word [NeZero q] (hq : q ≤ 2 ^ 64) (z : Fin q) :
    offset40 (centre z).natAbs < 2 ^ 64 := by
  have h := centre_natAbs_le hq z
  simp only [offset40]
  omega

/-- Four-trit and eight-trit extraction produce the same low digit. -/
theorem chunk40_four_eq_eight (m i : ℕ) (hi : i < 40) :
    ((offset40 m / 81 ^ (i / 4) % 81) / 3 ^ (i % 4) % 3) =
      ((offset40 m / 6561 ^ (i / 8) % 6561) / 3 ^ (i % 8) % 3) := by
  have he : 4 * (i / 4) + i % 4 = i := by omega
  have hu : ((offset40 m : ℕ) : ℤ) = (m : ℤ) + balReach 3 1 40 := by simp [offset40, reach40]
  have h := chunk4_offset_digit 40 (offset40 m) (i / 4) (i % 4) (by omega) (by omega)
  rw [he, hu, offsetRounds_eq, chunk40_low m i hi] at h
  exact_mod_cast (show (((offset40 m / 81 ^ (i / 4) % 81) / 3 ^ (i % 4) % 3 : ℕ) : ℤ) =
    (((offset40 m / 6561 ^ (i / 8) % 6561) / 3 ^ (i % 8) % 3 : ℕ) : ℤ) by omega)

/-- Every digit passed to the xor sign restoration is -1, 0, or 1. -/
theorem chunkMagnitudeDigit_small (m i : ℕ) (hm : m ≤ 2 ^ 63) :
    chunkMagnitudeDigit m i = -1 ∨ chunkMagnitudeDigit m i = 0 ∨ chunkMagnitudeDigit m i = 1 := by
  by_cases hi : i < 40
  · rw [chunkMagnitudeDigit, ite_eq_left hi]
    have h := Nat.mod_lt ((offset40 m / 6561 ^ (i / 8) % 6561) / 3 ^ (i % 8)) (by decide : 0 < 3)
    omega
  · by_cases h40 : i = 40
    · rw [chunkMagnitudeDigit, ite_eq_right hi, ite_eq_left h40]
      have h := chunk40_high_le_one m hm
      omega
    · simp [chunkMagnitudeDigit, hi, h40]

/-- The sign-mask word code agrees with signed digit selection. -/
theorem xorSign_chunk (m i : ℕ) (negative : Bool) (hm : m ≤ 2 ^ 63) :
    (((BitVec.ofInt 64 (chunkMagnitudeDigit m i)).xor (BitVec.ofInt 64 (if negative then -1 else 0))) -
      BitVec.ofInt 64 (if negative then -1 else 0)).toInt =
        if negative then -chunkMagnitudeDigit m i else chunkMagnitudeDigit m i :=
  xorSign_small _ _ (chunkMagnitudeDigit_small m i hm)

/-- The implementation uses scalar rounds below width 41 and chunks at wider spans. -/
def laneDigitsFast [NeZero q] (width : ℕ) (z : Fin q) : (ℕ → ℤ) × Fin q :=
  if 41 ≤ width then (fun i => chunkSignedDigit (centre z) i, 0) else laneDigitsR width z

/-- Equality holds at every width, including 0, 1, 40, 41, and widths past 64. -/
theorem laneDigitsFast_eq [Fact q.Prime] (hq : q ≤ 2 ^ 64) (width : ℕ) (z : Fin q) :
    laneDigitsFast width z = laneDigitsR width z := by
  unfold laneDigitsFast
  split_ifs with h
  · exact chunkWide_eq hq width z h
  · rfl

namespace LaneLayoutC

variable {q ℓz m N : ℕ} [Fact q.Prime] (L : LaneLayoutC ℓz m N)

/-- The unchanged count loop with the new table comparison and the width-zero guard. -/
def outsideCountFast (z : Fin (2 ^ ℓz) → Fin q) : Fin q :=
  sumFin fun c : Fin (2 ^ ℓz) =>
    if 0 < L.span.width ((binEquiv ℓz).symm c) then
      outsideFast (L.span.width ((binEquiv ℓz).symm c)) (z c)
    else 0

theorem outsideCountFast_eq (hq : q ≤ 2 ^ 64) (z : Fin (2 ^ ℓz) → Fin q) :
    L.outsideCountFast z = L.outsideCountR z := by
  unfold outsideCountFast outsideCountR
  congr 1
  funext c
  split_ifs
  · exact outsideFast_eq hq _ _
  · rfl

/-- The retained CPU witness and span check match an accepted canonical encoding exactly when
every assigned column of positive width fits. The count is needed even if two truncated
encodings have the same digits. -/
theorem retainedEncoding_eq_iff (hq : q ≤ 2 ^ 64) (hcols : 2 ^ ℓz < q)
    (z : Fin (2 ^ ℓz) → Fin q) :
    (L.encodeLaneR z, L.outsideCountFast z) = (L.encodeLaneC z, 0) ↔
      ∀ c, 1 ≤ L.span.width c →
        |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (L.span.width c) := by
  rw [L.outsideCountFast_eq hq]
  constructor
  · intro same
    exact (L.outsideCountR_eq_zero_iff hq hcols z).mp (congrArg Prod.snd same)
  · intro fits
    rw [L.encodeLaneR_eq hq z fits, (L.outsideCountR_eq_zero_iff hq hcols z).mpr fits]

end LaneLayoutC

/-- The loop's repeated divisions are the powers used by the digit model. -/
def chunkQuotient : ℕ → ℕ → ℕ
  | 0, u => u
  | n + 1, u => chunkQuotient n (u / 6561)

theorem chunkQuotient_eq (n u : ℕ) : chunkQuotient n u = u / 6561 ^ n := by
  induction n generalizing u with
  | zero => simp [chunkQuotient]
  | succ n ih =>
    rw [chunkQuotient, ih, Nat.div_div_eq_div_mul, pow_succ]
    congr 1
    omega

/-- Every eight-trit remainder fits the u16 cast. -/
theorem chunk8_fits_u16 (u : ℕ) : u % 6561 < 2 ^ 16 := by
  have h := Nat.mod_lt u (by decide : 0 < 6561)
  omega

/-- Arithmetic shift by 63 makes the sign mask used by the implementation. -/
theorem signShift_word (x : BitVec 64) :
    x.sshiftRight 63 = if x.toInt < 0 then BitVec.ofInt 64 (-1) else 0 := by
  rw [BitVec.sshiftRight_eq, Int.shiftRight_eq_div_pow]
  have lo := @BitVec.le_two_mul_toInt 64 x
  have hi := @BitVec.two_mul_toInt_lt 64 x
  norm_num at lo hi ⊢
  split_ifs with h
  · have d : x.toInt / 9223372036854775808 = -1 := by omega
    rw [d]
    rfl
  · have d : x.toInt / 9223372036854775808 = 0 := by omega
    rw [d]
    rfl

end ProtogaLattice.Exec

namespace ProtogaLattice.Exec

local instance : NeZero Native.P := ⟨by decide⟩

/-- Read a 64-bit word as a signed two's-complement integer. -/
def signedWord64 (v : ℕ) : ℤ :=
  if v < 2 ^ 63 then v else (v : ℤ) - 2 ^ 64

/-- Rust's sign test for `((q - 1) / 2).wrapping_sub(v)`. -/
def centreAboveWord (v : ℕ) : Bool :=
  ((9223372036854775778 + 2 ^ 64 - v) % 2 ^ 64) / 2 ^ 63 == 1

/-- Rust's wrapping subtraction of q, before its cast to i64. -/
def centreWord (v : ℕ) : ℕ :=
  (v + 2 ^ 64 - if centreAboveWord v then Native.P else 0) % 2 ^ 64

theorem centreAboveWord_eq (v : ℕ) (hv : v < Native.P) :
    centreAboveWord v = decide (9223372036854775778 < v) := by
  unfold centreAboveWord Native.P at *
  norm_num at *
  by_cases h : v ≤ 9223372036854775778
  · have hq : (9223372036854775778 + 18446744073709551616 - v) % 18446744073709551616 / 9223372036854775808 = 0 := by omega
    simp [hq, h, Nat.not_lt_of_ge]
  · have hq : (9223372036854775778 + 18446744073709551616 - v) % 18446744073709551616 / 9223372036854775808 = 1 := by omega
    simp [hq, h, Nat.lt_of_not_ge]

theorem centreWord_eq (v : ℕ) (hv : v < Native.P) :
    centreWord v = if v ≤ 9223372036854775778 then v else v + 59 := by
  unfold centreWord
  rw [centreAboveWord_eq v hv]
  unfold Native.P at hv ⊢
  norm_num at *
  split_ifs <;> omega

/-- The Rust centering word denotes Lean's centered residue. -/
theorem centreWord_correct (z : Fin Native.P) : signedWord64 (centreWord z.val) = centre z := by
  have hz := z.isLt
  rw [centreWord_eq z.val hz]
  unfold signedWord64 centre Native.P at *
  norm_num at *
  split_ifs <;> omega

/-- Rust's xor sign mask gives the absolute value of any signed 64-bit word. -/
theorem absMaskWord (x : BitVec 64) :
    ((x.xor (x.sshiftRight 63)) - x.sshiftRight 63).toNat = x.toInt.natAbs := by
  rw [BitVec.xor_eq, signShift_word]
  by_cases h : x.toInt < 0
  · rw [ite_eq_left h]
    have ones : BitVec.ofInt 64 (-1) = BitVec.allOnes 64 := by decide
    rw [ones, BitVec.xor_allOnes]
    have eqneg : ~~~x - BitVec.allOnes 64 = -x := by
      rw [← BitVec.neg_one_eq_allOnes, BitVec.sub_eq_add_neg]
      simp [BitVec.neg_eq_not_add]
    rw [eqneg]
    have hm : x.msb = true := by rw [BitVec.msb_eq_toInt]; simp [h]
    rw [BitVec.toInt_eq_neg_toNat_neg_of_msb_true hm, Int.natAbs_neg, Int.natAbs_natCast]
  · rw [ite_eq_right h]
    have hm : x.msb = false := by rw [BitVec.msb_eq_toInt]; simp [h]
    rw [BitVec.toInt_eq_toNat_of_msb hm, Int.natAbs_natCast]
    simp

/-- Reading a bounded machine word as i64 matches `signedWord64`. -/
theorem signedWord64_toInt (v : ℕ) (hv : v < 2 ^ 64) :
    (BitVec.ofNat 64 v).toInt = signedWord64 v := by
  rw [BitVec.toInt_eq_toNat_cond, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hv]
  unfold signedWord64
  norm_num
  split_ifs <;> omega

/-- The centering word and absolute-value mask produce the mathematical magnitude. -/
theorem absCentreWord_correct (z : Fin Native.P) :
    let x := BitVec.ofNat 64 (centreWord z.val)
    ((x.xor (x.sshiftRight 63)) - x.sshiftRight 63).toNat = (centre z).natAbs := by
  dsimp only
  rw [absMaskWord, signedWord64_toInt]
  · rw [centreWord_correct]
  · unfold centreWord
    exact Nat.mod_lt _ (by decide)

/-- The centered v1 residue is never i64::MIN, so its absolute value cannot overflow. -/
theorem centre_v1_natAbs_lt (z : Fin Native.P) : (centre z).natAbs < 2 ^ 63 := by
  have hz := z.isLt
  have h : |centre z| ≤ (9223372036854775778 : ℤ) := by
    rw [abs_le]
    unfold centre Native.P at *
    norm_num at *
    split_ifs <;> omega
  have cast : ((centre z).natAbs : ℤ) ≤ 9223372036854775778 := by
    rw [Int.natCast_natAbs]
    exact h
  have b : (centre z).natAbs ≤ 9223372036854775778 := by exact_mod_cast cast
  omega

end ProtogaLattice.Exec
