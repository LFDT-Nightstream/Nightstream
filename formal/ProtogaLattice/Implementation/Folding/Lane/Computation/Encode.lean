import ProtogaLattice.Implementation.Folding.Lane.Computation.Layout

/-!
# DR-030: Rust's encoding on the lane cube, its digits and its count

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, sections 1 and 3, and Rust's
`backend::Secret::lane_digits`, `ternary_step` and `lane::claims::encode`. Rust does not compute
`encodeLaneC` as Lean states it. It truncates each column's balanced ternary digits to the
column's width, at most `64` of them, and counts the columns whose centred value is left over;
the count is added to round 0's value at `0`, so a column that does not fit fails the round's sum
check. Here Rust's functions are stated over `ℤ` and proved to be Lean's on every assignment that
fits. Rust's words are `i64`, and every value here is below `2^63` in size (`centre`, `q ≤ 2^64`),
so its arithmetic is the integers'. `ternary_step`'s two word tricks are stated on the words read
in `ℤ`, a wrapping operation being its integer result modulo `2^64`; the rest's test
`(c | −c) >> 63`, a bit operation, is read as `c ≠ 0` and not stated.

* `ternaryStep`, `ternaryRounds`: Rust's `ternary_step` and its rounds. `ternaryStep_eq`: a round
  is `balDigits`' unclamped round, digit `c − 3 ⌊(c + 1)/3⌋` and rest `⌊(c + 1)/3⌋`.
  `multipleOf3_word` and `divThree_word`: `ternary_step`'s test of a multiple of `3` and its exact
  division by `3`, both by `3`'s inverse modulo `2^64`, on words below `2^63` in size.
* `ternaryRounds_of_le`: on `|c| ≤ balReach 3 1 n`, `n` rounds give `balDigits 3 1 n c` and the
  rest `0`. `abs_le_of_ternaryRounds`: a rest of `0` after `n` rounds means `|c| ≤ balReach 3 1 n`.
* `laneDigitsR`: `Secret::lane_digits`, `min(width, 64)` rounds from `centre z`, then the rest's
  test. `laneDigitsR_of_fits` and `laneDigitsR_outside_eq_zero_iff`: for `q ≤ 2^64`, on a value
  that fits its width the digits are `balDigit 3 1 width`, and the test is `0` exactly when the
  value fits.
* `encodeLaneR`: `lane::claims::encode`'s `w₁`. `encodeLaneR_eq`: it is `encodeLaneC z` when every
  column of positive width fits.
* `outsideCountR`: `encode`'s count. `outsideCountR_eq_zero_iff`: for `2^{ℓz} < q` it is `0`
  exactly when every column of positive width fits; `add_count_round_iff`: round 0's values with
  the count added at `0` sum to the claim exactly when the count is `0`.
-/

namespace ProtogaLattice.Exec

open Finset

variable {q : ℕ}

/-! ## Rust's rounds -/

/-- Rust's `ternary_step` on `c`: the digit `d ∈ {−1, 0, 1}` with `c ≡ d (mod 3)`, `1` when
`c − 1` is a multiple of `3`, `−1` when `c + 1` is, and `0` otherwise; and the rest `(c − d)/3`. -/
def ternaryStep (c : ℤ) : ℤ × ℤ :=
  let d : ℤ := (if (c - 1) % 3 = 0 then 1 else 0) - (if (c + 1) % 3 = 0 then 1 else 0)
  (d, (c - d) / 3)

/-- `n` rounds of `ternaryStep` from `c`: the digits, lowest first, and the rest. -/
def ternaryRounds : ℕ → ℤ → List ℤ × ℤ
  | 0, c => ([], c)
  | n + 1, c =>
    ((ternaryStep c).1 :: (ternaryRounds n (ternaryStep c).2).1,
      (ternaryRounds n (ternaryStep c).2).2)

/-- A round is `balDigits`' round without its clamp: digit `c − 3 ⌊(c + 1)/3⌋`, rest
`⌊(c + 1)/3⌋`. -/
theorem ternaryStep_eq (c : ℤ) : ternaryStep c = (c - 3 * ((c + 1) / 3), (c + 1) / 3) := by
  unfold ternaryStep
  refine Prod.ext ?_ ?_ <;> dsimp only <;> split_ifs <;> omega

/-- `ternary_step`'s `multiple_of_3` on a word `x` with `|x| < 2^63`: `x · INV3 + A` modulo
`2^64`, with `INV3 = 3⁻¹ mod 2^64 = 0xAAAA_AAAA_AAAA_AAAB` and `A = ⌊(2^63 − 1)/3⌋`, is at most
`2A` exactly when `3 ∣ x`. -/
theorem multipleOf3_word (x : ℤ) (h1 : -2 ^ 63 ≤ x) (h2 : x < 2 ^ 63) :
    (x * 12297829382473034411 + 3074457345618258602) % 2 ^ 64 ≤ 6148914691236517204 ↔
      x % 3 = 0 := by
  have hx : x = 3 * (x / 3) + x % 3 := by omega
  have hs0 : 0 ≤ x % 3 := Int.emod_nonneg _ (by norm_num)
  have hs3 : x % 3 < 3 := Int.emod_lt_of_pos _ (by norm_num)
  generalize x / 3 = k at hx
  generalize x % 3 = s at hx hs0 hs3 ⊢
  subst hx
  interval_cases s
  · rw [show (3 * k + 0) * 12297829382473034411 + 3074457345618258602 =
      (k + 3074457345618258602) + 2 ^ 64 * (2 * k) by ring, Int.add_mul_emod_self_left]
    omega
  · rw [show (3 * k + 1) * 12297829382473034411 + 3074457345618258602 =
      (k + 15372286728091293013) + 2 ^ 64 * (2 * k) by ring, Int.add_mul_emod_self_left]
    omega
  · rw [show (3 * k + 2) * 12297829382473034411 + 3074457345618258602 =
      (k + 9223372036854775808) + 2 ^ 64 * (2 * k + 1) by ring, Int.add_mul_emod_self_left]
    omega

/-- `ternary_step`'s exact division: a multiple `3k` of `3` times `INV3` is `k` modulo `2^64`, so
read as an `i64` it is `k` when `|k| < 2^63`. -/
theorem divThree_word (k : ℤ) : 3 * k * 12297829382473034411 % 2 ^ 64 = k % 2 ^ 64 := by
  omega

theorem ternaryRounds_succ (n : ℕ) (c : ℤ) :
    ternaryRounds (n + 1) c =
      ((c - 3 * ((c + 1) / 3)) :: (ternaryRounds n ((c + 1) / 3)).1,
        (ternaryRounds n ((c + 1) / 3)).2) := by
  rw [ternaryRounds, ternaryStep_eq]

theorem balReach_three_succ (n : ℕ) : balReach 3 1 (n + 1) = 1 + 3 * balReach 3 1 n := by
  rw [balReach_succ]
  norm_num

/-- On `|c| ≤ balReach 3 1 n`, `n` rounds give `balDigits 3 1 n c`, whose clamps do not act, and
the rest `0`. -/
theorem ternaryRounds_of_le : ∀ (n : ℕ) (c : ℤ), |c| ≤ balReach 3 1 n →
    ternaryRounds n c = (balDigits 3 1 n c, 0)
  | 0, c, hc => by
    rw [balReach_zero, abs_nonpos_iff] at hc
    subst hc
    rfl
  | n + 1, c, hc => by
    have hM := balReach_nonneg 3 1 n
    rw [balReach_three_succ, abs_le] at hc
    have hy : max (-balReach 3 1 n) (min (balReach 3 1 n) ((c + ((1 : ℕ) : ℤ)) / ((3 : ℕ) : ℤ))) =
        (c + 1) / 3 := by
      push_cast
      omega
    have hy' : |(c + 1) / 3| ≤ balReach 3 1 n := by
      rw [abs_le]
      omega
    rw [ternaryRounds_succ, ternaryRounds_of_le n _ hy', balDigits, hy]
    push_cast
    rfl

/-- `n` rounds from `0` give `n` zeros and the rest `0`. -/
theorem ternaryRounds_zero : ∀ n : ℕ, ternaryRounds n 0 = (List.replicate n 0, 0)
  | 0 => rfl
  | n + 1 => by
    rw [ternaryRounds_succ, show ((0 : ℤ) + 1) / 3 = 0 by norm_num, ternaryRounds_zero n]
    rfl

/-- `a + b` rounds are `a` rounds, then `b` rounds from the rest. -/
theorem ternaryRounds_add (b : ℕ) : ∀ (a : ℕ) (c : ℤ), ternaryRounds (a + b) c =
    ((ternaryRounds a c).1 ++ (ternaryRounds b (ternaryRounds a c).2).1,
      (ternaryRounds b (ternaryRounds a c).2).2)
  | 0, c => by rw [Nat.zero_add]; rfl
  | a + 1, c => by
    rw [show a + 1 + b = (a + b) + 1 by omega, ternaryRounds_succ, ternaryRounds_add b a,
      ternaryRounds_succ]
    rfl

/-- A rest of `0` after `n` rounds means `|c| ≤ balReach 3 1 n`: the digits recompose `c`. -/
theorem abs_le_of_ternaryRounds : ∀ (n : ℕ) (c : ℤ), (ternaryRounds n c).2 = 0 →
    |c| ≤ balReach 3 1 n
  | 0, c, h => by
    rw [balReach_zero]
    have h' : c = 0 := h
    rw [h', abs_zero]
  | n + 1, c, h => by
    rw [ternaryRounds_succ] at h
    have ih := abs_le_of_ternaryRounds n _ h
    rw [balReach_three_succ]
    rw [abs_le] at ih ⊢
    omega

theorem balReach_three_mono {a b : ℕ} (h : a ≤ b) : balReach 3 1 a ≤ balReach 3 1 b := by
  unfold balReach
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  exact sum_le_sum_of_subset_of_nonneg (range_subset_range.mpr h)
    fun _ _ _ => pow_nonneg (by norm_num) _

/-- For `q ≤ 2^64`, every centred residue fits `41` balanced ternary digits: `|centre a| ≤ 2^63`,
below `(3^41 − 1)/2`. -/
theorem abs_centre_le_balReach41_of_le [NeZero q] (hq : q ≤ 2 ^ 64) (a : Fin q) :
    |centre a| ≤ balReach 3 1 41 := by
  have hr : balReach 3 1 41 = 18236498188585393201 := by
    simp only [balReach, Finset.sum_range_succ, Finset.sum_range_zero]
    norm_num
  have ha := a.isLt
  rw [hr, abs_le]
  unfold centre
  split_ifs with h
  · constructor <;> omega
  · constructor <;> omega

/-! ## Rust's digits of a column -/

/-- Rust's `Secret::lane_digits` on `z` for a column of `width` lanes: `min(width, 64)` rounds of
`ternaryStep` from `centre z`, digit `i` being `0` past them, and the rest's test, `1` when the
rest is not `0` and `0` when it is. -/
def laneDigitsR [NeZero q] (width : ℕ) (z : Fin q) : (ℕ → ℤ) × Fin q :=
  (fun i => (ternaryRounds (min width 64) (centre z)).1.getD i 0,
    if (ternaryRounds (min width 64) (centre z)).2 = 0 then 0 else 1)

/-- With a rest of `0`, more rounds add zeros: digit `i` is the same. -/
theorem getD_ternaryRounds_add {a : ℕ} {c : ℤ} (h : (ternaryRounds a c).2 = 0) (b i : ℕ) :
    (ternaryRounds (a + b) c).1.getD i 0 = (ternaryRounds a c).1.getD i 0 := by
  rw [ternaryRounds_add, h, ternaryRounds_zero]
  dsimp only
  rcases lt_or_ge i (ternaryRounds a c).1.length with hi | hi
  · rw [List.getD_append _ _ _ _ hi]
  · rw [List.getD_append_right _ _ _ _ hi, List.getD_eq_default _ _ hi]
    rcases lt_or_ge (i - (ternaryRounds a c).1.length) b with hb | hb
    · rw [List.getD_replicate _ hb]
    · rw [List.getD_eq_default _ _ (by rw [List.length_replicate]; exact hb)]

/-- After `min(w, 64)` rounds of a value that fits `w` digits the rest is `0`, for `q ≤ 2^64`. -/
theorem rest_ternaryRounds_min [NeZero q] (hq : q ≤ 2 ^ 64) {w : ℕ} {z : Fin q}
    (hfit : |centre z| ≤ balReach 3 1 w) : (ternaryRounds (min w 64) (centre z)).2 = 0 := by
  have h : |centre z| ≤ balReach 3 1 (min w 64) := by
    rcases le_total w 64 with hw | hw
    · rwa [min_eq_left hw]
    · rw [min_eq_right hw]
      exact (abs_centre_le_balReach41_of_le hq z).trans (balReach_three_mono (by norm_num))
  rw [ternaryRounds_of_le _ _ h]

/-- On a value that fits its width, Rust's digits are Lean's `balDigit 3 1 width`, and the test is
`0`, for `q ≤ 2^64`. -/
theorem laneDigitsR_of_fits [NeZero q] (hq : q ≤ 2 ^ 64) {w : ℕ} {z : Fin q}
    (hfit : |centre z| ≤ balReach 3 1 w) :
    (∀ i, (laneDigitsR w z).1 i = balDigit 3 1 w (centre z) i) ∧ (laneDigitsR w z).2 = 0 := by
  have hrest := rest_ternaryRounds_min hq hfit
  refine ⟨fun i => ?_, ?_⟩
  · show (ternaryRounds (min w 64) (centre z)).1.getD i 0 = _
    rw [← getD_ternaryRounds_add hrest (w - min w 64) i,
      show min w 64 + (w - min w 64) = w by omega, ternaryRounds_of_le _ _ hfit]
    rfl
  · show (if (ternaryRounds (min w 64) (centre z)).2 = 0 then (0 : Fin q) else 1) = 0
    rw [ite_eq_left hrest]

/-- Rust's test is `0` exactly when the value fits its width, for `q ≤ 2^64`. -/
theorem laneDigitsR_outside_eq_zero_iff [Fact q.Prime] (hq : q ≤ 2 ^ 64) (w : ℕ) (z : Fin q) :
    (laneDigitsR w z).2 = 0 ↔ |centre z| ≤ balReach 3 1 w := by
  have h10 : (1 : Fin q) ≠ 0 := fun h => by
    have h' := congrArg toZ h
    rw [toZ_one, toZ_zero] at h'
    exact one_ne_zero h'
  refine ⟨fun h => ?_, fun h => (laneDigitsR_of_fits hq h).2⟩
  have hr : (ternaryRounds (min w 64) (centre z)).2 = 0 := by
    by_contra hne
    have h' : (if (ternaryRounds (min w 64) (centre z)).2 = 0 then (0 : Fin q) else 1) = 0 := h
    rw [ite_eq_right hne] at h'
    exact h10 h'
  exact (abs_le_of_ternaryRounds _ _ hr).trans (balReach_three_mono (min_le_left _ _))

/-! ## Rust's witness and its count -/

variable {ℓz m N : ℕ} [Fact q.Prime]

namespace LaneLayoutC

variable (L : LaneLayoutC ℓz m N)

/-- Rust's `w₁` (`lane::claims::encode`): lane `(k, t)` holds digit `i` of Rust's digits of
`z_c` (`laneDigitsR`) when it holds digit `i` of column `c`, and `0` when no column owns it. -/
def encodeLaneR (z : Fin (2 ^ ℓz) → Fin q) (k : Fin m) : RqC q N :=
  RqC.ofFn fun t => match L.owner k t with
    | some (c, i) => ofInt ((laneDigitsR (L.span.width c) (z (binEquiv ℓz c))).1 i)
    | none => 0

/-- When every column of positive width fits its span, Rust's `w₁` is `encodeLaneC z`, for
`q ≤ 2^64`. -/
theorem encodeLaneR_eq (hq : q ≤ 2 ^ 64) (z : Fin (2 ^ ℓz) → Fin q)
    (hfit : ∀ c, 1 ≤ L.span.width c →
      |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (L.span.width c)) :
    L.encodeLaneR z = L.encodeLaneC z := by
  funext k
  unfold encodeLaneR encodeLaneC
  congr 1
  funext t
  rcases L.owner k t with _ | ⟨c, i⟩
  · rfl
  · show ofInt ((laneDigitsR (L.span.width c) (z (binEquiv ℓz c))).1 i) =
      ofInt (balDigit 3 1 (L.span.width c) (centre (z (binEquiv ℓz c))) i)
    congr 1
    rcases Nat.eq_zero_or_pos (L.span.width c) with h0 | hpos
    · show (ternaryRounds (min (L.span.width c) 64) _).1.getD i 0 = _
      rw [h0]
      rfl
    · exact (laneDigitsR_of_fits hq (hfit c hpos)).1 i

/-- Rust's count of the columns of positive width that do not fit their spans (`encode`'s
`outside`): the sum of `laneDigitsR`'s tests over them. -/
def outsideCountR (z : Fin (2 ^ ℓz) → Fin q) : Fin q :=
  sumFin fun c : Fin (2 ^ ℓz) =>
    if 0 < L.span.width ((binEquiv ℓz).symm c) then
      (laneDigitsR (L.span.width ((binEquiv ℓz).symm c)) (z c)).2
    else 0

/-- The count is `0` exactly when every column of positive width fits its span, for `q ≤ 2^64`
and `2^{ℓz} < q`. -/
theorem outsideCountR_eq_zero_iff (hq : q ≤ 2 ^ 64) (hcols : 2 ^ ℓz < q)
    (z : Fin (2 ^ ℓz) → Fin q) :
    L.outsideCountR z = 0 ↔ ∀ c, 1 ≤ L.span.width c →
      |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 (L.span.width c) := by
  classical
  -- Each column adds `0` or `1`.
  let bad : Fin (2 ^ ℓz) → Prop := fun c => 0 < L.span.width ((binEquiv ℓz).symm c) ∧
    ¬ |centre (z c)| ≤ balReach 3 1 (L.span.width ((binEquiv ℓz).symm c))
  have hterm : ∀ c : Fin (2 ^ ℓz), toZ (if 0 < L.span.width ((binEquiv ℓz).symm c) then
      (laneDigitsR (L.span.width ((binEquiv ℓz).symm c)) (z c)).2 else 0) =
      (((if bad c then 1 else 0 : ℕ)) : ZMod q) := fun c => by
    by_cases hw : 0 < L.span.width ((binEquiv ℓz).symm c)
    · rw [ite_eq_left hw]
      by_cases hf : |centre (z c)| ≤ balReach 3 1 (L.span.width ((binEquiv ℓz).symm c))
      · rw [(laneDigitsR_outside_eq_zero_iff hq _ _).mpr hf, ite_eq_right (fun h => h.2 hf), toZ_zero,
          Nat.cast_zero]
      · have hne : (ternaryRounds (min (L.span.width ((binEquiv ℓz).symm c)) 64)
            (centre (z c))).2 ≠ 0 := fun h => hf (by
          have := (laneDigitsR_outside_eq_zero_iff hq (L.span.width ((binEquiv ℓz).symm c))
            (z c)).mp
          exact this (by show (if _ = (0 : ℤ) then (0 : Fin q) else 1) = 0; rw [ite_eq_left h]))
        show toZ (if _ = (0 : ℤ) then (0 : Fin q) else 1) = _
        rw [ite_eq_right hne, ite_eq_left ⟨hw, hf⟩, toZ_one, Nat.cast_one]
    · rw [ite_eq_right hw, ite_eq_right (fun h => hw h.1), toZ_zero, Nat.cast_zero]
  have hsum : toZ (L.outsideCountR z) =
      ((∑ c : Fin (2 ^ ℓz), (if bad c then 1 else 0 : ℕ) : ℕ) : ZMod q) := by
    rw [outsideCountR, toZ_sumFin, Nat.cast_sum]
    exact sum_congr rfl fun c _ => hterm c
  have hle : ∑ c : Fin (2 ^ ℓz), (if bad c then 1 else 0 : ℕ) < q :=
    lt_of_le_of_lt ((sum_le_sum fun c _ => show (if bad c then 1 else 0 : ℕ) ≤ 1 by
      split_ifs <;> omega).trans (by rw [sum_const, card_univ, Fintype.card_fin, smul_eq_mul,
        mul_one])) hcols
  constructor
  · intro h c hc
    have h0 : ((∑ c : Fin (2 ^ ℓz), (if bad c then 1 else 0 : ℕ) : ℕ) : ZMod q) = 0 := by
      rw [← hsum, h, toZ_zero]
    rw [ZMod.natCast_eq_zero_iff] at h0
    have hz := Nat.eq_zero_of_dvd_of_lt h0 hle
    rw [sum_eq_zero_iff] at hz
    have hc' := hz (binEquiv ℓz c) (mem_univ _)
    by_contra hf
    rw [ite_eq_left ⟨by rw [Equiv.symm_apply_apply]; exact hc, by rw [Equiv.symm_apply_apply]; exact hf⟩]
      at hc'
    exact one_ne_zero hc'
  · intro h
    apply toZ_injective
    rw [hsum, toZ_zero]
    have hz : ∑ c : Fin (2 ^ ℓz), (if bad c then 1 else 0 : ℕ) = 0 :=
      sum_eq_zero fun c _ => ite_eq_right fun hb => hb.2 (by
        have := h ((binEquiv ℓz).symm c) hb.1
        rwa [Equiv.apply_symm_apply] at this)
    rw [hz, Nat.cast_zero]

end LaneLayoutC

/-- Round 0's values with the count `n` added at `0` (`Coefficients::evals`) pass the round's sum
check, `g(0) + g(1)` against the claim, exactly when `n = 0`, when the honest values do. -/
theorem add_count_round_iff {r : ℕ} (g0 g1 c : Fq2 q r) (n : Fin q)
    (h : g0 + g1 = c) : g0 + Fq2.ofBase n + g1 = c ↔ n = 0 := by
  rw [← h, add_right_comm, add_eq_left]
  constructor
  · intro h0
    have := congrArg Fq2.re h0
    exact this
  · intro h0
    rw [h0]
    rfl

end ProtogaLattice.Exec
