import Mathlib.Algebra.BigOperators.Field
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import ProtogaLattice.Proofs.Transcript.Encoding.Spec
import ProtogaLattice.Foundations.Ring.Rq.Setup
import ProtogaLattice.Spec.Parameters.Modulus

/-!
# The law of a challenge decoded from five field elements

Decision record: `paper/decisions/DR-023-challenge-decoder.md`, decision 3. The law follows
SuperNeo's `PiRlcSampler/Law.lean` (`NightstreamFPrime/Spec/Folding/Nifs/NonInteractive/`,
SuperNeo PR 266 at `dd6754c`, Apache-2.0; see `NOTICE`), over v1's ring and challenge set.

A draw is five canonical elements `x : Fin 5 → Fin q`. `challengeOfDraw` reads it as
`n = Σ_k x_k q^k`, which `finFunctionFinEquiv` makes a bijection onto `[0, q^5)`. Each challenge
of `C = [−2, 2]^N` is `Σ_h (d_h − 2) X^h` (`challengeOfDigits d`) for exactly one digit vector
`d : Fin N → Fin 5`, whose index `Σ_h d_h 5^h` is a bijection onto `[0, 5^N)`. The draw decodes to
`challengeOfDigits d` exactly when `n mod 5^N` is `d`'s index (`toRq_challengeOfDraw_eq_iff`).
Write `q^5 = Q 5^N + r` with `r < 5^N`.

* `card_fiber_challengeOfDraw`, SuperNeo's `sample_fiber_card`: the challenge of `d` has `Q`
  draws, one more when `d`'s index is below `r`. So every challenge has at most `Q + 1`
  (`card_fiber_challengeOfDraw_le`), and a set `B` at most `(Q + 1) |B|`
  (`card_challengeOfDraw_mem_le`).
* `abs_mean_challengeOfDraw_sub_le`, SuperNeo's `expect_difference_abs_le`: for every test `f`
  with values in `[0, 1]`, its mean over the draws and its mean over `C` differ by at most
  `drawDistance q N = r (5^N − r) / (5^N q^5)`, so the law is that close to the uniform law on `C`
  in total variation.
* At v1 (`q = 2^64 − 59`, `N = 64`), `drawDistance < 2^{−173}` (`v1_drawDistance_lt`,
  SuperNeo's `distance_lt`; `2^{−173.75}`, computed). A set `B` is drawn with probability at
  most `(1 + 2^{−171}) |B| / |C|` (`v1_prob_challengeOfDraw_mem_le`), since
  `(Q + 1) 5^64 / q^5 < 1 + 2^{−171}` (`1 + 2^{−171.84}`, computed). That factor is the largest the
  counts give: `r > 0`, so the challenge of index `0` has `Q + 1` draws.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Math ProtogaLattice.Params Finset

variable {q N : ℕ} [NeZero q] [Fact (1 < q)] [NeZero N]

/-- The challenge `Σ_h (d_h − 2) X^h` of the digit vector `d`. -/
noncomputable def challengeOfDigits (d : Fin N → Fin 5) : NegaQ q N :=
  negaOfIntCoeffs fun h => ((d h : ℕ) : ℤ) - 2

omit [Fact (1 < q)] [NeZero N] in
theorem intCast_digit_sub_two_eq_iff (hq : 5 ≤ q) {a b : ℕ} (ha : a < 5) (hb : b < 5) :
    (((a : ℤ) - 2 : ℤ) : ZMod q) = (((b : ℤ) - 2 : ℤ) : ZMod q) ↔ a = b := by
  refine ⟨fun h => ?_, fun h => h ▸ rfl⟩
  have h' := congrArg ZMod.valMinAbs h
  rw [valMinAbs_intCast_of_mem_Icc (a := 2) hq ⟨by omega, by omega⟩,
    valMinAbs_intCast_of_mem_Icc (a := 2) hq ⟨by omega, by omega⟩] at h'
  omega

omit [NeZero q] in
theorem challengeOfDigits_mem (d : Fin N → Fin 5) :
    challengeOfDigits (q := q) d ∈ negaChallenges q N 2 :=
  mem_negaChallenges.mpr ⟨_, mem_negaChallengeCoeffs.mpr fun h => by
    have := (d h).isLt
    omega, rfl⟩

omit [NeZero q] in
theorem challengeOfDigits_injective (hq : 5 ≤ q) :
    Function.Injective (challengeOfDigits (q := q) (N := N)) := fun d d' h => by
  have h' := congrArg (Nega.cf (ZMod q) N) h
  simp only [challengeOfDigits, cf_negaOfIntCoeffs] at h'
  funext i
  exact Fin.ext ((intCast_digit_sub_two_eq_iff hq (d i).isLt (d' i).isLt).mp (congrFun h' i))

/-- A draw decodes to the challenge of `d` exactly when `Σ_k x_k q^k mod 5^N` is `d`'s index. -/
theorem toRq_challengeOfDraw_eq_iff (hq : 5 ≤ q) (x : Fin 5 → Fin q) (d : Fin N → Fin 5) :
    RqC.toRq (challengeOfDraw x) = challengeOfDigits d ↔
      (finFunctionFinEquiv x : ℕ) % 5 ^ N = finFunctionFinEquiv d := by
  rw [RqC.toRq_eq_iff, challengeOfDigits, cf_negaOfIntCoeffs, funext_iff]
  simp only [zcoeff_challengeOfDraw, ← finFunctionFinEquiv_apply]
  have hlt : (finFunctionFinEquiv x : ℕ) % 5 ^ N < 5 ^ N := Nat.mod_lt _ (pow_pos (by decide) N)
  have hdigit : ∀ h : Fin N,
      (finFunctionFinEquiv.symm (⟨_, hlt⟩ : Fin (5 ^ N)) h : ℕ) =
        (finFunctionFinEquiv x : ℕ) % 5 ^ N / 5 ^ h.val % 5 := fun h => by
    rw [finFunctionFinEquiv_symm_apply_val]
  simp only [← hdigit]
  simp only [intCast_digit_sub_two_eq_iff hq (Fin.isLt _) (Fin.isLt _), ← Fin.ext_iff, ← funext_iff,
    Equiv.symm_apply_eq]
  exact ⟨fun h => by rw [← h], fun h => Fin.ext h⟩

/-- The challenge a draw decodes to: that of the digits of `Σ_k x_k q^k mod 5^N`. -/
theorem toRq_challengeOfDraw (hq : 5 ≤ q) (x : Fin 5 → Fin q) :
    RqC.toRq (challengeOfDraw x) =
      challengeOfDigits (q := q) (finFunctionFinEquiv.symm
        ⟨(finFunctionFinEquiv x : ℕ) % 5 ^ N, Nat.mod_lt _ (pow_pos (by decide) N)⟩) :=
  (toRq_challengeOfDraw_eq_iff hq x _).mpr (by rw [Equiv.apply_symm_apply])

/-- The draws of the challenge of `d`: `⌊q^5/5^N⌋`, one more when `d`'s index `Σ_h d_h 5^h` is
below `q^5 mod 5^N` (SuperNeo's `sample_fiber_card`). -/
theorem card_fiber_challengeOfDraw (hq : 5 ≤ q) (d : Fin N → Fin 5) :
    Nat.card {x : Fin 5 → Fin q // RqC.toRq (challengeOfDraw x) = challengeOfDigits d} =
      q ^ 5 / 5 ^ N + if (finFunctionFinEquiv d : ℕ) < q ^ 5 % 5 ^ N then 1 else 0 := by
  rw [Nat.card_congr (Equiv.subtypeEquivRight fun x => toRq_challengeOfDraw_eq_iff hq x d),
    Nat.card_congr (finFunctionFinEquiv.subtypeEquiv
      (q := fun v : Fin (q ^ 5) => v.val % 5 ^ N = finFunctionFinEquiv d) fun _ => Iff.rfl),
    ← count_mod_eq (pow_pos (by decide) N) (q ^ 5) (finFunctionFinEquiv d).isLt,
    Nat.count_eq_card_filter_range, Nat.card_eq_fintype_card, Fintype.card_subtype,
    ← Nat.Iio_eq_range, ← Fin.map_valEmbedding_univ, filter_map, card_map]
  rfl

/-- Every challenge has at most `⌊q^5/5^N⌋ + 1` draws. -/
theorem card_fiber_challengeOfDraw_le (hq : 5 ≤ q) (c : NegaQ q N) :
    Nat.card {x : Fin 5 → Fin q // RqC.toRq (challengeOfDraw x) = c} ≤
      q ^ 5 / 5 ^ N + 1 := by
  by_cases hc : ∃ d, challengeOfDigits d = c
  · obtain ⟨d, rfl⟩ := hc
    rw [card_fiber_challengeOfDraw hq d]
    split_ifs <;> omega
  · have : IsEmpty {x : Fin 5 → Fin q // RqC.toRq (challengeOfDraw x) = c} :=
      ⟨fun ⟨x, hx⟩ => hc ⟨_, (toRq_challengeOfDraw hq x).symm.trans hx⟩⟩
    rw [Nat.card_of_isEmpty]
    exact Nat.zero_le _

/-- A set `B` has at most `(⌊q^5/5^N⌋ + 1) |B|` draws. -/
theorem card_challengeOfDraw_mem_le (hq : 5 ≤ q) (B : Finset (NegaQ q N)) :
    Nat.card {x : Fin 5 → Fin q // RqC.toRq (challengeOfDraw x) ∈ B} ≤
      (q ^ 5 / 5 ^ N + 1) * #B := by
  classical
  rw [Nat.card_eq_fintype_card, Fintype.card_subtype]
  refine card_le_mul_card_image_of_maps_to (fun x hx => (mem_filter.mp hx).2) _ fun c _ => ?_
  calc #{x ∈ ({x | RqC.toRq (challengeOfDraw x) ∈ B} : Finset (Fin 5 → Fin q)) |
          RqC.toRq (challengeOfDraw x) = c}
      ≤ #({x | RqC.toRq (challengeOfDraw x) = c} : Finset (Fin 5 → Fin q)) :=
        card_le_card (filter_subset_filter _ (subset_univ _))
    _ = Nat.card {x : Fin 5 → Fin q // RqC.toRq (challengeOfDraw x) = c} := by
        rw [Nat.card_eq_fintype_card, Fintype.card_subtype]
    _ ≤ _ := card_fiber_challengeOfDraw_le hq c

/-- SuperNeo's `weighted_bound`: with weights `Q + [v < r]` over `[0, M)` for
`L = Q M + r`, `r ≤ M`, the weighted mean over `L` of a test with values in `[0, 1]` is within
`r (M − r) / (M L)` of its plain mean over `M`. -/
theorem abs_weighted_mean_sub_le (modulus samples blocks rest : ℕ)
    (modulusPositive : 0 < modulus) (samplesPositive : 0 < samples)
    (total : samples = blocks * modulus + rest) (restLe : rest ≤ modulus)
    (test : Fin modulus → ℝ)
    (nonnegative : ∀ value, 0 ≤ test value) (atMostOne : ∀ value, test value ≤ 1) :
    |(∑ value, ((blocks : ℝ) + if value.val < rest then 1 else 0) * test value) / samples -
        (∑ value, test value) / modulus| ≤
      ((rest * (modulus - rest) : ℕ) : ℝ) / ((modulus * samples : ℕ) : ℝ) := by
  set low : Fin modulus → Prop := fun value => value.val < rest
  have modulusReal : (0 : ℝ) < modulus := by exact_mod_cast modulusPositive
  have samplesReal : (0 : ℝ) < samples := by exact_mod_cast samplesPositive
  have denominator : (0 : ℝ) < modulus * samples := mul_pos modulusReal samplesReal
  have totalReal : (samples : ℝ) = blocks * modulus + rest := by exact_mod_cast total
  have target : ((rest * (modulus - rest) : ℕ) : ℝ) / ((modulus * samples : ℕ) : ℝ) =
      rest * (modulus - rest) / (modulus * samples) := by
    push_cast [Nat.cast_sub restLe]
    ring
  have weight : ∀ value : Fin modulus,
      ((blocks : ℝ) + if low value then 1 else 0) / samples - 1 / modulus =
        ((if low value then (modulus : ℝ) else 0) - rest) / (modulus * samples) := by
    intro value
    field_simp
    split_ifs <;> linarith
  have difference :
      (∑ value, ((blocks : ℝ) + if low value then 1 else 0) * test value) / samples -
          (∑ value, test value) / modulus =
        ∑ value, test value *
          (((if low value then (modulus : ℝ) else 0) - rest) / (modulus * samples)) := by
    rw [Finset.sum_div, Finset.sum_div, ← sum_sub_distrib]
    refine sum_congr rfl fun value _ => ?_
    rw [← weight value]
    ring
  have lowCount : (#({value ∈ univ | low value} : Finset (Fin modulus)) : ℝ) = rest := by
    have count : #({value ∈ univ | low value} : Finset (Fin modulus)) = min modulus rest :=
      Fin.card_filter_val_lt
    rw [count, min_eq_right restLe]
  have highCount : (#({value ∈ univ | ¬ low value} : Finset (Fin modulus)) : ℝ) =
      modulus - rest := by
    have split := Finset.card_filter_add_card_filter_not
      (s := (univ : Finset (Fin modulus))) low
    rw [card_univ, Fintype.card_fin] at split
    have splitReal : (#({value ∈ univ | low value} : Finset (Fin modulus)) : ℝ) +
        #({value ∈ univ | ¬ low value} : Finset (Fin modulus)) = modulus := by
      exact_mod_cast split
    rw [lowCount] at splitReal
    linarith
  have upper : ∑ value, test value *
        (((if low value then (modulus : ℝ) else 0) - rest) / (modulus * samples)) ≤
      rest * (modulus - rest) / (modulus * samples) := by
    calc ∑ value, test value *
          (((if low value then (modulus : ℝ) else 0) - rest) / (modulus * samples))
        ≤ ∑ value, (if low value then
            ((modulus : ℝ) - rest) / (modulus * samples) else 0) := by
          refine sum_le_sum fun value _ => ?_
          split_ifs
          · have positive : 0 ≤ ((modulus : ℝ) - rest) / (modulus * samples) :=
              div_nonneg (by linarith) denominator.le
            calc test value * (((modulus : ℝ) - rest) / (modulus * samples))
                ≤ 1 * (((modulus : ℝ) - rest) / (modulus * samples)) :=
                  mul_le_mul_of_nonneg_right (atMostOne value) positive
              _ = _ := one_mul _
          · have negative : ((0 : ℝ) - rest) / (modulus * samples) ≤ 0 :=
              div_nonpos_of_nonpos_of_nonneg (by simp) denominator.le
            exact mul_nonpos_of_nonneg_of_nonpos (nonnegative value) negative
      _ = rest * (modulus - rest) / (modulus * samples) := by
          rw [← sum_filter, sum_const, nsmul_eq_mul, lowCount]
          ring
  have lower : -(rest * (modulus - rest) / (modulus * samples)) ≤
      ∑ value, test value *
        (((if low value then (modulus : ℝ) else 0) - rest) / (modulus * samples)) := by
    calc -(rest * (modulus - rest) / (modulus * samples))
        = ∑ value, (if low value then 0 else
            -((rest : ℝ) / (modulus * samples))) := by
          rw [Finset.sum_ite, sum_const_zero, zero_add, sum_const, nsmul_eq_mul, highCount]
          ring
      _ ≤ ∑ value, test value *
          (((if low value then (modulus : ℝ) else 0) - rest) / (modulus * samples)) := by
          refine sum_le_sum fun value _ => ?_
          split_ifs
          · have positive : 0 ≤ ((modulus : ℝ) - rest) / (modulus * samples) :=
              div_nonneg (by linarith) denominator.le
            exact mul_nonneg (nonnegative value) positive
          · have negative : ((0 : ℝ) - rest) / (modulus * samples) ≤ 0 :=
              div_nonpos_of_nonpos_of_nonneg (by simp) denominator.le
            calc -((rest : ℝ) / (modulus * samples))
                = 1 * (((0 : ℝ) - rest) / (modulus * samples)) := by ring
              _ ≤ test value * (((0 : ℝ) - rest) / (modulus * samples)) :=
                  mul_le_mul_of_nonpos_right (atMostOne value) negative
  rw [difference, target]
  exact abs_le.mpr ⟨lower, upper⟩

/-- The bound on the decoder's distance from the uniform law on `C`: `r (5^N − r) / (5^N q^5)`
with `r = q^5 mod 5^N` (SuperNeo's `distance`). -/
noncomputable def drawDistance (q N : ℕ) : ℝ :=
  ((q ^ 5 % 5 ^ N * (5 ^ N - q ^ 5 % 5 ^ N) : ℕ) : ℝ) / ((5 ^ N * q ^ 5 : ℕ) : ℝ)

/-- For every test `f` with values in `[0, 1]`, its mean over the draws and its mean over `C`
differ by at most `drawDistance q N` (SuperNeo's `expect_difference_abs_le`). -/
theorem abs_mean_challengeOfDraw_sub_le (hq : 5 ≤ q) (f : NegaQ q N → ℝ)
    (nonnegative : ∀ c, 0 ≤ f c) (atMostOne : ∀ c, f c ≤ 1) :
    |(∑ x : Fin 5 → Fin q, f (RqC.toRq (challengeOfDraw x))) / (q : ℝ) ^ 5 -
        (∑ c ∈ negaChallenges q N 2, f c) / (5 : ℝ) ^ N| ≤ drawDistance q N := by
  classical
  have hM : 0 < 5 ^ N := pow_pos (by decide) N
  set test : Fin (5 ^ N) → ℝ := fun m => f (challengeOfDigits (finFunctionFinEquiv.symm m))
  set reduce : (Fin 5 → Fin q) → Fin (5 ^ N) :=
    fun x => ⟨(finFunctionFinEquiv x : ℕ) % 5 ^ N, Nat.mod_lt _ hM⟩
  have draws : ∑ x : Fin 5 → Fin q, f (RqC.toRq (challengeOfDraw x)) =
      ∑ m, ((q ^ 5 / 5 ^ N : ℕ) + if m.val < q ^ 5 % 5 ^ N then 1 else 0 : ℝ) * test m := by
    simp only [toRq_challengeOfDraw hq]
    rw [← sum_fiberwise univ reduce fun x => test (reduce x)]
    refine sum_congr rfl fun m _ => ?_
    rw [sum_congr rfl fun x hx => by rw [(mem_filter.mp hx).2], sum_const, nsmul_eq_mul]
    congr 1
    have sameFiber : ∀ x, RqC.toRq (challengeOfDraw x) =
        challengeOfDigits (finFunctionFinEquiv.symm m) ↔ reduce x = m := fun x => by
      rw [toRq_challengeOfDraw_eq_iff hq, Equiv.apply_symm_apply, Fin.ext_iff]
    have fiber := card_fiber_challengeOfDraw (q := q) hq (finFunctionFinEquiv.symm m)
    rw [Equiv.apply_symm_apply, Nat.card_congr (Equiv.subtypeEquivRight sameFiber),
      Nat.card_eq_fintype_card, Fintype.card_subtype] at fiber
    rw [fiber]
    push_cast
    split_ifs <;> simp
  have uniform : ∑ c ∈ negaChallenges q N 2, f c = ∑ m, test m := by
    rw [Equiv.sum_comp finFunctionFinEquiv.symm fun d => f (challengeOfDigits d)]
    symm
    refine sum_bij (fun d _ => challengeOfDigits d) (fun d _ => challengeOfDigits_mem d)
      (fun d _ d' _ h => challengeOfDigits_injective hq h) (fun c hc => ?_) fun _ _ => rfl
    obtain ⟨v, hv, rfl⟩ := mem_negaChallenges.mp hc
    have hb := mem_negaChallengeCoeffs.mp hv
    refine ⟨fun h => ⟨(v h + 2).toNat, by have := hb h; omega⟩, mem_univ _, ?_⟩
    unfold challengeOfDigits
    congr 1
    funext h
    have := hb h
    simp only
    omega
  rw [draws, uniform, show (q : ℝ) ^ 5 = ((q ^ 5 : ℕ) : ℝ) by push_cast; rfl,
    show (5 : ℝ) ^ N = ((5 ^ N : ℕ) : ℝ) by push_cast; rfl, drawDistance]
  exact abs_weighted_mean_sub_le (5 ^ N) (q ^ 5) (q ^ 5 / 5 ^ N) (q ^ 5 % 5 ^ N) hM
    (pow_pos (by have := hq; omega) 5) (by rw [Nat.mul_comm]; exact (Nat.div_add_mod _ _).symm)
    (Nat.mod_lt _ hM).le test (fun _ => nonnegative _) fun _ => atMostOne _

attribute [local irreducible] Real.instLT in
/-- At v1 the decoder's law is within `2^{−173}` of the uniform law on `C` (SuperNeo's
`distance_lt`). -/
theorem v1_drawDistance_lt : drawDistance v1Modulus 64 < 1 / 2 ^ 173 := by
  have exact : v1Modulus ^ 5 % 5 ^ 64 * (5 ^ 64 - v1Modulus ^ 5 % 5 ^ 64) * 2 ^ 173 <
      5 ^ 64 * v1Modulus ^ 5 := by
    decide
  have denominator : (0 : ℝ) < ((5 ^ 64 * v1Modulus ^ 5 : ℕ) : ℝ) := by
    exact_mod_cast Nat.mul_pos (by decide) (pow_pos v1_prime.pos 5)
  rw [drawDistance, div_lt_div_iff₀ denominator (by positivity), one_mul]
  exact_mod_cast exact

/-- At v1 a set `B` is drawn with probability at most `(1 + 2^{−171}) |B| / |C|`: no challenge has
more than `⌊q^5/5^64⌋ + 1` draws, and `(⌊q^5/5^64⌋ + 1) 5^64 / q^5 < 1 + 2^{−171}`. -/
theorem v1_prob_challengeOfDraw_mem_le (B : Finset (NegaQ v1Modulus 64)) :
    (Nat.card {x : Fin 5 → Fin v1Modulus //
        RqC.toRq (challengeOfDraw x) ∈ B} : ℝ) / (v1Modulus : ℝ) ^ 5 ≤
      (1 + 1 / 2 ^ 171) * #B / 5 ^ 64 := by
  have hq : 5 ≤ v1Modulus := by norm_num [v1Modulus]
  have exact : (v1Modulus ^ 5 / 5 ^ 64 + 1) * 5 ^ 64 * 2 ^ 171 ≤ v1Modulus ^ 5 * (2 ^ 171 + 1) := by
    decide
  have exactReal : (((v1Modulus ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * 5 ^ 64 * 2 ^ 171 ≤
      (v1Modulus : ℝ) ^ 5 * (2 ^ 171 + 1)) := by exact_mod_cast exact
  have qPos : (0 : ℝ) < (v1Modulus : ℝ) ^ 5 := by
    have := v1_prime.pos
    positivity
  have bias : ((v1Modulus ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) / (v1Modulus : ℝ) ^ 5 ≤
      (1 + 1 / 2 ^ 171) / 5 ^ 64 := by
    rw [div_le_div_iff₀ qPos (by positivity)]
    linarith
  have card : (Nat.card {x : Fin 5 → Fin v1Modulus //
      RqC.toRq (challengeOfDraw x) ∈ B} : ℝ) ≤
        ((v1Modulus ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * #B := by
    exact_mod_cast card_challengeOfDraw_mem_le hq B
  calc (Nat.card {x : Fin 5 → Fin v1Modulus //
        RqC.toRq (challengeOfDraw x) ∈ B} : ℝ) / (v1Modulus : ℝ) ^ 5
      ≤ ((v1Modulus ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) * #B / (v1Modulus : ℝ) ^ 5 := by gcongr
    _ = ((v1Modulus ^ 5 / 5 ^ 64 + 1 : ℕ) : ℝ) / (v1Modulus : ℝ) ^ 5 * #B := by ring
    _ ≤ (1 + 1 / 2 ^ 171) / 5 ^ 64 * #B := by gcongr
    _ = (1 + 1 / 2 ^ 171) * #B / 5 ^ 64 := by ring

end ProtogaLattice.Exec
