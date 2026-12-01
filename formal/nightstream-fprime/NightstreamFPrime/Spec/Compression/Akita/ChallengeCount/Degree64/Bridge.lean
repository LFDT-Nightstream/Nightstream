import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ExactCounts
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.OrbitCharge
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.ChargeCap
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.TrigError

/-! The count of the filtered family `(31, 11)` of the degree 64 (Akita Table 12, Theorem H.2):
the count at the frequency 0 from the two exact counts and the orbit of 128 rotations, and then
the count of the accepted challenges. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64

open Finset
open Histogram Projection OrbitShift
open OrbitMass OrbitThreshold FourierMargin
open ExactCounts
open scoped Classical

attribute [local irreducible] assignments score rows

theorem table_eq : table = TrigTable.code 320 48 := by
  have error := Trig320.error_code
  unfold table
  generalize TrigTable.code 320 48 = code at error ⊢
  cases code
  cases error
  rfl

/-- Each weight of the degree 64 is an upper bound of the table bound of its coefficient. -/
theorem dominates (j : Fin 64) (a : Digit) :
    upperWeight (TrigTable.code 320 48) 56 (rayIndex 64 0 j) (digitValue a) ≤
      (Histogram.weight (rows j) a : ℤ) - 56 * ((one a : ℤ) + 2 * two a) := by
  have index : rayIndex 64 0 j = 5 * j := by
    have small := j.isLt
    simp only [rayIndex, Nat.cast_zero, zero_mul, sub_zero, Nat.cast_ofNat]
    omega
  have lift (x off : ℤ) : x ≤ ((x + off).toNat : ℤ) - off := by omega
  have zero : upperWeight table 56 (5 * j) 0 ≤ 0 := by
    unfold upperWeight
    exact (min_le_left _ _).trans (by simp)
  have posOne := lift (upperWeight table 56 (5 * j) 1) 56
  have negOne := lift (upperWeight table 56 (5 * j) (-1)) 56
  have posTwo := lift (upperWeight table 56 (5 * j) 2) 112
  have negTwo := lift (upperWeight table 56 (5 * j) (-2)) 112
  rw [index, rows_eq, ← table_eq]
  fin_cases a
  · simpa [digitValue, Histogram.weight, one, two] using zero
  · simpa [digitValue, Histogram.weight, one, two, weightsAt] using posOne
  · simpa [digitValue, Histogram.weight, one, two, weightsAt] using negOne
  · simpa [digitValue, Histogram.weight, one, two, weightsAt] using posTwo
  · simpa [digitValue, Histogram.weight, one, two, weightsAt] using negTwo

theorem upper {f : Fin 64 → Digit} (inside : f ∈ assignments 64 31 11) :
    56 * realScore 0 f ≤ (score rows f : ℝ) - 2968 := by
  let signed (j : Fin 64) (a : Digit) : ℤ :=
    (Histogram.weight (rows j) a : ℤ) - 56 * ((one a : ℤ) + 2 * two a)
  have sumOffset := score_eq_offset (ws := rows) (w := signed) 56 (fun j a => by dsimp [signed]; ring) inside
  have total : ((∑ j, signed j (f j) : ℤ) : ℝ) = (score rows f : ℝ) - 2968 := by
    have eq : (score rows f : ℤ) = (∑ j, signed j (f j) : ℤ) + 2968 := by
      have offsetValue : (56 : ℤ) * (31 + 2 * 11) = 2968 := by decide +kernel
      simpa only [Nat.cast_ofNat, offsetValue] using sumOffset
    exact_mod_cast (show (∑ j, signed j (f j) : ℤ) = (score rows f : ℤ) - 2968 by omega)
  rw [← total, realScore, mul_sum, Int.cast_sum]
  refine sum_le_sum fun j _ => ?_
  have direct := direct_ray_upper (d := 64) (scale := 56) (by decide) (by decide) 0 j.val (digitValue (f j))
  have up : (upperWeight (TrigTable.code 320 48) 56 (rayIndex 64 0 j) (digitValue (f j)) : ℝ) ≤
      (signed j (f j) : ℝ) := Int.cast_le.mpr (dominates j (f j))
  simpa only [Nat.cast_ofNat, Nat.cast_zero, Fin.val_zero, zero_mul, sub_zero] using direct.trans up

theorem highTail :
    (tail t 0).card ≤ 3622323419794202201691218602567944988 := by
  rw [← high]
  refine card_le_card fun f hf => ?_
  have ⟨inside, above⟩ := mem_filter.mp hf
  refine mem_filter.mpr ⟨inside, ?_⟩
  have limit := upper inside
  have gt : (3939 : ℝ) < score rows f := by
    unfold t at above
    linarith only [above, limit]
  have gt' : 3939 < score rows f := by exact_mod_cast gt
  omega

def negate : (Fin 64 → Digit) ≃ (Fin 64 → Digit) :=
  relocate (Equiv.refl _) (fun _ => true)

theorem negate_mem {f : Fin 64 → Digit} (hf : f ∈ assignments 64 31 11) :
    negate f ∈ assignments 64 31 11 := by
  simpa only [assignments, mem_filter, mem_univ, true_and, negate,
    countOne_relocate, countTwo_relocate] using hf

theorem negate_projection (f : Fin 64 → Digit) : realScore 0 (negate f) = -realScore 0 f := by
  simp only [realScore, negate, relocate, Equiv.coe_fn_mk, Equiv.refl_apply, digitValue_flip, ite_true,
    Int.cast_neg, neg_mul, sum_neg_distrib]

theorem lowTail :
    1035582852147550908485350857186185612 ≤ (tail s 0).card := by
  rw [← low]
  refine card_le_card_of_injOn negate ?_ (fun _ _ _ _ eq => negate.injective eq)
  intro f hf
  have ⟨inside, below⟩ := mem_filter.mp hf
  refine mem_filter.mpr ⟨negate_mem inside, ?_⟩
  have limit := upper inside
  have small : (score rows f : ℝ) < 1920 := by exact_mod_cast below
  rw [negate_projection]
  unfold s
  linarith only [limit, small]

/-- The count at the frequency 0 of Akita Theorem H.2 for the family `(31, 11)` of the degree
64: the fraction `34920421335338724731345548663345263951 / |C_0| ≈ 0.0230859`. -/
theorem frequencyZero :
    Nat.card {c ∈ SparseFamily 64 31 11 | ¬ ((TrigTable.code 64 48).widen 1).Passes 18 c 0} ≤
      34920421335338724731345548663345263951 := by
  let bad := (assignments 64 31 11).filter (fun f => margin < ‖spectrum f‖)
  have mapBound :
      Nat.card {c ∈ SparseFamily 64 31 11 | ¬ ((TrigTable.code 64 48).widen 1).Passes 18 c 0} ≤
        bad.card := by
    rw [← Fintype.card_coe bad, ← Nat.card_eq_fintype_card]
    apply Nat.card_le_card_of_injective (fun c => (⟨digits c.1, by
      apply mem_filter.mpr
      exact ⟨digits_mem c.2.1, ring_failure_radius c.2.1 c.2.2⟩⟩ : {f // f ∈ bad}))
    intro c d eq
    apply Subtype.ext
    exact digits_injective c.2.1 d.2.1 (congrArg Subtype.val eq)
  have atMost := ChargeCap.cap bad.card (tail t 0).card (tail s 0).card
    badRadius_charge highTail lowTail
  exact mapBound.trans atMost

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64
