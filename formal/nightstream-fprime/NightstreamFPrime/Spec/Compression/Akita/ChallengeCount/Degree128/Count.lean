import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.RayBounds
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128.ProjectedCounts
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.SpectralMargin
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.TrigError

/-! The count at the frequency 0 of the filtered family `(31, 0)` of the degree 128 (Akita
Table 12, Theorem H.2): a challenge that the widened filter rejects has a rounded score of 2082
or more on one of 10 rays, and each ray has the exact count of its phase. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128

open Histogram PhaseIndex Projection FourierMargin
open Finset

attribute [local irreducible] assignments score

def adjusted (w : Weights) (flip : Bool) : Weights :=
  if flip then ⟨w.negOne,w.posOne,w.negTwo,w.posTwo⟩ else w

theorem adjusted_weight (w : Weights) (flip : Bool) (a : Digit) :
    Histogram.weight (adjusted w flip) a = Histogram.weight w (flipDigit flip a) := by
  cases flip <;> fin_cases a <;> rfl

def rayWeights (r : Fin 10) (j : Fin 128) : Weights :=
  adjusted (representative (phase r) (index r j)) (sign r j)

theorem phase_tail (r : Fin 10) :
    ((assignments 128 31 0).filter (fun f => 2082 ≤ score (rayWeights r) f)).card =
      ((assignments 128 31 0).filter (fun f => 2082 ≤ score (representative (phase r)) f)).card := by
  refine tail_relocate (perm r) (sign r) ?_
  intro j a
  rw [rayWeights, adjusted_weight, flipDigit_twice]
  rfl

theorem representative_tail (r : Fin 3) :
    ((assignments 128 31 0).filter (fun f => 2082 ≤ score (representative r) f)).card =
      ![957432305195683355315728690020357802,958097777805595758395107545566117761,
          966729758232218749091481026146460501] r := by
  have transferred (rows : List Weights) (length : rows.length=128) :
      ((assignments 128 31 0).filter (fun f => 2082 ≤ score
        (fun j => rows.get (Fin.cast length.symm j)) f)).card =
        ((assignments rows.length 31 0).filter (fun f => 2082 ≤ score rows.get f)).card := by
    generalize 128 = d at length ⊢
    subst d
    rfl
  unfold representative
  rw [transferred (weights r) (weight_count r)]
  fin_cases r
  · exact Projected.count0
  · exact Projected.count1
  · exact Projected.count2

theorem table_eq : table = TrigTable.code 640 48 := by
  have error := Trig640.error_code
  unfold table
  generalize TrigTable.code 640 48 = code at error ⊢
  cases code
  cases error
  rfl

def signedScore (r : Fin 10) (j : Nat) (value : ℤ) : ℤ :=
  if h : j < 128 then
    let a := digit value
    (Histogram.weight (rayWeights r ⟨j,h⟩) a : ℤ) - 48*((one a : ℤ)+2*two a)
  else 0

theorem score_upper {c : Rq 128} (inside : c ∈ SparseFamily 128 31 0) (r : Fin 10) (j : Nat) (hj : j < 128) :
    (48 : ℝ) * (((coeff c j).valMinAbs : ℝ) *
      Real.cos (angle 128 0 j - r.val * (Real.pi / 5))) ≤
      (signedScore r j (coeff c j).valMinAbs : ℝ) := by
  have base := direct_ray_upper (d:=128) (scale:=48) (by decide) (by decide) r.val j (coeff c j).valMinAbs
  rw [← table_eq] at base
  have shift := dominates r ⟨j,hj⟩ (digits c ⟨j,hj⟩)
  rw [entryDomination, value_digits inside] at shift
  have smaller : upperWeight table 48 (rayIndex 128 r.val j) (coeff c j).valMinAbs ≤
      signedScore r j (coeff c j).valMinAbs := by
    rw [signedScore, dite_eq_left hj]
    change _ ≤ (Histogram.weight (rayWeights r ⟨j,hj⟩) (digits c ⟨j,hj⟩) : ℤ) - _
    rw [rayWeights, adjusted_weight, representative_eq]
    simp only [digits] at shift ⊢
    omega
  have eq : angle 128 0 j = Real.pi*j/128 := by
    simp [angle, Nat.mod_eq_of_lt (show j < 2*128 by omega)]
  rw [eq]
  exact base.trans (by exact_mod_cast smaller)

theorem cutoff_formula (d T scale : Nat) :
    lowerThreshold d T scale =
      (scale * (1024*(T : ℤ)-1) * ((TrigTable.code (5*d) 48).cos (d/2) -
        (TrigTable.code (5*d) 48).error)) / (1024 * (TrigTable.code (5*d) 48).scale : ℤ) := rfl

theorem numeric_cut : lowerThreshold 128 13 48 = 593 := by
  rw [cutoff_formula, show 5*128 = 640 by decide, Trig640.error_code]
  decide +kernel

set_option maxRecDepth 1024 in -- fixed-size: the ring degree 128
theorem radial_covered {c : Rq 128} (inside : c ∈ SparseFamily 128 31 0)
    (reject : ¬ ((TrigTable.code 128 48).widen 1).Passes 13 c 0) :
    ∃ r : Fin 10, 2082 ≤ score (rayWeights r) (digits c) := by
  have excess : Exceeds (13-1/1024) c 0 := by
    unfold Exceeds
    by_contra! small
    exact reject (widened_passes_128 inside small)
  have cutoff := lowerThreshold_sound (d:=128) (threshold:=13) (scale:=48)
    (by decide) (by decide) (by decide)
  rw [numeric_cut] at cutoff
  obtain ⟨r,gt⟩ := exceeds_rounded_projection excess (scale:=48) (by decide) 593 cutoff
    signedScore (score_upper inside)
  refine ⟨r, ?_⟩
  have eq : (score (rayWeights r) (digits c) : ℤ) =
      (∑ j ∈ range 128, signedScore r j (coeff c j).valMinAbs) + 48*31 := by
    rw [← Fin.sum_univ_eq_sum_range]
    refine score_eq_offset (ws:=rayWeights r)
      (w:=fun j a => (Histogram.weight (rayWeights r j) a : ℤ)-48*((one a : ℤ)+2*two a))
      48 (fun j a => by omega) (digits_mem inside) |>.trans ?_
    apply congrArg (fun a : ℤ => a + 48*31)
    apply sum_congr rfl
    intro j _
    rw [signedScore, dite_eq_left j.isLt]
    rfl
  omega

/-- The count at the frequency 0 of Akita Theorem H.2 for the family `(31, 0)` of the degree
128: the fraction `9614174754542624740577811666891028652 / |C_0| ≈ 0.0091830`. -/
theorem frequencyZero :
    Nat.card {c ∈ SparseFamily 128 31 0 | ¬ ((TrigTable.code 128 48).widen 1).Passes 13 c 0} ≤
      9614174754542624740577811666891028652 := by
  have cover := weighted_cover_card (fun c hc h => radial_covered hc h)
  refine cover.trans ?_
  simp only [phase_tail, representative_tail]
  decide +kernel

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree128
