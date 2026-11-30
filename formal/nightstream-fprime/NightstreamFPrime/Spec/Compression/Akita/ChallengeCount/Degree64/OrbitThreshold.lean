import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Degree64.OrbitArc
import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.TrigError

/-! The charge inequality of one point of the plane for the thresholds `971/56` and `1048/56`:
`55·[radius > 18 − 1/1024] + 3·#hits(1048/56) ≤ 5·#hits(971/56)`. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitThreshold

open OrbitArc

noncomputable def t : ℝ := 971/56
noncomputable def s : ℝ := 1048/56

noncomputable def margin : ℝ := 18-1/1024

def widening (k : ℕ) : ℕ := 11 + (3*(k+1)+4)/5

def center (k : ℕ) : ℤ := (TrigTable.code 640 48).cos (5*k)

abbrev scale : ℤ := 2^48

theorem center_close {k : ℕ} (small : k < 128) :
    |(center k : ℝ) - (scale : ℝ)*Real.cos (Real.pi*k/128)| ≤ 1 := by
  have err := (TrigTable.code_accurate (d:=640) (q:=48) (by decide) (by decide)
    (5*k) (by omega)).1
  rw [Trig640.error_code] at err
  have cut : Real.pi * ((5 * k : ℕ) : ℝ) / 640 = Real.pi*k/128 := by
    push_cast
    ring
  norm_num only [Nat.cast_ofNat, Int.cast_ofNat] at err
  rw [cut] at err
  exact err

theorem center_inequalities (k : Fin 64) :
    53*56*(center k+1) ≤ 1048*scale ∨
      971*(center k+1) ≤ 1048*(center (widening k)-1) := by
  fin_cases k <;> decide +kernel

theorem starts : t < margin * Real.cos (Real.pi*11/128) := by
  have low := (abs_le.mp (center_close (k:=11) (by decide))).2
  have numeric : (971 : ℤ)*1024*scale < 56*(18*1024-1)*(center 11-1) := by decide +kernel
  have numericR : (971 : ℝ)*1024*(scale:ℝ) < 56*(18*1024-1)*((center 11:ℤ):ℝ) -
      56*(18*1024-1) := by exact_mod_cast (show (971:ℤ)*1024*scale <
        56*(18*1024-1)*center 11 - 56*(18*1024-1) by linarith only [numeric])
  have h := mul_le_mul_of_nonneg_left low (by norm_num : 0 ≤ (56*(18*1024-1) : ℝ))
  unfold t margin
  norm_num [scale] at numericR h
  linarith only [numericR,h]

theorem phase_widen {k : ℕ} (hk : k < 64) :
    53*Real.cos (Real.pi*k/128) ≤ s ∨
      t*Real.cos (Real.pi*k/128) ≤ s*Real.cos (Real.pi*widening k/128) := by
  have hk' : widening k < 64 := by unfold widening; omega
  have hi := (abs_le.mp (center_close (k:=k) (by omega))).1
  have lo := (abs_le.mp (center_close (k:=widening k) (by omega))).2
  have checks := center_inequalities ⟨k,hk⟩
  rcases checks with short | grows
  · left
    have shortR : (53:ℝ)*56*((center k:ℝ)+1) ≤ 1048*(scale:ℝ) := by exact_mod_cast short
    have weighted := mul_le_mul_of_nonneg_left hi (by norm_num : 0 ≤ (53*56 : ℝ))
    unfold s
    norm_num [scale] at shortR weighted
    linarith only [shortR,weighted]
  · right
    have growsR : (971:ℝ)*((center k:ℝ)+1) ≤ 1048*((center (widening k):ℝ)-1) := by
      exact_mod_cast grows
    have high := mul_le_mul_of_nonneg_left hi (by norm_num : 0 ≤ (971 : ℝ))
    have low := mul_le_mul_of_nonneg_left lo (by norm_num : 0 ≤ (1048 : ℝ))
    unfold t s
    norm_num [scale] at high low
    linarith only [growsR,high,low]

theorem half_cos_pos {k : ℕ} (hk : k < 64) : 0 < Real.cos (Real.pi*k/128) := by
  have size : (k:ℝ) < 64 := by exact_mod_cast hk
  apply Real.cos_pos_of_mem_Ioo
  refine ⟨?_,?_⟩
  · have nonneg : 0 ≤ Real.pi*(k:ℝ)/128 := by positivity
    linarith only [nonneg, Real.pi_pos]
  · nlinarith only [mul_lt_mul_of_pos_left size Real.pi_pos]

theorem nested (x radius : ℝ) : (hits x radius s).card ≤ (hits x radius t).card :=
  Finset.card_le_card fun j hj =>
    (mem_hits x radius t j).mpr ((by norm_num [t,s] : t < s).trans ((mem_hits x radius s j).mp hj))

theorem orbit_charge (x radius : ℝ) (rPositive : 0 ≤ radius) (rBound : radius ≤ 53) :
    (if margin < radius then 55 else 0) + 3*(hits x radius s).card ≤ 5*(hits x radius t).card := by
  split_ifs with fails
  · have start : 11 ≤ (hits x radius t).card :=
      lower rPositive (by decide)
        (starts.trans (mul_lt_mul_of_pos_right fails (half_cos_pos (by decide))))
    by_cases zero : (hits x radius s).card = 0
    · omega
    have size : (hits x radius s).card ≤ 64 := by
      apply upper (k := 64) rPositive
      norm_num only [Nat.cast_ofNat]
      rw [show Real.pi*(64:ℝ)/128 = Real.pi/2 by ring, Real.cos_pi_div_two, mul_zero]
      norm_num [s]
    let k := (hits x radius s).card-1
    have kSmall : k < 64 := by dsimp [k]; omega
    have above : s < radius * Real.cos (Real.pi*k/128) := by
      by_contra! h
      have fewer := upper (x := x) (k := k) rPositive h
      dsimp [k] at fewer
      omega
    have canGrow : t*Real.cos (Real.pi*k/128) ≤ s*Real.cos (Real.pi*widening k/128) := by
      rcases phase_widen kSmall with small | h
      · exfalso
        exact (not_lt_of_ge ((mul_le_mul_of_nonneg_right rBound (half_cos_pos kSmall).le).trans small)) above
      · exact h
    have widenSmall : widening k < 64 := by unfold widening; omega
    have wide : t < radius * Real.cos (Real.pi*widening k/128) := by
      refine lt_of_mul_lt_mul_right ?_ (half_cos_pos kSmall).le
      exact canGrow.trans_lt (by
        have greater := mul_lt_mul_of_pos_right above (half_cos_pos widenSmall)
        linarith only [greater])
    have result := lower (x:=x) rPositive (show widening k ≤ 128 by omega) wide
    dsimp [k, widening] at result
    omega
  · have subsetCard := nested x radius
    omega

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.OrbitThreshold
