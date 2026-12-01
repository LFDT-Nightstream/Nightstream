import NightstreamFPrime.Spec.Compression.Akita.TrigBuild

/-! Integer upper bounds of `scale·a·cos(θ)` from the cosine table of the code, and an integer
lower bound of `scale·(T − 1/1024)·cos(π/10)`. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Projection

def upperWeight (table : TrigTable) (scale t : ℕ) (coefficient : ℤ) : ℤ :=
  min (scale * |coefficient|)
    (-(-(scale * (coefficient * table.cos t + |coefficient| * table.error)) / (table.scale : ℤ)))

def lowerThreshold (d threshold scale : ℕ) : ℤ :=
  let table := TrigTable.code (5*d) 48
  (scale * (1024*(threshold : ℤ)-1) * (table.cos (d/2) - table.error)) /
    (1024 * table.scale : ℤ)

theorem upperWeight_sound {n scale t : ℕ} (even : 2 ∣ n) (ht : t < 2*n) (coefficient : ℤ) :
    (scale : ℝ) * ((coefficient : ℝ) * Real.cos (Real.pi * t / n)) ≤
       (upperWeight (TrigTable.code n 48) scale t coefficient : ℝ) := by
  let table := TrigTable.code n 48
  let theta := Real.pi*t/n
  have positive : (0 : ℝ) < (table.scale : ℝ) := by
    norm_num [table, TrigTable.code]
  have nz : (table.scale : ℤ) ≠ 0 := by
    exact_mod_cast positive.ne'
  have margin := abs_le.mp ((TrigTable.code_accurate even (by norm_num : 48 ≤ 61)) t ht).1
  change -(table.error : ℝ) ≤ (table.cos t : ℝ) - table.scale*Real.cos theta ∧
    (table.cos t : ℝ) - table.scale*Real.cos theta ≤ table.error at margin
  have term : (coefficient : ℝ) * (table.scale * Real.cos theta) ≤
      (coefficient : ℝ) * table.cos t + |(coefficient : ℝ)| * table.error := by
    by_cases nonneg : 0 ≤ (coefficient : ℝ)
    · rw [abs_of_nonneg nonneg]
      nlinarith only [mul_le_mul_of_nonneg_left margin.1 nonneg]
    · have nonpos : (coefficient : ℝ) ≤ 0 := (lt_of_not_ge nonneg).le
      rw [abs_of_nonpos nonpos]
      nlinarith only [mul_le_mul_of_nonpos_left margin.2 nonpos]
  let numerator : ℤ := scale * (coefficient * table.cos t + |coefficient| * table.error)
  let rounded := -(-numerator / (table.scale : ℤ))
  have round_ge : numerator ≤ rounded * table.scale := by
    have rounded' := Int.ediv_mul_le (-numerator) nz
    calc
      numerator = -(-numerator) := (neg_neg _).symm
      _ ≤ -((-numerator / (table.scale : ℤ)) * table.scale) := neg_le_neg rounded'
      _ = _ := by rw [← neg_mul]
  have nr : (numerator : ℝ) ≤ (rounded : ℝ) * table.scale := by exact_mod_cast round_ge
  have mul : (scale : ℝ) * ((coefficient : ℝ) * Real.cos theta) * table.scale ≤ numerator := by
    have h := mul_le_mul_of_nonneg_left term (Nat.cast_nonneg (α := ℝ) scale)
    push_cast [numerator]
    nlinarith only [h]
  have first := le_of_mul_le_mul_right (mul.trans nr) positive
  have bounded : (coefficient : ℝ) * Real.cos theta ≤ |(coefficient : ℝ)| := by
    calc
      _ ≤ |(coefficient : ℝ) * Real.cos theta| := le_abs_self _
      _ = |(coefficient : ℝ)| * |Real.cos theta| := abs_mul _ _
      _ ≤ |(coefficient : ℝ)| * 1 := mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) (abs_nonneg _)
      _ = _ := mul_one _
  have second := mul_le_mul_of_nonneg_left bounded (Nat.cast_nonneg (α := ℝ) scale)
  change (scale : ℝ) * ((coefficient : ℝ) * Real.cos theta) ≤
    ((min ((scale : ℤ) * |coefficient|) rounded : ℤ) : ℝ)
  rw [Int.cast_min]
  exact le_min (by exact_mod_cast second) first

theorem lowerThreshold_sound {d threshold scale : ℕ} (even : 2 ∣ d) (positive : 0 < d)
    (thresholdPositive : 0 < threshold) :
    (lowerThreshold d threshold scale : ℝ) ≤
      (scale : ℝ) * (((threshold : ℝ) - 1/1024) * Real.cos (Real.pi/10)) := by
  let table := TrigTable.code (5*d) 48
  have tablePos : (0 : ℝ) < (table.scale : ℝ) := by norm_num [table, TrigTable.code]
  have tablePosInt : (0 : ℤ) < (table.scale : ℤ) := by exact_mod_cast tablePos
  have even' : 2 ∣ 5*d := dvd_mul_of_dvd_right even 5
  have ht : d/2 < 2*(5*d) := by omega
  have theta : Real.pi * ((d/2 : ℕ) : ℝ) / ((5*d : ℕ) : ℝ) = Real.pi/10 := by
    obtain ⟨half, rfl⟩ := even
    have h : 0 < half := by omega
    have hh : (half : ℝ) ≠ 0 := by exact_mod_cast h.ne'
    rw [show (2 * half) / 2 = half by omega]
    push_cast
    field_simp [hh]
    norm_num
  have margin := (abs_le.mp ((TrigTable.code_accurate even' (by norm_num : 48 ≤ 61)) (d/2) ht).1).2
  change (table.cos (d/2) : ℝ) - (table.scale : ℝ) *
    Real.cos (Real.pi * ((d/2 : ℕ) : ℝ) / ((5*d : ℕ) : ℝ)) ≤ table.error at margin
  rw [theta] at margin
  let numerator : ℤ := scale * (1024*(threshold : ℤ)-1) * (table.cos (d/2) - table.error)
  have floor : lowerThreshold d threshold scale * (1024 * table.scale : ℤ) ≤ numerator :=
    Int.ediv_mul_le _ (by positivity)
  have floorR : (lowerThreshold d threshold scale : ℝ) * (1024 * table.scale) ≤ numerator := by
    exact_mod_cast floor
  have cosLower : (table.cos (d/2) : ℝ) - table.error ≤ table.scale * Real.cos (Real.pi/10) := by linarith
  have boundNonneg : 0 ≤ (1024 * (threshold : ℝ) - 1) := by
    have hh : (1 : ℝ) ≤ threshold := by exact_mod_cast thresholdPositive
    linarith
  have nr : (numerator : ℝ) ≤
      (scale : ℝ) * (((threshold : ℝ) - 1/1024) * Real.cos (Real.pi/10)) * (1024 * table.scale) := by
    have h := mul_le_mul_of_nonneg_left cosLower (mul_nonneg (Nat.cast_nonneg (α := ℝ) scale) boundNonneg)
    push_cast [numerator]
    nlinarith only [h]
  exact le_of_mul_le_mul_right (floorR.trans nr) (by positivity)

def rayIndex (d r j : ℕ) : ℕ :=
  ((5*(j : ℤ) - r*d) % (10*d : ℤ)).toNat

theorem rayIndex_lt {d : ℕ} (positive : 0 < d) (r j : ℕ) :
    rayIndex d r j < 2*(5*d) := by
  have h : (0 : ℤ) < 10*d := by exact_mod_cast Nat.mul_pos (by decide : 0 < 10) positive
  have hi := Int.emod_lt_of_pos (5*(j : ℤ)-r*d) h
  unfold rayIndex
  omega

theorem cosine_ray_index {d : ℕ} (positive : 0 < d) (r j : ℕ) :
    Real.cos (Real.pi*j/d - r*(Real.pi/5)) =
      Real.cos (Real.pi*(rayIndex d r j)/(5*d)) := by
  let n : ℤ := 5*(j : ℤ)-r*d
  let div : ℤ := 10*d
  have divPos : 0 < div := by dsimp [div]; positivity
  have castIndex : (rayIndex d r j : ℤ) = n % div :=
    Int.toNat_of_nonneg (Int.emod_nonneg _ divPos.ne')
  have split : (rayIndex d r j : ℤ) + div * (n/div) = n := by
    rw [castIndex, Int.emod_add_mul_ediv]
  have splitR : (rayIndex d r j : ℝ) + ((div : ℤ) : ℝ) * ((n/div : ℤ) : ℝ) = (n : ℝ) := by
    exact_mod_cast split
  have h : (d : ℝ) ≠ 0 := by exact_mod_cast positive.ne'
  have angle : Real.pi*j/d - r*(Real.pi/5) =
      Real.pi*(rayIndex d r j)/(5*d) + ((n/div : ℤ) : ℝ) * (2*Real.pi) := by
    have eq : (rayIndex d r j : ℝ) + 10*d*((n/div : ℤ) : ℝ) = 5*j-r*d := by
      simpa [div,n] using splitR
    rw [show (rayIndex d r j : ℝ) = 5*j-r*d-10*d*((n/div : ℤ) : ℝ) by linarith]
    field_simp [h]
    ring
  rw [angle, Real.cos_add_int_mul_two_pi]

theorem direct_ray_upper {d scale : ℕ} (positive : 0 < d) (even : 2 ∣ d)
    (r j : ℕ) (coefficient : ℤ) :
    (scale : ℝ) * ((coefficient : ℝ) * Real.cos (Real.pi*j/d - r*(Real.pi/5))) ≤
       (upperWeight (TrigTable.code (5*d) 48) scale (rayIndex d r j) coefficient : ℝ) := by
  rw [cosine_ray_index positive]
  simpa only [Nat.cast_mul, Nat.cast_ofNat] using
    upperWeight_sound (dvd_mul_of_dvd_right even 5) (rayIndex_lt positive r j) coefficient

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Projection
