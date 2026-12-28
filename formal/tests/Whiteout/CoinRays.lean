import tests.Whiteout.PrivateLaw

/-! # Q192 product, ray and clipped transport threshold errors -/

namespace Whiteout.CoinRays
noncomputable section

private def q := (2 : ℕ)^192
private def decode (v : ℕ) : ℝ := v / (2 : ℝ)^192
private def product (u v : ℕ) := u * v / q
private def eta := 1 / (2 : ℝ)^189
private def omitted := 1 / (2 : ℝ)^174
private def boundary := 1 / (2 : ℝ)^164

private theorem primitive_pos : 0 < eta := by unfold eta; positivity

private theorem tail_scale : omitted = 32768 * eta := by
  rw [omitted,eta,show 189 = 174 + 15 by decide,pow_add]
  field_simp
  norm_num

private theorem threshold_scale : boundary = 1024 * omitted := by
  rw [boundary,omitted,show 174 = 164 + 10 by decide,pow_add]
  field_simp
  norm_num

private theorem product_error (u v : ℕ) :
    |decode (product u v) - decode u * decode v| ≤ 1 / (2 : ℝ)^192 := by
  have pos : 0 < q := by unfold q; positivity
  have cp : 0 < (q : ℝ) := Nat.cast_pos.mpr pos
  have eq : (q : ℝ) = (2 : ℝ)^192 := by rw [q,Nat.cast_pow,Nat.cast_ofNat]
  have low : (product u v : ℝ) * q ≤ (u : ℝ) * v := by
    exact_mod_cast (Nat.div_mul_le_self (u*v) q)
  have high : (u : ℝ) * v ≤ ((product u v : ℝ) + 1) * q := by
    exact_mod_cast (Nat.div_lt_iff_lt_mul pos).mp (Nat.lt_succ_self ((u*v)/q)) |>.le
  rw [decode,decode,decode,← eq,abs_sub_le_iff]
  constructor <;> field_simp <;> linarith

private theorem rounded_error {u v : ℕ} {x y bound a b : ℝ}
    (hX : |x| ≤ bound) (hV : |decode v| ≤ bound)
    (hu : |decode u - x| ≤ a) (hv : |decode v - y| ≤ b) :
    |decode (product u v) - x*y| ≤ eta + bound*a + bound*b := by
  have small : 1 / (2 : ℝ)^192 ≤ eta :=
    one_div_le_one_div_of_le (by positivity) (pow_le_pow_right₀ (by norm_num) (by decide))
  have uv : |decode u * decode v - x * decode v| ≤ bound*a := by
    rw [← sub_mul,abs_mul,mul_comm]
    exact mul_le_mul hV hu (abs_nonneg _) ((abs_nonneg _).trans hV)
  have xy : |x * decode v - x*y| ≤ bound*b := by
    rw [← mul_sub,abs_mul]
    exact mul_le_mul hX hv (abs_nonneg _) ((abs_nonneg _).trans hX)
  exact (abs_sub_le _ (x * decode v) _).trans
    (add_le_add ((abs_sub_le _ (decode u * decode v) _).trans
      (add_le_add ((product_error u v).trans small) uv)) xy)

private structure Seed where
  value : ℕ
  ideal : ℝ
  small : value ≤ q
  bound : |ideal| ≤ 1
  close : |decode value - ideal| ≤ eta

private theorem decoded_unit {a : ℕ} (h : a ≤ q) : |decode a| ≤ 1 := by
  rw [decode,abs_of_nonneg (by positivity),div_le_iff₀ (by positivity),one_mul]
  exact_mod_cast h

private theorem product_unit {u v : ℕ} (hu : u ≤ q) (hv : v ≤ q) : product u v ≤ q := by
  have pos : 0 < q := by unfold q; positivity
  exact Nat.le_of_mul_le_mul_right
    ((Nat.div_mul_le_self (u*v) q).trans (Nat.mul_le_mul hu hv)) pos

private def iterate {X : Type} (mul : X → X → X) (w r d : X) : ℕ → X × X :=
  Nat.rec (motive := fun _ => X × X) (w,r) fun _ v => (mul v.1 v.2,mul v.2 d)

private def replay (w r d : Seed) := iterate product w.value r.value d.value
private def idealPath (w r d : Seed) := iterate (· * ·) w.ideal r.ideal d.ideal

private theorem updates (w r d : Seed) (j : ℕ) :
    (replay w r d j).2 ≤ q ∧ |(idealPath w r d j).1| ≤ 1 ∧ |(idealPath w r d j).2| ≤ 1 ∧
    |decode (replay w r d j).2 - (idealPath w r d j).2| ≤ (1 + 2*j) * eta ∧
    |decode (replay w r d j).1 - (idealPath w r d j).1| ≤ (1 + j + (j:ℝ)^2) * eta := by
  induction j with
  | zero =>
    rw [Nat.cast_zero,mul_zero,add_zero,one_mul,zero_pow (by decide : 2 ≠ 0),
      add_zero,one_mul]
    exact ⟨r.small,w.bound,r.bound,r.close,w.close⟩
  | succ j ih =>
    obtain ⟨small,hw,hr,ratio,weight⟩ := ih
    refine ⟨product_unit small d.small,?_,?_,?_,?_⟩
    · exact (abs_mul (idealPath w r d j).1 (idealPath w r d j).2).le.trans
        ((mul_le_of_le_one_right (abs_nonneg _) hr).trans hw)
    · exact (abs_mul (idealPath w r d j).2 d.ideal).le.trans
        ((mul_le_of_le_one_right (abs_nonneg _) d.bound).trans hr)
    · refine (rounded_error hr (decoded_unit d.small) ratio d.close).trans_eq ?_
      rw [Nat.cast_succ]
      ring
    · refine (rounded_error hw (decoded_unit small) weight ratio).trans_eq ?_
      rw [Nat.cast_succ]
      ring

private def ray (w r d : Seed) := ∑ i ∈ Finset.range 21, (replay w r d (i+1)).1
private def idealRay (w r d : Seed) := ∑ i ∈ Finset.range 21, (idealPath w r d (i+1)).1

private theorem ray_error (w r d : Seed) :
    |decode (ray w r d) - idealRay w r d| ≤ 21 * (463 * eta) := by
  rw [ray,idealRay,decode,Nat.cast_sum,Finset.sum_div,← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans
    ((Finset.sum_le_card_nsmul _ _ (463 * eta) ?_).trans_eq ?_)
  · intro i hi
    have idx := Finset.mem_range.mp hi
    have h : (↑(i+1 : ℕ) : ℝ) ≤ 21 := by exact_mod_cast idx
    have sq := pow_le_pow_left₀ (by positivity) h 2
    exact (updates w r d (i+1)).2.2.2.2.trans
      (mul_le_mul_of_nonneg_right (by linarith) primitive_pos.le)
  · rw [Finset.card_range,nsmul_eq_mul,Nat.cast_ofNat]

private structure Series where
  count : ℕ
  size : count ≤ 2
  center : Seed
  ratios : Fin count → Seed
  decay : Seed
  ideal : ℝ
  bound : |ideal| ≤ 50
  tail : |center.ideal + (∑ i, idealRay center (ratios i) decay) - ideal| ≤ omitted

private def total (s : Series) : ℕ :=
  s.center.value + ∑ i, ray s.center (s.ratios i) s.decay

private theorem sum_error (s : Series) : |decode (total s) - s.ideal| ≤ 2 * omitted := by
  have hs : |(∑ i, decode (ray s.center (s.ratios i) s.decay)) -
      ∑ i, idealRay s.center (s.ratios i) s.decay| ≤ 2 * (21 * (463 * eta)) := by
    rw [← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans
      ((Finset.sum_le_card_nsmul _ _ (21 * (463 * eta)) (fun i _ => ray_error _ _ _)).trans ?_)
    rw [Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
    have he := primitive_pos.le
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast s.size) (by positivity)
  have eq : decode (total s) =
      decode s.center.value + ∑ i, decode (ray s.center (s.ratios i) s.decay) := by
    simp only [decode,total,Nat.cast_add,Nat.cast_sum,add_div,Finset.sum_div]
  rw [eq]
  have a := s.center.close
  have b := s.tail
  rw [abs_sub_le_iff] at a b hs ⊢
  constructor <;> linarith [primitive_pos.le,tail_scale]

private theorem decoded_bound (s : Series) : |decode (total s)| ≤ 51 := by
  have h : omitted ≤ 1 / 2 := by
    unfold omitted
    exact one_div_le_one_div_of_le (by norm_num)
      (le_self_pow₀ (by norm_num) (by decide))
  have e := sum_error s
  have i := s.bound
  rw [abs_sub_le_iff] at e
  rw [abs_le] at i ⊢
  constructor <;> linarith

private theorem factor {u v : ℕ} {x y : ℝ}
    (hX : |x| ≤ 51) (hV : |decode v| ≤ 51)
    (hu : |decode u - x| ≤ 2 * omitted) (hv : |decode v - y| ≤ 2 * omitted) :
    |decode (product u v) - x*y| ≤ 205 * omitted := by
  refine (rounded_error hX hV hu hv).trans ?_
  linarith [primitive_pos.le,tail_scale]

private theorem paired (a b : Series) :
    |decode (product (total a) (total b)) - a.ideal * b.ideal| ≤ 205 * omitted :=
  factor (a.bound.trans (by norm_num)) (decoded_bound b) (sum_error a) (sum_error b)

private theorem minus (x a y b : Series) :
    |decode (product (total x) (total a) - product (total y) (total b)) -
      max (x.ideal * a.ideal - y.ideal * b.ideal) 0| ≤ boundary := by
  have eq (r s : ℕ) : decode (r - s) = max (decode r - decode s) 0 := by
    unfold decode
    rw [← sub_div]
    rcases le_total s r with h | h
    · rw [Nat.cast_sub h,max_eq_left (div_nonneg
        (sub_nonneg.mpr (by exact_mod_cast h)) (by positivity))]
    · rw [Nat.sub_eq_zero_of_le h,Nat.cast_zero,zero_div,max_eq_right
        (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (by exact_mod_cast h)) (by positivity))]
  rw [eq]
  refine (abs_max_sub_max_le_abs _ _ _).trans ?_
  have f := paired x a
  have g := paired y b
  rw [abs_sub_le_iff] at f g ⊢
  constructor <;> linarith [threshold_scale,tail_scale,primitive_pos.le]

private theorem keep (b : Series) : |decode (total b) - b.ideal| ≤ boundary :=
  (sum_error b).trans (by linarith [threshold_scale,tail_scale,primitive_pos.le])

private theorem slope (m : ℕ) (a : Series) (hm : |decode m| ≤ 50) :
    |decode (product m (total a)) - decode m * a.ideal| ≤ boundary := by
  have z : |decode m - decode m| ≤ 2 * omitted := by
    rw [sub_self,abs_zero]
    unfold omitted
    positivity
  refine (factor (hm.trans (by norm_num)) (decoded_bound a) z (sum_error a)).trans ?_
  linarith [threshold_scale,tail_scale,primitive_pos.le]

private theorem quarter {x ideal : ℝ} (large : 1/2 ≤ ideal)
    (near : |x - ideal| ≤ boundary) : 1/4 ≤ x := by
  have small : boundary ≤ 1 / 4 := by
    unfold boundary
    have four : (4 : ℝ) ≤ 2^164 := by
      rw [show (4:ℝ) = 2^2 by norm_num]
      exact pow_le_pow_right₀ (by norm_num) (by decide)
    exact one_div_le_one_div_of_le (by norm_num) four
  have e := (abs_sub_le_iff.mp near).2
  linarith

private theorem quotient {u v p idealSlope : ℝ}
    (lo : 0 ≤ p) (hi : p ≤ 1) (large : 1/2 ≤ idealSlope)
    (scaleError : |v - idealSlope| ≤ boundary)
    (thresholdError : |u - idealSlope * p| ≤ boundary) :
    |u / v - p| ≤ 1 / (2 : ℝ)^161 := by
  have lower := quarter large scaleError
  have ds : 0 < v := lt_of_lt_of_le (by norm_num) lower
  have prod : |idealSlope * p - v * p| ≤ boundary := by
    rw [← sub_mul,abs_mul,abs_of_nonneg lo,abs_sub_comm]
    exact (mul_le_of_le_one_right (abs_nonneg _) hi).trans scaleError
  have num : |u - v * p| ≤ boundary + boundary :=
    (abs_sub_le _ (idealSlope * p) _).trans (add_le_add thresholdError prod)
  rw [div_sub' ds.ne',abs_div,abs_of_pos ds,div_le_iff₀ ds]
  refine num.trans (le_trans ?_ (mul_le_mul_of_nonneg_left lower
    (by positivity : 0 ≤ 1 / (2 : ℝ)^161)))
  rw [boundary,show 164 = 161 + 3 by decide,pow_add]
  field_simp
  norm_num

private theorem ratio_bound {scale t : ℕ} {p idealSlope : ℝ}
    (lo : 0 ≤ p) (hi : p ≤ 1) (large : 1/2 ≤ idealSlope)
    (scaleError : |decode scale - idealSlope| ≤ boundary)
    (thresholdError : |decode t - idealSlope * p| ≤ boundary) :
    |(t : ℝ) / scale - p| ≤ 1 / (2 : ℝ)^161 := by
  have ratio : (t : ℝ) / scale = decode t / decode scale :=
    (div_div_div_cancel_right₀ (by positivity : (2 : ℝ)^192 ≠ 0) (t : ℝ) scale).symm
  rw [ratio]
  exact quotient lo hi large scaleError thresholdError

private def oriented {T : Type} [Sub T] (positive : Bool) (left right : T) :=
  if positive then right - left else left - right

private theorem comparisons (m : ℕ) (x a y b : Series) (hm : |decode m| ≤ 50)
    (large : 1/2 ≤ decode m * a.ideal) (positive : Bool) (down survival : ℝ)
    (downLo : 0 ≤ down) (downHi : down ≤ 1)
    (keepLo : 0 ≤ survival) (keepHi : survival ≤ 1)
    (move : max (oriented positive (x.ideal * a.ideal) (y.ideal * b.ideal)) 0 =
      decode m * a.ideal * down)
    (survive : b.ideal = decode m * a.ideal * survival) :
    let scale := product m (total a)
    let t := oriented positive (product (total x) (total a)) (product (total y) (total b))
    0 < scale ∧ |(t : ℝ) / scale - down| ≤ 1 / (2 : ℝ)^161 ∧
      |(total b : ℝ) / scale - survival| ≤ 1 / (2 : ℝ)^161 := by
  have hs := slope m a hm
  have pos : 0 < product m (total a) := by
    have low := quarter large hs
    by_contra! no
    rw [Nat.eq_zero_of_le_zero no,decode,Nat.cast_zero,zero_div] at low
    norm_num at low
  refine ⟨pos,ratio_bound downLo downHi large hs ?_,ratio_bound keepLo keepHi large hs ?_⟩
  · rw [← move]
    cases positive with
    | false => exact minus x a y b
    | true => exact minus y b x a
  · rw [← survive]
    exact keep b

end
end Whiteout.CoinRays
