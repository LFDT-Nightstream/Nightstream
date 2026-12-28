import tests.Whiteout.CoinPacked

/-! # Fixed-point error for the degree-17 exponential in exp_neg_mantissa_shift_ct -/

namespace Whiteout.CoinHorner
noncomputable section

private def unit : ℕ := 2^256
private def ulp : ℝ := 1 / 2^256
private def decode (a : ℕ) := (a : ℝ) / 2^256
private def product (a b : ℕ) := a * b / unit
private def coefficient (k : ℕ) := min (unit-1) (unit / k.factorial)

private def accumulator (r k : ℕ) :=
  Nat.rec (motive := fun _ => ℕ) 0
    (fun j last => coefficient (17-j) - product r last) (18-k)

private def mant (r c f : ℕ) := product (accumulator r 0) (product c f) / 2^64

private theorem down (a b : ℕ) (hb : 0 < b) :
    |((a / b : ℕ) : ℝ) - (a : ℝ) / b| ≤ 1 := by
  have h : (0 : ℝ) < b := by exact_mod_cast hb
  have lo : ((a / b : ℕ) : ℝ) ≤ (a : ℝ) / b :=
    (le_div_iff₀ h).mpr (by exact_mod_cast Nat.div_mul_le_self a b)
  have hi : (a : ℝ) / b ≤ ((a / b : ℕ) : ℝ) + 1 := by
    rw [div_le_iff₀ h]
    exact_mod_cast ((Nat.div_lt_iff_lt_mul hb).mp (Nat.lt_succ_self (a / b))).le
  exact abs_sub_le_iff.mpr ⟨by linarith,by linarith⟩

private theorem product_error (a b : ℕ) :
    |decode (product a b) - decode a * decode b| ≤ ulp := by
  have h := down (a*b) unit (by decide)
  rw [unit,Nat.cast_pow,Nat.cast_ofNat,Nat.cast_mul] at h
  delta decode product unit ulp
  rw [div_mul_div_comm,← div_div,← sub_div,abs_div,abs_of_pos (by positivity : (0 : ℝ) < 2^256)]
  exact div_le_div_of_nonneg_right h (by positivity)

private theorem table_coefficient (k : ℕ) (hk : 2 ≤ k) : coefficient k = unit / k.factorial := by
  have h : unit / k.factorial ≤ unit / Nat.factorial 2 :=
    Nat.div_le_div_left (Nat.factorial_le hk) (Nat.factorial_pos _)
  exact min_eq_right (h.trans (by decide))

private theorem coefficient_error (k : ℕ) :
    |decode (coefficient k) - 1 / k.factorial| ≤ ulp := by
  by_cases hk : 2 ≤ k
  · have h := down unit k.factorial (Nat.factorial_pos _)
    rw [unit,Nat.cast_pow,Nat.cast_ofNat] at h
    rw [table_coefficient k hk,decode,unit,ulp,
      show 1 / (k.factorial : ℝ) = (2^256 / k.factorial) / (2^256 : ℝ) by
        rw [div_right_comm,div_self (by positivity)],
      ← sub_div,abs_div,abs_of_pos (by positivity : (0 : ℝ) < 2^256)]
    exact div_le_div_of_nonneg_right h (by positivity)
  · have small : k = 0 ∨ k = 1 := by omega
    rcases small with rfl | rfl <;> norm_num [coefficient,decode,unit,ulp,Nat.factorial]

private theorem product_le {a : ℕ} (ha : a ≤ unit) (b : ℕ) : product a b ≤ b :=
  Nat.div_le_of_le_mul (Nat.mul_le_mul_right b ha)

private theorem smaller (k : ℕ) : coefficient (k+1) ≤ coefficient k :=
  min_le_min_left _ (Nat.div_le_div_left (Nat.factorial_le (Nat.le_succ k)) (Nat.factorial_pos _))

private theorem step (r k : ℕ) (hk : k < 18) :
    accumulator r k = coefficient k - product r (accumulator r (k+1)) := by
  delta accumulator
  rw [show 18-k = (18-(k+1))+1 by omega]
  change coefficient (17-(18-(k+1))) - _ = _
  rw [show 17-(18-(k+1)) = k by omega]

private theorem bounded (r k : ℕ) : accumulator r k ≤ coefficient k := by
  by_cases hk : k < 18
  · rw [step r k hk]
    exact Nat.sub_le _ _
  · delta accumulator
    rw [Nat.sub_eq_zero_of_le (Nat.le_of_not_gt hk)]
    exact Nat.zero_le _

private theorem no_underflow (r k : ℕ) (hr : r ≤ unit) :
    product r (accumulator r (k+1)) ≤ coefficient k :=
  (product_le hr _).trans ((bounded _ _).trans (smaller k))

private theorem unit_coefficients (k : ℕ) (hk : k < 2) : coefficient k = unit-1 := by
  have small : k = 0 ∨ k = 1 := by omega
  rcases small with rfl | rfl <;> decide

private theorem complement (r k : ℕ) (hk : k < 2) :
    accumulator r k = unit - 1 - product r (accumulator r (k+1)) := by
  rw [step r k (by omega),unit_coefficients k hk]

private def taylor : List ℕ :=
  [0x000000000000ca963b81856a53593028cbbb8d7ff53ba468d621d08b83cf4484,
   0x00000000000d73f9f399dc0f88ec32b58774657f48f5eaf6383ed943c0c38ccd,
   0x0000000000d73f9f399dc0f88ec32b58774657f48f5eaf6383ed943c0c38ccdc,
   0x000000000c9cba54603e4e905d6f8a2efd1f2754668c46d4baebaf84b75400ef,
   0x00000000b092309d43684be51c198e91d7b4269d9babdfa238e3994206980d1a,
   0x00000008f76c77fc6c4bdaa26d4c3d67f425f600e7ba5b3ce38ec85a55b8aa52,
   0x0000006b99159fd5138e3f9d1f92e0df71c7880adcbc46daaab1643c04a7fbe3,
   0x0000049f93edde27d71cbbc05b4fa999e392d8777c170b65559f4e943337d2c7,
   0x00002e3bc74aad8e671f5583911ca002e3bc74aad8e671f5583911ca002e3bc7,
   0x0001a01a01a01a01a01a01a01a01a01a01a01a01a01a01a01a01a01a01a01a01,
   0x000d00d00d00d00d00d00d00d00d00d00d00d00d00d00d00d00d00d00d00d00d,
   0x005b05b05b05b05b05b05b05b05b05b05b05b05b05b05b05b05b05b05b05b05b,
   0x0222222222222222222222222222222222222222222222222222222222222222,
   0x0aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,
   0x2aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa,
   0x8000000000000000000000000000000000000000000000000000000000000000]

private theorem taylor_entries :
    taylor = (List.range 16).map (fun j => coefficient (17-j)) := by decide

private def subtract (r acc c : ℕ) := c - product r acc

private theorem prefix_fold (r n : ℕ) (hn : n ≤ 18) :
    ((List.range n).map (fun j => coefficient (17-j))).foldl (subtract r) 0 =
      accumulator r (18-n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ,List.map_append,List.foldl_append,ih (by omega),List.map_singleton,
      List.foldl_cons,List.foldl_nil,step r (18-(n+1)) (by omega),
      show 18-(n+1)+1 = 18-n by omega,show 18-(n+1) = 17-n by omega]
    rfl

private theorem taylor_fold (r : ℕ) :
    let series := taylor.tail.foldl (subtract r) (taylor.headD 0)
    let flip := fun a => unit - 1 - product r a
    accumulator r 0 = flip (flip series) := by
  have eq : taylor.tail.foldl (subtract r) (taylor.headD 0) = accumulator r 2 := by
    have fold := prefix_fold r 16 (by decide)
    rw [← taylor_entries] at fold
    have first : subtract r 0 (taylor.headD 0) = taylor.headD 0 := by
      simp [subtract,product]
    change taylor.tail.foldl (subtract r) (subtract r 0 (taylor.headD 0)) = _ at fold
    rw [first] at fold
    exact fold
  dsimp only
  rw [eq,complement r 0 (by decide),complement r 1 (by decide)]

private theorem nonnegative (a : ℕ) : 0 ≤ decode a := by delta decode; positivity

private theorem fits {a : ℕ} (h : a ≤ unit) : decode a ≤ 1 := by
  rw [decode,div_le_iff₀ (by positivity),one_mul]
  exact_mod_cast h

private theorem local_error (r k : ℕ) (hr : r ≤ unit) (hk : k < 18) :
    |decode (accumulator r k) + decode r * decode (accumulator r (k+1)) -
      1 / k.factorial| ≤ 2 * ulp := by
  have eq : decode (accumulator r k) =
      decode (coefficient k) - decode (product r (accumulator r (k+1))) := by
    rw [step r k hk,decode,Nat.cast_sub (no_underflow r k hr),sub_div]
    rfl
  rw [eq]
  have h := abs_le.mp (coefficient_error k)
  have g := abs_le.mp (product_error r (accumulator r (k+1)))
  exact abs_le.mpr ⟨by linarith,by linarith⟩

private def term (r k : ℕ) := (-decode r)^k * decode (accumulator r k)

private theorem weighted_error (r k : ℕ) (hr : r ≤ unit) (hk : k < 18) :
    |term r k - term r (k+1) - (-decode r)^k / k.factorial| ≤ 2 * ulp := by
  have eq : term r k - term r (k+1) - (-decode r)^k / k.factorial =
      (-decode r)^k * (decode (accumulator r k) + decode r * decode (accumulator r (k+1)) -
        1 / k.factorial) := by
    delta term
    rw [pow_succ]
    ring
  rw [eq,abs_mul,abs_pow,abs_neg]
  exact (mul_le_of_le_one_left (abs_nonneg _)
    (pow_le_one₀ (abs_nonneg _) (by rw [abs_of_nonneg (nonnegative r)]; exact fits hr))).trans
    (local_error r k hr hk)

private theorem accumulated (r : ℕ) (hr : r ≤ unit) :
    |decode (accumulator r 0) - ∑ k ∈ Finset.range 18, (-decode r)^k / k.factorial| ≤
      36 * ulp := by
  have eq : ∑ k ∈ Finset.range 18, (term r k - term r (k+1)) =
      decode (accumulator r 0) := by
    rw [Finset.sum_range_sub',term,term,pow_zero,one_mul,
      show accumulator r 18 = 0 from rfl,show decode 0 = 0 by norm_num [decode],mul_zero,sub_zero]
  rw [← eq,← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  refine (Finset.sum_le_sum fun k hk => weighted_error r k hr (Finset.mem_range.mp hk)).trans ?_
  rw [Finset.sum_const,Finset.card_range,nsmul_eq_mul]
  push_cast
  exact le_of_eq (by ring)

private theorem remainder {x : ℝ} (hx : |x| ≤ 3/1000) :
    |Real.exp x - ∑ k ∈ Finset.range 18, x^k / k.factorial| ≤ 1 / 2^200 := by
  have h := Real.exp_bound (x := x) (hx.trans (by norm_num)) (n := 18) (by decide)
  refine h.trans ((mul_le_mul_of_nonneg_right
    (pow_le_pow_left₀ (abs_nonneg x) hx 18) (by positivity)).trans ?_)
  norm_num [Nat.factorial]

private theorem residual_fit (r : ℕ) (hr : decode r ≤ 3/1000) : r ≤ unit := by
  have h : decode r ≤ 1 := hr.trans (by norm_num)
  rw [decode,div_le_iff₀ (by positivity),one_mul] at h
  delta unit
  exact_mod_cast h

private theorem horner (r : ℕ) (hr : decode r ≤ 3/1000) :
    |decode (accumulator r 0) - Real.exp (-decode r)| ≤ 36 * ulp + 1 / 2^200 := by
  have rem := remainder (x := -decode r) (by rw [abs_neg,abs_of_nonneg (nonnegative r)]; exact hr)
  rw [abs_sub_comm] at rem
  exact (abs_sub_le _ _ _).trans (add_le_add (accumulated r (residual_fit r hr)) rem)

private theorem combine (a b : ℕ) {x y ea eb : ℝ} (hx : 0 ≤ x) (hb : b ≤ unit)
    (ha : |decode a - Real.exp (-x)| ≤ ea) (hd : |decode b - Real.exp (-y)| ≤ eb) :
    |decode (product a b) - Real.exp (-(x+y))| ≤ ulp + (ea+eb) := by
  rw [neg_add,Real.exp_add]
  refine (abs_sub_le _ _ _).trans (add_le_add (product_error a b) ?_)
  refine (abs_sub_le _ (Real.exp (-x) * decode b) _).trans (add_le_add ?_ ?_)
  · rw [← sub_mul,abs_mul,abs_of_nonneg (nonnegative b)]
    exact (mul_le_of_le_one_right (abs_nonneg _) (fits hb)).trans ha
  · rw [← mul_sub,abs_mul,abs_of_nonneg (Real.exp_nonneg _)]
    exact (mul_le_of_le_one_left (abs_nonneg _)
      (Real.exp_le_one_iff.mpr (neg_nonpos.mpr hx))).trans hd

private theorem cut (a : ℕ) :
    |((a / 2^64 : ℕ) : ℝ) / 2^192 - decode a| ≤ 1 / 2^192 := by
  have h := down a (2^64) (by decide)
  rw [Nat.cast_pow,Nat.cast_ofNat] at h
  rw [decode,show (2:ℝ)^256 = 2^64 * 2^192 by rw [← pow_add],
    ← div_div,← sub_div,abs_div,abs_of_pos (by positivity : (0 : ℝ) < 2^192)]
  exact div_le_div_of_nonneg_right h (by positivity)

private theorem factor_fit (c f : ℕ) (hc : c < unit) (hf : f < unit) :
    product c f < unit := (product_le hc.le f).trans_lt hf

private theorem mant_fit (r c f : ℕ) (hc : c < unit) (hf : f < unit) :
    mant r c f < 2^192 := by
  have acc := (bounded r 0).trans (min_le_left _ _)
  have h := (product_le (acc.trans (Nat.sub_le _ _)) _).trans_lt (factor_fit c f hc hf)
  exact (Nat.div_lt_iff_lt_mul (by decide : 0 < 2^64)).mpr (h.trans_le (by decide))

private theorem decrease {x y : ℝ} (hx : 0 ≤ x) (h : x ≤ y) :
    |Real.exp (-x) - Real.exp (-y)| ≤ |x-y| := by
  have g := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (x-y)) (Real.exp_nonneg (-x))
  rw [← Real.exp_add,show -x+(x-y) = -y by ring] at g
  have z := mul_le_of_le_one_left (sub_nonneg.mpr h)
    (Real.exp_le_one_iff.mpr (neg_nonpos.mpr hx))
  rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_monotone (neg_le_neg h))),
    abs_of_nonpos (sub_nonpos.mpr h)]
  linarith

private theorem exp_gap {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    |Real.exp (-x) - Real.exp (-y)| ≤ |x-y| := by
  rcases le_total x y with h | h
  · exact decrease hx h
  · rw [abs_sub_comm,abs_sub_comm x y]
    exact decrease hy h

private theorem shift_eq (s : ℕ) (y : ℝ) :
    Real.exp (-(s * Real.log 2 + y)) = Real.exp (-y) / 2^s := by
  rw [neg_add,Real.exp_add,Real.exp_neg,Real.exp_nat_mul,Real.exp_log (by norm_num),
    div_eq_mul_inv,mul_comm]

private theorem reduce (s : ℕ) {x y z : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y)
    (grid : |x - (s * Real.log 2 + y)| ≤ 16 * ulp)
    (close : |z - Real.exp (-y)| ≤ 1 / 2^192 + (ulp + ((36 * ulp + 1 / 2^200) +
      (ulp + (ulp+ulp))))) :
    |z / 2^s - Real.exp (-x)| ≤ 1 / 2^190 := by
  have hlog := Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2)
  have g := (exp_gap hx (add_nonneg (mul_nonneg (Nat.cast_nonneg s) hlog) hy)).trans grid
  rw [shift_eq,abs_sub_comm] at g
  refine (abs_sub_le _ _ _).trans ((add_le_add (le_trans ?_ close) g).trans ?_)
  · rw [← sub_div,abs_div,abs_of_pos (by positivity : (0:ℝ) < 2^s)]
    exact div_le_self (abs_nonneg _) (one_le_pow₀ (by norm_num : (1:ℝ) ≤ 2))
  · norm_num [ulp]

private theorem mantissa (s i j r c f : ℕ) (x : ℝ) (hx : 0 ≤ x)
    (hr : decode r ≤ 3/1000) (hc : c < unit) (hf : f < unit)
    (grid : |x - (s * Real.log 2 + i * Real.log 2 / 16 + j * Real.log 2 / 256 + decode r)| ≤
      16 * ulp)
    (coarse : |decode c - Real.exp (-(i * Real.log 2 / 16))| ≤ ulp)
    (fine : |decode f - Real.exp (-(j * Real.log 2 / 256))| ≤ ulp) :
    |(mant r c f : ℝ) / 2^192 / 2^s - Real.exp (-x)| ≤ 1 / 2^190 := by
  have hlog := Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2)
  have hi : 0 ≤ i * Real.log 2 / 16 := by positivity
  have hj : 0 ≤ j * Real.log 2 / 256 := by positivity
  have fac := combine c f hi hf.le coarse fine
  have h := combine _ _ (nonnegative r) (factor_fit c f hc hf).le (horner r hr) fac
  refine reduce s hx (add_nonneg (nonnegative r) (add_nonneg hi hj)) ?_
    ((abs_sub_le _ _ _).trans (add_le_add (cut _) h))
  rw [show s * Real.log 2 + (decode r + (i * Real.log 2 / 16 + j * Real.log 2 / 256)) =
    s * Real.log 2 + i * Real.log 2 / 16 + j * Real.log 2 / 256 + decode r by ring]
  exact grid

private theorem cutoff (x : ℝ) (hx : 256 * Real.log 2 - 2 * ulp ≤ x) :
    |(0:ℝ) - Real.exp (-x)| ≤ 1 / 2^190 := by
  have hlog := Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2)
  have xsmall : 190 * Real.log 2 ≤ x := by
    have lower : (1:ℝ)/2 ≤ Real.log 2 := by
      have h := Real.add_one_le_exp (-Real.log 2)
      rw [Real.exp_neg,Real.exp_log (by norm_num)] at h
      linarith
    delta ulp at hx
    linarith
  rw [zero_sub,abs_neg,abs_of_nonneg (Real.exp_nonneg _)]
  refine (Real.exp_monotone (neg_le_neg xsmall)).trans_eq ?_
  rw [Real.exp_neg,show (190:ℝ) = ↑(190:ℕ) by norm_num,Real.exp_nat_mul,
    Real.exp_log (by norm_num),one_div]

end
end Whiteout.CoinHorner
