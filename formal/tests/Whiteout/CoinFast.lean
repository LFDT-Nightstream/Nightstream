import tests.Whiteout.CoinBand

/-! # The Q64 exponential threshold for a Q192 input -/

namespace Whiteout.CoinFast
noncomputable section

private def unit : ℕ := 2^64
private def log2 : ℕ := 12786308645202655659

private theorem log_lower : (log2 : ℝ) / unit ≤ Real.log 2 := by
  apply (Real.le_log_iff_exp_le (by norm_num : (0:ℝ) < 2)).mpr
  refine (Real.exp_bound' (by positivity) (by norm_num [unit,log2]) (n := 21) (by decide)).trans ?_
  norm_num [unit,log2,Finset.sum_range_succ,Nat.factorial]

private theorem log_upper : Real.log 2 ≤ ((log2:ℝ)+1) / unit := by
  apply (Real.log_le_iff_le_exp (by norm_num : (0:ℝ) < 2)).mpr
  have h := Real.exp_bound (x := ((log2:ℝ)+1) / unit)
    (by norm_num [unit,log2]) (n := 21) (by decide)
  rw [abs_le] at h
  norm_num [unit,log2,Finset.sum_range_succ,Nat.factorial] at h ⊢
  linarith

private def coeff (j : ℕ) := (unit + j.factorial / 2) / j.factorial

private def table : List ℕ := [
    0x00000008f76c77fc,0x0000006b99159fd5,0x0000049f93edde28,
    0x00002e3bc74aad8e,0x0001a01a01a01a02,0x000d00d00d00d00d,
    0x005b05b05b05b05b,0x0222222222222222,0x0aaaaaaaaaaaaaab,
    0x2aaaaaaaaaaaaaab,0x8000000000000000]

private theorem coefficients : (List.range 11).map (fun j => coeff (12-j)) = table := by decide

private theorem coeff_order (j : ℕ) (hj : j < 10) : coeff (12-j) ≤ coeff (11-j) := by
  exact (show ∀ i : Fin 10, coeff (12-i.val) ≤ coeff (11-i.val) by decide) ⟨j,hj⟩

private theorem nearest (v d : ℕ) (pos : 0 < d) :
    |(↑((v+d/2)/d) : ℝ) - (v:ℝ)/d| ≤ 1/2 := by
  have pd : (0:ℝ) < d := by exact_mod_cast pos
  have l := Nat.div_mul_le_self (v+d/2) d
  have u := (Nat.div_lt_iff_lt_mul pos).mp (Nat.lt_succ_self ((v+d/2)/d))
  rw [Nat.succ_mul] at u
  have hi : 2*((v+d/2)/d)*d ≤ 2*v + d := by rw [mul_assoc]; omega
  have lo : 2*v ≤ 2*((v+d/2)/d)*d + d := by rw [mul_assoc]; omega
  rw [abs_le]
  constructor
  · field_simp
    linarith [show (2:ℝ)*v ≤ 2*↑((v+d/2)/d)*d+d by exact_mod_cast lo]
  · field_simp
    linarith [show (2:ℝ)*↑((v+d/2)/d)*d ≤ 2*v+d by exact_mod_cast hi]

private def mul (a b : ℕ) := (a*b + unit/2)/unit

private theorem rounded (a b : ℕ) :
    |(mul a b : ℝ) - (a / (unit:ℝ)) * b| ≤ 1/2 := by
  rw [div_mul_eq_mul_div,← Nat.cast_mul]
  exact nearest _ unit (by decide)

private theorem mul_le {a : ℕ} (ha : a ≤ unit) (b : ℕ) : mul a b ≤ b := by
  have h := Nat.mul_le_mul_right b ha
  rw [Nat.mul_comm unit] at h
  apply Nat.le_of_lt_succ
  rw [mul,Nat.div_lt_iff_lt_mul (by decide : 0 < unit),Nat.succ_mul]
  unfold unit at *
  omega

private theorem mul_le' (a : ℕ) {b : ℕ} (hb : b ≤ unit) : mul a b ≤ a := by
  rw [show mul a b = mul b a by unfold mul; rw [Nat.mul_comm a]]
  exact mul_le hb a

private def acc (r : ℕ) : ℕ → ℕ :=
  Nat.rec (motive := fun _ => ℕ) (coeff 12) fun j a => coeff (11-j) - mul r a

private theorem acc_le (r i : ℕ) (hi : i ≤ 10) : acc r i ≤ coeff (12-i) := by
  cases i with
  | zero => exact le_rfl
  | succ j =>
    rw [show 12 - (j+1) = 11-j by omega]
    exact Nat.sub_le _ _

private def series (y : ℝ) (i : ℕ) :=
  ∑ j ∈ Finset.range (i+1), (-y)^j / (Nat.factorial (12-i+j) : ℝ)

private theorem recurrence (y : ℝ) (i : ℕ) (hi : i < 12) :
    series y (i+1) = 1 / (Nat.factorial (11-i) : ℝ) - y * series y i := by
  rw [series,Finset.sum_range_succ',pow_zero,Nat.add_zero,series,Finset.mul_sum]
  rw [show 12 - (i+1) = 11-i by omega,add_comm,sub_eq_add_neg,← Finset.sum_neg_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro j _
  rw [show 11-i+(j+1) = 12-i+j by omega,pow_succ]
  ring

private theorem product (r a : ℕ) (z e : ℝ)
    (h : |(a:ℝ)-z| ≤ e) :
    |(mul r a : ℝ) - r / (unit:ℝ) * z| ≤ 1/2 + r / (unit:ℝ) * e := by
  refine (abs_sub_le _ (r / (unit:ℝ) * a) _).trans (add_le_add (rounded r a) ?_)
  rw [← mul_sub,abs_mul,abs_of_nonneg (by positivity : (0:ℝ) ≤ r / (unit:ℝ))]
  exact mul_le_mul_of_nonneg_left h (by positivity)

private theorem horner (r : ℕ) (hr : r ≤ unit) (small : r / (unit:ℝ) ≤ 87/1000)
    (i : ℕ) (hi : i ≤ 10) :
    |(acc r i : ℝ) - unit * series (r / (unit:ℝ)) i| ≤ 11/10 := by
  induction i with
  | zero =>
    have h := nearest unit (Nat.factorial 12) (Nat.factorial_pos _)
    change |(coeff 12:ℝ) - _| ≤ _ at h
    change |(coeff 12 : ℝ) - _| ≤ _
    simpa only [series,Nat.zero_add,Finset.sum_range_one,pow_zero,Nat.add_zero,Nat.sub_zero,
      ← mul_div_assoc,mul_one] using h.trans (show (1:ℝ)/2 ≤ 11/10 by norm_num)
  | succ i ih =>
    have c := nearest unit (Nat.factorial (11-i)) (Nat.factorial_pos _)
    change |(coeff (11-i):ℝ) - _| ≤ _ at c
    have m := product r _ _ _ (ih (by omega))
    have le := (mul_le hr (acc r i)).trans
      ((acc_le r i (by omega)).trans (coeff_order i (by omega)))
    change |(↑(coeff (11-i) - mul r (acc r i)):ℝ) - _| ≤ _
    rw [Nat.cast_sub le,recurrence _ _ (by omega),mul_sub,← mul_div_assoc,mul_one,abs_le]
    rw [abs_le] at c m
    constructor <;> linarith only [c,m,small]

private theorem taylor (y : ℝ) (hy : 0 ≤ y) (small : y ≤ 87/1000) :
    |(unit:ℝ) * (Real.exp (-y) - series y 12)| ≤ 1/1000 := by
  have h := Real.exp_bound (x := -y) (by rw [abs_neg,abs_of_nonneg hy]; linarith)
    (n := 13) (by decide)
  simp only [abs_neg,abs_of_nonneg hy] at h
  have bound : |Real.exp (-y) - series y 12| ≤
      (87/1000 : ℝ)^13 * (↑(13:ℕ).succ / (↑(Nat.factorial 13) * ↑(13:ℕ))) := by
    simpa only [series,Nat.sub_self,Nat.zero_add] using
      h.trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hy small _) (by positivity))
  rw [abs_mul,abs_of_nonneg (Nat.cast_nonneg unit)]
  exact (mul_le_mul_of_nonneg_left bound (Nat.cast_nonneg unit)).trans
    (by norm_num [unit,Nat.factorial])

private def start (r : ℕ) := r - mul r (mul r (acc r 10))

private theorem start_le (r : ℕ) : start r ≤ r := Nat.sub_le _ _

private def complement (y : ℝ) := (unit:ℝ) * (1 - Real.exp (-y))

private theorem start_error (r : ℕ) (hr : r ≤ unit) (small : r / (unit:ℝ) ≤ 87/1000) :
    |(start r:ℝ) - complement (r / (unit:ℝ))| ≤ 56/100 := by
  let y := r / (unit:ℝ)
  have pos : 0 ≤ y := by unfold y; positivity
  have a := product r _ _ _ (horner r hr small 10 (by decide))
  have m := product r _ _ _ (a.trans (show 1/2 + y * (11/10) ≤ 3/5 by
    dsimp [y]; linarith only [small]))
  have t := taylor y pos small
  have eq : series y 12 = 1 - y * (1 - y * series y 10) := by
    rw [recurrence y 11 (by decide),recurrence y 10 (by decide)]
    norm_num [Nat.factorial]
  have left : mul r (mul r (acc r 10)) ≤ r :=
    mul_le' _ ((mul_le hr _).trans ((acc_le r 10 (by decide)).trans (by decide)))
  have cancel : (unit:ℝ) * y = r := by
    exact mul_div_cancel₀ _ (by norm_num [unit] : (unit:ℝ) ≠ 0)
  rw [start,Nat.cast_sub left,complement,abs_le]
  rw [eq,abs_le] at t
  rw [abs_le] at m
  dsimp only [y] at t cancel
  constructor <;> linarith only [m,t,cancel,small]

private def twice (q : ℕ) := 2*q - mul q q

private theorem twice_le (q : ℕ) : twice q ≤ unit := by
  have hi : q*q < (mul q q+1)*unit := by
    exact lt_of_le_of_lt (Nat.le_add_right _ (unit/2))
      ((Nat.div_lt_iff_lt_mul (by decide : 0 < unit)).mp (Nat.lt_succ_self _))
  have gap : 2*q*unit ≤ unit*unit + q*q := by
    have aux : 2*(q:ℝ)*unit ≤ (unit:ℝ)*unit + q*q := by
      nlinarith [sq_nonneg ((unit:ℝ)-q)]
    exact_mod_cast aux
  have bound : 2*q < unit + (mul q q+1) := by
    apply (Nat.mul_lt_mul_right (by decide : 0 < unit)).mp
    rw [Nat.add_mul]
    exact lt_of_le_of_lt gap (Nat.add_lt_add_left hi _)
  unfold twice
  omega

private theorem unit_pos : (0:ℝ) < unit := by norm_num [unit]

private theorem twice_error (q : ℕ) (y e : ℝ) (hq : q ≤ unit) (hy : 0 ≤ y)
    (err : |(q:ℝ) - complement y| ≤ e) :
    |(twice q:ℝ) - complement (2*y)| ≤ 1/2 + 2*e := by
  have cast : (twice q:ℝ) = 2*(q:ℝ) - (mul q q:ℝ) := by
    have bound := mul_le hq q
    rw [twice,Nat.cast_sub (by omega),Nat.cast_mul,Nat.cast_ofNat]
  let w := 1 + Real.exp (-y) - q / (unit:ℝ)
  have hw : |w| ≤ 2 := by
    have low : (0:ℝ) ≤ q / (unit:ℝ) := by positivity
    have top := (div_le_one unit_pos).mpr (show (q:ℝ) ≤ unit by exact_mod_cast hq)
    unfold w
    rw [abs_le]
    constructor <;> linarith [Real.exp_pos (-y),Real.exp_le_one_iff.mpr (neg_nonpos.mpr hy)]
  have eq : 2 * (q:ℝ) - q / (unit:ℝ) * q - complement (2*y) =
      w * ((q:ℝ) - complement y) := by
    unfold w complement
    rw [show -(2*y) = -y + -y by ring,Real.exp_add]
    have h := unit_pos
    field_simp
    ring
  rw [cast]
  refine (abs_sub_le _ (2*(q:ℝ) - q / (unit:ℝ) * q) _).trans (add_le_add ?_ ?_)
  · rw [sub_sub_sub_cancel_left,abs_sub_comm]
    exact rounded q q
  · rw [eq,abs_mul]
    exact mul_le_mul hw err (abs_nonneg _) (by norm_num)

private def expanded (r : ℕ) := twice (twice (twice (start r)))

private theorem expanded_error (r : ℕ) (hr : r ≤ unit) (small : r / (unit:ℝ) ≤ 87/1000) :
    |(expanded r:ℝ) - complement (8 * (r / (unit:ℝ)))| ≤ 8 := by
  have a := twice_error _ _ _ ((start_le r).trans hr) (by positivity) (start_error r hr small)
  have b := twice_error _ _ _ (twice_le _) (by positivity) a
  have c := twice_error _ _ _ (twice_le _) (by positivity) b
  have eq (y : ℝ) : 2*(2*(2*y)) = 8*y := by ring
  rw [eq] at c
  exact c.trans (by norm_num)

private def shifted (q d : ℕ) := min (unit-q) (unit-1) / d

private theorem shifted_bound (q d : ℕ) : shifted q d < unit := by
  exact lt_of_le_of_lt ((Nat.div_le_self _ _).trans (min_le_right _ _))
    (by decide : unit - 1 < unit)

private theorem shift_error (q d : ℕ) (hq : q ≤ unit) (hd : 0 < d) :
    |(shifted q d:ℝ) - ((unit:ℝ)-q)/d| ≤ 1 := by
  let a := min (unit-q) (unit-1)
  have low := Nat.div_mul_le_self a d
  have high := (Nat.div_lt_iff_lt_mul hd).mp (Nat.lt_succ_self (a/d))
  rw [Nat.succ_mul] at high
  have l : shifted q d * d ≤ unit-q := low.trans (min_le_left _ _)
  have u : unit-q ≤ shifted q d * d + d := by
    change _ ≤ a/d * d + d
    unfold a at *
    omega
  have dg : (0:ℝ) < d := by exact_mod_cast hd
  have lo : (shifted q d:ℝ) * d ≤ unit-q := by
    rw [← Nat.cast_sub hq]
    exact_mod_cast l
  have up : (unit:ℝ)-q ≤ (shifted q d:ℝ) * d + d := by
    rw [← Nat.cast_sub hq]
    exact_mod_cast u
  rw [abs_le]
  constructor <;> field_simp <;> linarith

private def input (x : ℕ) := x / 2^128
private def actual (x : ℕ) := (x:ℝ) / 2^192
private def reduced (h : ℕ) := (h % log2 + 4) / 8

private theorem input_bound (x : ℕ) :
    (input x:ℝ) ≤ (unit:ℝ) * actual x ∧ (unit:ℝ) * actual x ≤ input x + 1 := by
  have eq : (unit:ℝ) * actual x = (x:ℝ) / 2^128 := by
    rw [unit,actual,Nat.cast_pow,Nat.cast_ofNat]
    field_simp
  rw [eq,le_div_iff₀ (by positivity),div_le_iff₀ (by positivity)]
  constructor
  · exact_mod_cast Nat.div_mul_le_self x (2^128)
  · exact_mod_cast ((Nat.div_lt_iff_lt_mul (by positivity : 0 < 2^128)).mp
      (Nat.lt_succ_self (input x))).le

private theorem log_bound :
    (log2:ℝ) ≤ (unit:ℝ) * Real.log 2 ∧ (unit:ℝ) * Real.log 2 ≤ log2 + 1 := by
  rw [mul_comm]
  exact ⟨(div_le_iff₀ unit_pos).mp log_lower,(le_div_iff₀ unit_pos).mp log_upper⟩

private theorem round_reduced (h : ℕ) :
    (↑(h % log2):ℝ) - 4 ≤ 8*(reduced h:ℝ) ∧
      8*(reduced h:ℝ) ≤ (↑(h % log2):ℝ) + 4 := by
  have a : h % log2 ≤ 8*reduced h + 4 := by unfold reduced; omega
  have b : 8*reduced h ≤ h % log2 + 4 := by unfold reduced; omega
  rw [sub_le_iff_le_add]
  exact ⟨by exact_mod_cast a,by exact_mod_cast b⟩

private theorem reduced_bound (h : ℕ) :
    reduced h ≤ unit ∧ reduced h / (unit:ℝ) ≤ 87/1000 := by
  have small := Nat.mod_lt h (by decide : 0 < log2)
  have bound : reduced h ≤ (log2 + 4) / 8 :=
    Nat.div_le_div_right (Nat.add_le_add_right small.le _)
  refine ⟨bound.trans (by decide), ?_⟩
  exact (div_le_div_of_nonneg_right (Nat.cast_le.mpr bound) unit_pos.le).trans
    (by norm_num [log2,unit])

private theorem residual (x s : ℕ) (hs : s = input x / log2) :
    |(s:ℝ) * Real.log 2 + 8*(reduced (input x) / (unit:ℝ)) - actual x| * unit ≤
      (s:ℝ) + 5 := by
  have decomp : (log2:ℝ) * s + ↑(input x % log2) = input x := by
    rw [hs]
    exact_mod_cast Nat.div_add_mod (input x) log2
  have loglo := mul_le_mul_of_nonneg_left log_bound.1 (Nat.cast_nonneg s)
  have loghi := mul_le_mul_of_nonneg_left log_bound.2 (Nat.cast_nonneg s)
  have round := round_reduced (input x)
  have truncate := input_bound x
  have cancel : (reduced (input x) / (unit:ℝ)) * unit = reduced (input x) :=
    div_mul_cancel₀ _ unit_pos.ne'
  rw [← abs_of_pos unit_pos,← abs_mul,abs_le,abs_of_pos unit_pos]
  constructor <;> linarith only [loglo,loghi,decomp,round,truncate,cancel,
    Nat.cast_nonneg (α := ℝ) s]

private theorem lower (x s : ℕ) (cap : s ≤ 64) (h : log2*s ≤ input x) :
    (↑(s-1):ℝ) * Real.log 2 ≤ actual x := by
  have enough : (s-1)*(log2+1) ≤ log2*s := by
    rw [Nat.mul_add,Nat.mul_one,Nat.mul_comm log2]
    unfold log2
    omega
  have hi := mul_le_mul_of_nonneg_left log_bound.2 (Nat.cast_nonneg (s-1))
  have drop : (↑(s-1):ℝ) * ((log2:ℝ)+1) ≤ (input x:ℝ) :=
    by exact_mod_cast (enough.trans h)
  apply le_of_mul_le_mul_left _ unit_pos
  rw [mul_left_comm]
  exact hi.trans (drop.trans (input_bound x).1)

private theorem small_exp (x : ℝ) (s : ℕ) (h : (s:ℝ) * Real.log 2 ≤ x) :
    Real.exp (-x) ≤ 1/(2:ℝ)^s := by
  have le := Real.exp_le_exp.mpr (neg_le_neg h)
  rwa [Real.exp_neg ((s:ℝ) * Real.log 2),Real.exp_nat_mul,Real.exp_log (by norm_num),
    ← one_div] at le

private theorem one_way (x y : ℝ) (s : ℕ) (h : (s:ℝ)*Real.log 2 ≤ x) :
    Real.exp (-x) - Real.exp (-y) ≤ |x-y| / (2:ℝ)^s := by
  have a := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (x-y)) (Real.exp_pos (-x)).le
  rw [← Real.exp_add,show -x + (x-y) = -y by ring] at a
  have b := mul_le_mul_of_nonneg_left (neg_le_abs (x-y)) (Real.exp_pos (-x)).le
  have c := mul_le_mul_of_nonneg_right (small_exp x s h) (abs_nonneg (x-y))
  rw [div_mul_eq_mul_div,one_mul] at c
  linarith only [a,b,c]

private theorem decay (x y : ℝ) (s : ℕ) (hx : (s:ℝ)*Real.log 2 ≤ x)
    (hy : (s:ℝ)*Real.log 2 ≤ y) :
    |Real.exp (-x) - Real.exp (-y)| ≤ |x-y| / (2:ℝ)^s := by
  exact abs_sub_le_iff.mpr ⟨one_way x y s hx,by rw [abs_sub_comm]; exact one_way y x s hy⟩

private def target (r s : ℕ) := (s:ℝ) * Real.log 2 + 8 * (r / (unit:ℝ))

private theorem reduction_error (x s : ℕ) (hs : s = input x / log2) (cap : s ≤ 64) :
    |Real.exp (-(target (reduced (input x)) s)) * unit - Real.exp (-(actual x)) * unit| ≤
      ((s:ℝ)+5) / 2^(s-1) := by
  have a : (↑(s-1):ℝ) * Real.log 2 ≤ target (reduced (input x)) s := by
    refine le_trans (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (Nat.sub_le s 1))
      (Real.log_nonneg (by norm_num : (1:ℝ) ≤ 2))) (le_add_of_nonneg_right ?_)
    positivity
  have b := lower x s cap (by rw [hs]; exact Nat.mul_div_le _ _)
  rw [← sub_mul,abs_mul,abs_of_pos unit_pos]
  refine (mul_le_mul_of_nonneg_right (decay _ _ _ a b) unit_pos.le).trans ?_
  rw [div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right (residual x s hs) (by positivity)

private theorem expansion_error (r s : ℕ) (hr : r ≤ unit) (small : r / (unit:ℝ) ≤ 87/1000) :
    |((unit:ℝ)-expanded r) / (2:ℝ)^s - Real.exp (-(target r s)) * unit| ≤
      8 / (2:ℝ)^s := by
  have eq : Real.exp (-(target r s)) * unit =
      ((unit:ℝ) - complement (8 * (r / (unit:ℝ)))) / (2:ℝ)^s := by
    rw [target,neg_add,Real.exp_add,Real.exp_neg ((s:ℝ)*Real.log 2),Real.exp_nat_mul,
      Real.exp_log (by norm_num),complement]
    ring
  rw [eq,← sub_div,sub_sub_sub_cancel_left,abs_div,abs_of_pos (by positivity : 0 < (2:ℝ)^s),
    abs_sub_comm]
  exact div_le_div_of_nonneg_right (expanded_error r hr small) (by positivity)

private theorem ledger (s : ℕ) :
    1 + (8 / (2:ℝ)^s + ((s:ℝ)+5) / 2^(s-1)) ≤ 14 := by
  cases s with
  | zero => norm_num
  | succ s =>
    have bound : (s:ℝ) + 1 ≤ 2^s := by
      exact_mod_cast (show s+1 ≤ 2^s from Nat.lt_two_pow_self)
    rw [Nat.succ_sub_one,Nat.cast_succ,pow_succ]
    field_simp
    linarith [Nat.cast_nonneg (α := ℝ) s]

private theorem live (x s : ℕ) (hs : s = input x / log2) (cap : s ≤ 64) :
    |(shifted (expanded (reduced (input x))) (2^s):ℝ) - Real.exp (-(actual x)) * unit| ≤
      14 := by
  let r := reduced (input x)
  have sh := shift_error (expanded r) (2^s) (twice_le _) (by positivity)
  rw [Nat.cast_pow,Nat.cast_ofNat] at sh
  obtain ⟨hr,small⟩ := reduced_bound (input x)
  refine (abs_sub_le _ (((unit:ℝ)-expanded r) / (2:ℝ)^s) _).trans (le_trans ?_ (ledger s))
  exact add_le_add sh ((abs_sub_le _ (Real.exp (-(target r s)) * unit) _).trans
    (add_le_add (expansion_error _ _ hr small) (reduction_error x s hs cap)))

private theorem cutoff (x : ℕ) (h : log2*64 ≤ input x) :
    |(0:ℝ) - Real.exp (-(actual x)) * unit| ≤ 14 := by
  have exp := small_exp (actual x) (64-1) (lower x 64 le_rfl h)
  rw [zero_sub,abs_neg,abs_of_pos (mul_pos (Real.exp_pos _) unit_pos)]
  exact (mul_le_mul_of_nonneg_right exp unit_pos.le).trans (by norm_num [unit])

private def fast (x : ℕ) : Fin (2^64) :=
  if input x < log2*64 then
    ⟨shifted (expanded (reduced (input x))) (2^(input x / log2)), shifted_bound _ _⟩
  else 0

private theorem fast_error (x : ℕ) :
    |((fast x).val:ℝ) - Real.exp (-((x:ℝ)/2^192)) * 2^64| ≤ 14 := by
  rw [show (2:ℝ)^64 = (unit:ℝ) by norm_num [unit]]
  change |((fast x).val:ℝ) - Real.exp (-(actual x)) * unit| ≤ 14
  rw [fast]
  split
  · next h =>
    have small := (Nat.div_lt_iff_lt_mul (by decide : 0 < log2)).mpr
      (by rw [Nat.mul_comm 64]; exact h : input x < 64 * log2)
    exact live x _ rfl small.le
  · next h =>
    simpa only [Fin.val_zero,Nat.cast_zero] using cutoff x (le_of_not_gt h)

private def reduceScan : ℕ → ℕ → ℕ → ℕ × ℕ :=
  Nat.rec (motive := fun _ => ℕ → ℕ → ℕ × ℕ) (fun h s => (h,s)) fun n recur h s =>
    let d := log2 <<< n
    if d ≤ h then recur (h-d) (2*s+1) else recur h (2*s)

private theorem reduceScan_succ (n : ℕ) (h : ℕ) (s : ℕ) :
    reduceScan (n+1) h s =
    let d := log2 <<< n
    if d ≤ h then reduceScan n (h-d) (2*s+1) else reduceScan n h (2*s) := rfl

private theorem reduce_invariant (n h s : ℕ) (bound : h < log2 * 2^n) :
    (reduceScan n h s).1 + log2 * (reduceScan n h s).2 = h + log2 * s * 2^n ∧
      (reduceScan n h s).1 < log2 := by
  induction n generalizing h s with
  | zero => simpa [reduceScan] using bound
  | succ n ih =>
    rw [reduceScan_succ]
    dsimp only
    rw [Nat.shiftLeft_eq]
    rw [pow_succ,← mul_assoc] at bound
    split
    · next take =>
      have p := ih (h - log2 * 2^n) (2*s+1) (by omega)
      refine ⟨p.1.trans ?_,p.2⟩
      rw [show log2 * (2*s+1) * 2^n = log2 * 2^n + log2 * s * 2^(n+1) by ring]
      omega
    · next skip =>
      have p := ih h (2*s) (lt_of_not_ge skip)
      exact ⟨p.1.trans (by ring),p.2⟩

private theorem reduce_eq (h : ℕ) (bound : h < log2 * 64) :
    reduceScan 6 h 0 = (h % log2,h / log2) := by
  have p := reduce_invariant 6 h 0 bound
  rw [mul_zero,zero_mul,add_zero] at p
  have q := (Nat.div_mod_unique (by decide : 0 < log2)).mpr p
  exact Prod.ext q.2.symm q.1.symm

private def shiftScan : ℕ → ℕ → ℕ → ℕ → ℕ :=
  Nat.rec (motive := fun _ => ℕ → ℕ → ℕ → ℕ) (fun _ _ value => value) fun _ recur k s value =>
    let next := if s % 2 = 1 then value >>> k else value
    recur (2*k) (s >>> 1) next

private theorem shiftScan_succ (n : ℕ) (k : ℕ) (s : ℕ) (value : ℕ) :
    shiftScan (n+1) k s value =
    let next := if s % 2 = 1 then value >>> k else value
    shiftScan n (2*k) (s >>> 1) next := rfl

private theorem shift_eq (n k s value : ℕ) (bound : s < 2^n) :
    shiftScan n k s value = value / 2^(k*s) := by
  induction n generalizing k s value with
  | zero =>
    have hs : s = 0 := by simp at bound; exact bound
    simp [shiftScan,hs]
  | succ n ih =>
    rw [shiftScan_succ]
    dsimp only
    rw [Nat.shiftRight_eq_div_pow, pow_one]
    rw [pow_succ] at bound
    rw [ih _ _ _ ((Nat.div_lt_iff_lt_mul (by decide : 0 < 2)).mpr bound)]
    split
    · next parity =>
      have d : k*s = k + 2*k*(s/2) := by
        have p := Nat.mod_add_div s 2
        rw [parity] at p
        exact (congrArg (k * ·) p.symm).trans (by ring)
      rw [Nat.shiftRight_eq_div_pow,Nat.div_div_eq_div_mul,d,pow_add]
    · next parity =>
      have d : k*s = 2*k*(s/2) := by
        have p : 2*(s/2) = s := by omega
        exact (congrArg (k * ·) p.symm).trans (by ring)
      rw [d]

private def scan (x : ℕ) : ℕ :=
  let h := input x
  if h < log2 * 64 then
    let p := reduceScan 6 h 0
    let r := (p.1 + 4) >>> 3
    let z := expanded r
    let e := if z = 0 then unit-1 else unit-z
    shiftScan 6 1 p.2 e
  else 0

private theorem scan_eq (x : ℕ) : scan x = (fast x).val := by
  have clipped (q : ℕ) : (if q = 0 then unit-1 else unit-q) = min (unit-q) (unit-1) := by
    split <;> omega
  rw [scan,fast]
  by_cases h : input x < log2*64
  · have small := (Nat.div_lt_iff_lt_mul (by decide : 0 < log2)).mpr
      (by rw [Nat.mul_comm 64]; exact h : input x < 64 * log2)
    simp only [ite_eq_left h,reduce_eq _ h,Nat.shiftRight_eq_div_pow,clipped,
      shift_eq 6 1 _ _ small,one_mul]
    rfl
  · simp [h]

private theorem scan_error (x : ℕ) (t : Fin (2^64)) (computed : t.val = scan x) :
    |(t.val:ℝ) - Real.exp (-((x:ℝ)/2^192)) * 2^64| ≤ 14 := by
  rw [computed,scan_eq]
  exact fast_error x

private def mulWord (a b : BitVec 64) :=
  (((a.setWidth 128 * b.setWidth 128 + BitVec.ofNat 128 (2^63)) >>> 64).setWidth 64)

private theorem mulWord_eq (a b : BitVec 64) :
    (mulWord a b).toNat = mul a.toNat b.toNat := by
  have ha := a.isLt
  have hb := b.isLt
  have a128 : a.toNat < 2^128 := by omega
  have b128 : b.toNat < 2^128 := by omega
  have max : a.toNat*b.toNat ≤ (2^64-1)*(2^64-1) :=
    Nat.mul_le_mul (by omega) (by omega)
  have product : a.toNat*b.toNat < 2^128 := by omega
  have fits : a.toNat*b.toNat + 2^63 < 2^128 := by omega
  have out : mul a.toNat b.toNat < unit :=
    lt_of_le_of_lt (mul_le ha.le _) hb
  rw [mulWord,BitVec.toNat_setWidth,BitVec.toNat_ushiftRight,BitVec.toNat_add,
    BitVec.toNat_mul,BitVec.toNat_setWidth,BitVec.toNat_setWidth,BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt a128,Nat.mod_eq_of_lt b128,Nat.mod_eq_of_lt product,
    Nat.mod_eq_of_lt (by decide : 2^63 < 2^128),Nat.mod_eq_of_lt fits,
    Nat.shiftRight_eq_div_pow]
  exact Nat.mod_eq_of_lt out

private theorem subWord_eq (a b : BitVec 64) (le : b.toNat ≤ a.toNat) :
    (a-b).toNat = a.toNat-b.toNat :=
  BitVec.toNat_sub_of_le (BitVec.le_def.mpr le)

private def slot (i : ℕ) := (table[i]?).getD 0

private theorem slot_eq (i : ℕ) (hi : i < 11) : slot i = coeff (12-i) := by
  rw [slot,← coefficients]
  simp [hi]

private def accWord (r : BitVec 64) : ℕ → BitVec 64 :=
  Nat.rec (motive := fun _ => BitVec 64) (BitVec.ofNat 64 (slot 0)) fun i a =>
    BitVec.ofNat 64 (slot (i+1)) - mulWord r a

private theorem accWord_eq (r : BitVec 64) (i : ℕ) (hi : i ≤ 10) :
    (accWord r i).toNat = acc r.toNat i := by
  induction i with
  | zero =>
    change (BitVec.ofNat 64 (slot 0)).toNat = coeff 12
    rw [slot_eq 0 (by decide),BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (by decide)
  | succ i ih =>
    change (BitVec.ofNat 64 (slot (i+1)) - mulWord r (accWord r i)).toNat = _
    rw [slot_eq (i+1) (by omega),show 12 - (i+1) = 11-i by omega]
    have c : coeff (11-i) < 2^64 :=
      (show ∀ j : Fin 10, coeff (11-j.val) < 2^64 by decide) ⟨i,by omega⟩
    have le : (mulWord r (accWord r i)).toNat ≤ (BitVec.ofNat 64 (coeff (11-i))).toNat := by
      rw [mulWord_eq,ih (by omega),BitVec.toNat_ofNat,Nat.mod_eq_of_lt c]
      exact (mul_le r.isLt.le _).trans
        ((acc_le _ _ (by omega)).trans (coeff_order _ (by omega)))
    exact (subWord_eq _ _ le).trans (by
      rw [BitVec.toNat_ofNat,Nat.mod_eq_of_lt c,mulWord_eq,ih (by omega)]
      rfl)

private def startWord (r : BitVec 64) := r - mulWord r (mulWord r (accWord r 10))

private theorem startWord_eq (r : BitVec 64) :
    (startWord r).toNat = start r.toNat := by
  rw [startWord,subWord_eq]
  · rw [mulWord_eq,mulWord_eq,accWord_eq r 10 le_rfl]
    rfl
  · rw [mulWord_eq]
    exact mul_le' _ (BitVec.isLt _).le

private def twiceWord (q : BitVec 64) := (q <<< 1) - mulWord q q

private theorem twiceWord_eq (q : BitVec 64) (bound : 2*q.toNat < unit) :
    (twiceWord q).toNat = twice q.toNat := by
  have eq : (q <<< 1).toNat = 2*q.toNat := by
    rw [BitVec.toNat_shiftLeft,Nat.shiftLeft_eq,pow_one,Nat.mul_comm q.toNat]
    exact Nat.mod_eq_of_lt bound
  rw [twiceWord,subWord_eq]
  · rw [eq,mulWord_eq]
    rfl
  · rw [eq,mulWord_eq]
    exact (mul_le q.isLt.le _).trans (by omega)

private def expandedWord (r : BitVec 64) :=
  twiceWord (twiceWord (twiceWord (startWord r)))

private theorem expandedWord_eq (r : BitVec 64) (bound : 8*r.toNat < unit) :
    (expandedWord r).toNat = expanded r.toNat := by
  let a := startWord r
  have b : 2*a.toNat < unit := by
    rw [show a.toNat = _ from startWord_eq r]
    have h := start_le r.toNat
    omega
  have hb := twiceWord_eq a b
  have c : 2*(twiceWord a).toNat < unit := by
    rw [hb,show a.toNat = _ from startWord_eq r]
    have h := start_le r.toNat
    unfold twice
    omega
  have hc := twiceWord_eq _ c
  have d : 2*(twiceWord (twiceWord a)).toNat < unit := by
    rw [hc,hb,show a.toNat = _ from startWord_eq r]
    have h := start_le r.toNat
    unfold twice
    omega
  change (twiceWord (twiceWord (twiceWord a))).toNat = _
  rw [twiceWord_eq _ d,hc,hb,show a.toNat = _ from startWord_eq r]
  rfl

private def rightWord : ℕ → ℕ → ℕ → BitVec 64 → BitVec 64 :=
  Nat.rec (motive := fun _ => ℕ → ℕ → BitVec 64 → BitVec 64) (fun _ _ v => v) fun _ recur k s v =>
    let mask := if s % 2 = 1 then BitVec.allOnes 64 else 0#64
    let next := v ^^^ ((v ^^^ (v >>> k)) &&& mask)
    recur (2*k) (s >>> 1) next

private theorem rightWord_succ (n : ℕ) (k : ℕ) (s : ℕ) (v : BitVec 64) :
    rightWord (n+1) k s v =
    let mask := if s % 2 = 1 then BitVec.allOnes 64 else 0#64
    let next := v ^^^ ((v ^^^ (v >>> k)) &&& mask)
    rightWord n (2*k) (s >>> 1) next := rfl

private theorem rightWord_eq (n k s : ℕ) (v : BitVec 64) :
    (rightWord n k s v).toNat = shiftScan n k s v.toNat := by
  induction n generalizing k s v with
  | zero => rfl
  | succ n ih =>
    rw [rightWord_succ,ih,shiftScan_succ]
    by_cases h : s % 2 = 1
    · simp only [ite_eq_left h,BitVec.and_allOnes,← BitVec.xor_assoc,
        BitVec.xor_self,BitVec.zero_xor,BitVec.toNat_ushiftRight]
    · simp only [ite_eq_right h,BitVec.and_zero,BitVec.xor_zero]

private def roundedWord (m : ℕ) := (BitVec.ofNat 64 m + BitVec.ofNat 64 4) >>> 3

private theorem roundedWord_eq (m : ℕ) (hm : m < log2) :
    (roundedWord m).toNat = (m+4) >>> 3 ∧ 8*(roundedWord m).toNat < unit := by
  unfold log2 at hm
  rw [roundedWord,BitVec.toNat_ushiftRight,BitVec.toNat_add,BitVec.toNat_ofNat,
    BitVec.toNat_ofNat,Nat.mod_eq_of_lt (by omega : m < 2^64),
    Nat.mod_eq_of_lt (by decide : 4 < 2^64),Nat.mod_eq_of_lt (by omega : m+4 < 2^64)]
  refine ⟨rfl,?_⟩
  rw [Nat.shiftRight_eq_div_pow,unit]
  omega

private def saturate (z : BitVec 64) :=
  -z ||| (if z.toNat < 1 then BitVec.allOnes 64 else 0#64)

private theorem saturate_eq (z : BitVec 64) :
    (saturate z).toNat = if z.toNat = 0 then unit-1 else unit-z.toNat := by
  simp only [saturate,Nat.lt_one_iff]
  by_cases h : z.toNat = 0
  · rw [ite_eq_left h,ite_eq_left h,BitVec.or_allOnes,BitVec.toNat_allOnes]
    rfl
  · rw [ite_eq_right h,ite_eq_right h,BitVec.or_zero,BitVec.toNat_neg]
    exact Nat.mod_eq_of_lt (Nat.sub_lt (by decide) (Nat.pos_of_ne_zero h))

private def reduceWord : ℕ → BitVec 128 → ℕ → BitVec 128 × ℕ :=
  Nat.rec (motive := fun _ => BitVec 128 → ℕ → BitVec 128 × ℕ) (fun h s => (h,s)) fun n recur h s =>
    let step := BitVec.ofNat 128 log2 <<< n
    if step ≤ h then recur (h-step) (2*s+1) else recur h (2*s)

private theorem reduceWord_succ (n : ℕ) (h : BitVec 128) (s : ℕ) :
    reduceWord (n+1) h s =
    let step := BitVec.ofNat 128 log2 <<< n
    if step ≤ h then reduceWord n (h-step) (2*s+1) else reduceWord n h (2*s) := rfl

private def unpack (p : BitVec 128 × ℕ) := (p.1.toNat,p.2)

private theorem reduceWord_eq (n : ℕ) (hn : n ≤ 6) (h : BitVec 128) (s : ℕ) :
    unpack (reduceWord n h s) = reduceScan n h.toNat s := by
  induction n generalizing h s with
  | zero => rfl
  | succ n ih =>
    have fit : log2 * 2^n < 2^128 := lt_of_le_of_lt
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide : 0 < 2)
        (show n ≤ 6 by omega))) (by decide)
    have eq : (BitVec.ofNat 128 log2 <<< n).toNat = log2 <<< n := by
      rw [BitVec.toNat_shiftLeft,BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (by decide : log2 < 2^128),Nat.shiftLeft_eq,Nat.mod_eq_of_lt fit]
    rw [reduceWord_succ,reduceScan_succ]
    by_cases take : (BitVec.ofNat 128 log2 <<< n) ≤ h
    · have step : log2 <<< n ≤ h.toNat := by rw [← eq]; exact BitVec.le_def.mp take
      rw [ite_eq_left take,ite_eq_left step,ih (by omega),BitVec.toNat_sub_of_le take,eq]
    · have skip : ¬ log2 <<< n ≤ h.toNat := by rw [← eq]; exact mt BitVec.le_def.mpr take
      rw [ite_eq_right take,ite_eq_right skip,ih (by omega)]

private def initial (h : ℕ) :=
  unpack (reduceWord 6 (BitVec.ofNat 128 (if h < log2*64 then h else 0)) 0)

private theorem initial_eq (h : ℕ) (live : h < log2*64) : initial h = (h % log2,h / log2) := by
  have fit := lt_trans live (by decide : log2*64 < 2^128)
  rw [initial,ite_eq_left live,reduceWord_eq _ le_rfl,BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt fit,reduce_eq _ live]

private def highThreshold (h : ℕ) : Fin (2^64) :=
  let live := h < log2 * 64
  let p := initial h
  let e := saturate (expandedWord (roundedWord p.1))
  (rightWord 6 1 p.2 e &&& (if live then BitVec.allOnes 64 else 0#64)).toFin

private def fastWord (x : ℕ) := highThreshold (input x)

private theorem threshold_eq (x : ℕ) : (fastWord x).val = scan x := by
  rw [fastWord,highThreshold,scan]
  by_cases h : input x < log2 * 64
  · simp only [ite_eq_left h,reduce_eq _ h,initial_eq _ h,BitVec.and_allOnes]
    have hr := roundedWord_eq _ (Nat.mod_lt (input x) (by decide : 0 < log2))
    change (rightWord _ _ _ _).toNat = _
    rw [rightWord_eq,saturate_eq,expandedWord_eq _ hr.2,hr.1]
  · simp only [ite_eq_right h,BitVec.and_zero]
    rfl

private theorem threshold_error (x : ℕ) :
    |((fastWord x).val:ℝ) - Real.exp (-((x:ℝ)/2^192)) * 2^64| ≤ 14 :=
  scan_error x _ (threshold_eq x)

private def pack (a b c d : Fin (2^64)) :=
  a.val + unit*b.val + 2^128 * (c.val + unit*d.val)

private theorem high_words (a b c d : Fin (2^64)) :
    input (pack a b c d) = c.val + unit*d.val := by
  have low : a.val + unit*b.val < 2^128 := by
    have ha := a.isLt
    have hb := b.isLt
    unfold unit
    omega
  rw [input,pack,Nat.add_mul_div_left _ _ (by positivity : 0 < 2^128),Nat.div_eq_of_lt low,
    zero_add]

private theorem words_error (a b c d : Fin (2^64)) :
    |((highThreshold (c.val + unit*d.val)).val:ℝ) -
      Real.exp (-((pack a b c d:ℝ)/2^192)) * 2^64| ≤ 14 := by
  rw [← high_words a b c d]
  exact threshold_error (pack a b c d)

end
end Whiteout.CoinFast
