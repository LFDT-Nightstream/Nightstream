import tests.Whiteout.Transport

/-! # Certified Q192 rounding of the four dummy accept probabilities -/

namespace Whiteout.CoinDummy
open Whiteout.Sampler
noncomputable section

private def scale : ℕ := 2 ^ 242
private def seed : ℕ :=
  7067280420149616809716087544702390342876252197935085763270078523308813586

private theorem seed_interval :
    (seed : ℝ) / scale ≤ Real.exp (-1/65536) ∧
      Real.exp (-1/65536) ≤ ((seed+3 : ℕ) : ℝ) / scale := by
  have h := Real.exp_bound (x := -1/65536) (by norm_num) (n := 14) (by decide)
  rw [abs_le] at h
  norm_num [seed,scale,Finset.sum_range_succ,Nat.factorial] at h ⊢
  constructor <;> linarith

private def squareLoop (a gain n : ℕ) : ℕ := Nat.rec (motive := fun _ => ℕ) a (fun _ z => (z*z)/scale + gain) n

private theorem square_interval (x : ℝ) (a b n : ℕ) (lo : (a : ℝ) / scale ≤ x)
    (hi : x ≤ (b : ℝ) / scale) :
    (squareLoop a 0 n : ℝ) / scale ≤ x ^ (2^n) ∧
      x ^ (2^n) ≤ (squareLoop b 1 n : ℝ) / scale := by
  have sp : 0 < scale := by decide
  have sp' : (0 : ℝ) < scale := by exact_mod_cast sp
  have xp : 0 ≤ x := (by positivity : (0 : ℝ) ≤ a / (scale : ℝ)).trans lo
  induction n with
  | zero => rw [pow_zero,pow_one]; exact ⟨lo,hi⟩
  | succ n ih =>
    let l := squareLoop a 0 n
    let u := squareLoop b 1 n
    rw [pow_succ,pow_mul,pow_two]
    change (↑(l*l/scale + 0) : ℝ) / scale ≤ _ ∧ _ ≤ (↑(u*u/scale + 1) : ℝ) / scale
    constructor
    · refine le_trans ?_ (mul_self_le_mul_self (by positivity) ih.1)
      rw [add_zero,div_mul_div_comm]
      field_simp
      rw [pow_two]
      exact_mod_cast Nat.div_mul_le_self (l*l) scale
    · refine le_trans (mul_self_le_mul_self (by positivity) ih.2) ?_
      rw [div_mul_div_comm]
      field_simp
      rw [pow_two,mul_comm (scale : ℝ)]
      exact_mod_cast ((Nat.div_lt_iff_lt_mul sp).mp (Nat.lt_succ_self (u*u/scale))).le

private def lo := squareLoop seed 0 11
private def hi := squareLoop (seed+3) 1 11
private def lo64 := squareLoop seed 0 17
private def hi64 := squareLoop (seed+3) 1 17

private theorem exp_bounds :
    (lo : ℝ) / scale ≤ Real.exp (-1/32) ∧ Real.exp (-1/32) ≤ (hi : ℝ) / scale ∧
    (lo64 : ℝ) / scale ≤ Real.exp (-2) ∧ Real.exp (-2) ≤ (hi64 : ℝ) / scale := by
  have a := square_interval _ _ _ 11 seed_interval.1 seed_interval.2
  have b := square_interval _ _ _ 17 seed_interval.1 seed_interval.2
  rw [← Real.exp_nat_mul,show (↑(2^11 : ℕ) : ℝ) * (-1/65536) = -1/32 by norm_num] at a
  rw [← Real.exp_nat_mul,show (↑(2^17 : ℕ) : ℝ) * (-1/65536) = -2 by norm_num] at b
  exact ⟨a.1,a.2,b⟩

private def term (a i : ℕ) := Real.exp (-((a : ℝ) + 4*i)^2 / 32)

private theorem term_power (a i : ℕ) :
    term a i = Real.exp (-1/32) ^ ((a+4*i)^2 % 64) * Real.exp (-2) ^ ((a+4*i)^2 / 64) := by
  let n := (a+4*i)^2
  have h : ↑(n % 64) + (64:ℝ) * ↑(n/64) = ((a:ℝ)+4*i)^2 := by
    exact_mod_cast Nat.mod_add_div n 64
  rw [term,← Real.exp_nat_mul,← Real.exp_nat_mul,← Real.exp_add]
  apply congrArg Real.exp
  rw [← h]
  dsimp only [n]
  ring

private def fixed (x y n : ℕ) := x^(n%64) * y^(n/64) * scale^(145-(n%64+n/64))
private def mass (x y a n : ℕ) :=
  Nat.rec (motive := fun _ => ℕ) 0 (fun i z => z + fixed x y ((a+4*i)^2)) n
private def factor := (scale : ℝ)^145
private theorem scale_pos : (0 : ℝ) < scale := by exact_mod_cast (show 0 < scale by decide)
private theorem factor_pos : 0 < factor := by
  unfold factor
  have h : 0 < (scale : ℝ) := by exact_mod_cast (show 0 < scale by decide)
  positivity

private theorem fixed_eq (x y a i : ℕ) (ha : a ≤ 4) (hi : i < 18) :
    let n := (a+4*i)^2
    (fixed x y n : ℝ) =
      (((x:ℝ)/scale)^(n%64) * ((y:ℝ)/scale)^(n/64)) * factor := by
  let n := (a+4*i)^2
  have m : n ≤ 72^2 := Nat.pow_le_pow_left (show a+4*i ≤ 72 by omega) _
  have b : n%64 + n/64 ≤ 145 := by omega
  have sp := scale_pos
  dsimp only
  rw [fixed,Nat.cast_mul,Nat.cast_mul,Nat.cast_pow,Nat.cast_pow,Nat.cast_pow,
    div_pow,div_pow,div_mul_div_comm,← pow_add,factor,
    show (scale:ℝ)^145 = (scale:ℝ)^(n%64+n/64) * (scale:ℝ)^(145-(n%64+n/64))
       by rw [← pow_add,Nat.add_sub_of_le b],
    ← mul_assoc,div_mul_cancel₀ _ (pow_ne_zero _ sp.ne')]

private theorem mass_bounds (a n : ℕ) (ha : a ≤ 4) (hn : n ≤ 18) :
    (mass lo lo64 a n : ℝ) ≤ (∑ i ∈ Finset.range n, term a i) * factor ∧
    (∑ i ∈ Finset.range n, term a i) * factor ≤ (mass hi hi64 a n : ℝ) := by
  induction n with
  | zero =>
    change ((0:ℕ) : ℝ) ≤ _ ∧ _ ≤ ((0:ℕ) : ℝ)
    simp
  | succ n ih =>
    have old := ih (by omega)
    obtain ⟨l,h,l',h'⟩ := exp_bounds
    have low := pow_le_pow_left₀ (by positivity) l (((a+4*n)^2)%64)
    have low' := pow_le_pow_left₀ (by positivity) l' (((a+4*n)^2)/64)
    have high := pow_le_pow_left₀ (Real.exp_pos _).le h (((a+4*n)^2)%64)
    have high' := pow_le_pow_left₀ (Real.exp_pos _).le h' (((a+4*n)^2)/64)
    have step (x y : ℕ) : mass x y a (n+1) = mass x y a n + fixed x y ((a+4*n)^2) := rfl
    rw [step,step,Nat.cast_add,Nat.cast_add,Finset.sum_range_succ,add_mul,term_power,
      fixed_eq lo lo64 a n ha hn,fixed_eq hi hi64 a n ha hn]
    exact ⟨add_le_add old.1 (mul_le_mul_of_nonneg_right
      (mul_le_mul low low' (by positivity) (by positivity)) factor_pos.le),
      add_le_add old.2 (mul_le_mul_of_nonneg_right
      (mul_le_mul high high' (by positivity) (by positivity)) factor_pos.le)⟩

private theorem exp_small : Real.exp (-3/4) ≤ 1/2 := by
  have h := pow_le_pow_left₀ (by norm_num) (Real.add_one_le_exp (3/32)) 8
  rw [← Real.exp_nat_mul,show (↑(8 : ℕ) : ℝ) * (3/32) = 3/4 by norm_num] at h
  have h2 : 2 ≤ Real.exp (3/4) := le_trans (by norm_num) h
  rw [neg_div,Real.exp_neg,← one_div]
  exact one_div_le_one_div_of_le (by norm_num) h2

private theorem tail_term (a n : ℕ) :
    term a (n+18) ≤ (1/2 : ℝ)^216 * (1/2 : ℝ)^n := by
  have sq : 24 * ((216:ℝ) + n) ≤ ((a:ℝ) + 4*(↑(n+18 : ℕ) : ℝ))^2 := by
    have h : 0 ≤ (a:ℝ) := Nat.cast_nonneg _
    have t : 0 ≤ (n:ℝ) := Nat.cast_nonneg _
    rw [Nat.cast_add,Nat.cast_ofNat]
    nlinarith [sq_nonneg ((a:ℝ)+4*n)]
  rw [← pow_add]
  refine le_trans ?_ (pow_le_pow_left₀ (Real.exp_pos _).le exp_small _)
  rw [term,← Real.exp_nat_mul,Real.exp_le_exp,Nat.cast_add,Nat.cast_ofNat]
  push_cast at sq ⊢
  linarith

private def side (a : ℕ) := ∑' i, term a i

private theorem tail_sum (a : ℕ) :
    Summable (term a) ∧
    (∑ i ∈ Finset.range 18, term a i) ≤ side a ∧
    side a ≤ (∑ i ∈ Finset.range 18, term a i) + (1/2 : ℝ)^215 := by
  have s := (summable_geometric_of_lt_one (by norm_num : 0 ≤ (1/2:ℝ)) (by norm_num)).mul_left
    ((1/2 : ℝ)^216)
  have f : Summable (fun n => term a (n+18)) :=
    Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le) (tail_term a) s
  have h := (summable_nat_add_iff 18).mp f
  have b := f.tsum_le_tsum (tail_term a) s
  rw [tsum_mul_left,tsum_geometric_of_lt_one (by norm_num) (by norm_num)] at b
  refine ⟨h,h.sum_le_tsum _ (fun _ _ => (Real.exp_pos _).le),?_⟩
  rw [side,← h.sum_add_tsum_nat_add 18]
  refine add_le_add le_rfl (b.trans_eq ?_)
  rw [show 216 = 215 + 1 by decide,pow_succ,mul_assoc]
  norm_num

private theorem theta_eq (r : ℕ) (hr : r ≤ 4) :
    theta r = side r + side (4-r) := by
  let f := weight (1/16) 0 r
  have p : (fun n : ℕ => f ↑n) = term r := by
    funext n
    unfold term f weight
    rw [Int.cast_natCast]
    apply congrArg Real.exp
    ring
  have q : (fun n : ℕ => f (-(↑n+1))) = term (4-r) := by
    funext n
    unfold term f weight
    rw [Int.cast_neg,Int.cast_add,Int.cast_natCast,Int.cast_one,Nat.cast_sub hr,Nat.cast_ofNat]
    apply congrArg Real.exp
    ring
  have sp : Summable (fun n : ℕ => f ↑n) := by rw [p]; exact (tail_sum _).1
  have sq : Summable (fun n : ℕ => f (-(↑n+1))) := by rw [q]; exact (tail_sum _).1
  change (∑' i, f i) = _
  refine (tsum_of_nat_of_neg_add_one sp sq).trans ?_
  rw [p,q]
  rfl

private def lower (r : ℕ) := (mass lo lo64 r 18 + mass lo lo64 (4-r) 18) * 2^214
private def upper (r : ℕ) := (mass hi hi64 r 18 + mass hi hi64 (4-r) 18) * 2^214 + scale^145
private def denom : ℝ := ((scale^145 * 2^214 : ℕ) : ℝ)

private theorem theta_bounds (r : ℕ) (hr : r ≤ 4) :
    (lower r : ℝ) ≤ theta r * denom ∧ theta r * denom ≤ (upper r : ℝ) := by
  have a := mass_bounds r 18 hr le_rfl
  have b := mass_bounds (4-r) 18 (by omega) le_rfl
  have u := (tail_sum r).2
  have v := (tail_sum (4-r)).2
  have de : denom = factor * 2^214 := by
    rw [denom,Nat.cast_mul,Nat.cast_pow,Nat.cast_pow,Nat.cast_ofNat,factor]
  rw [theta_eq r hr,lower,upper,de,Nat.cast_add,Nat.cast_mul,Nat.cast_mul,Nat.cast_pow,
    Nat.cast_pow,Nat.cast_add,Nat.cast_add,Nat.cast_ofNat,← mul_assoc,add_mul (side r) (side (4-r)) factor]
  constructor
  · have fp := factor_pos.le
    exact mul_le_mul_of_nonneg_right
      (add_le_add (a.1.trans (mul_le_mul_of_nonneg_right u.1 fp))
        (b.1.trans (mul_le_mul_of_nonneg_right v.1 fp))) (by positivity)
  · have fp := factor_pos.le
    have h₁ := add_le_add (mul_le_mul_of_nonneg_right u.2 fp)
      (mul_le_mul_of_nonneg_right v.2 fp)
    rw [add_mul,add_mul] at h₁
    have bound := add_le_add a.2 b.2
    have c : (1 / 2 : ℝ)^215 * factor * 2^214 = factor / 2 := by
      rw [show 215 = 214 + 1 by decide,pow_succ,div_pow]
      field_simp
    change _ ≤ _ + factor
    have h₂ := mul_le_mul_of_nonneg_right h₁ (by positivity : (0:ℝ) ≤ 2^214)
    have h₃ := mul_le_mul_of_nonneg_right bound (by positivity : (0:ℝ) ≤ 2^214)
    linarith only [h₂,h₃,c]

private theorem theta_pos (r : ℕ) (hr : r ≤ 4) : 0 < theta r := by
  rw [theta_eq r hr,side,side]
  exact add_pos (Summable.tsum_pos ((tail_sum r).1)
    (fun _ => (Real.exp_pos _).le) 0 (Real.exp_pos _))
    (Summable.tsum_pos ((tail_sum (4-r)).1)
    (fun _ => (Real.exp_pos _).le) 0 (Real.exp_pos _))

private def dummyCut (r : Fin 4) : ℕ :=
  if r.val = 0 then 0xffffffd209000840c44f84a7009cf5a7c2d1607de43a05c5
  else if r.val = 2 then 0xffffffffff0a841ba4c86012c9141742857b895d7b2c9522
  else 0xffffffe90405441e1981d6986383ce090cdd3a928ebe968d

private def certified (r : Fin 4) : Prop :=
  0 < dummyCut r ∧ dummyCut r ≤ 2^192 ∧
  2 * dummyCut r * (1099511639543 * upper r.val) ≤
    2^193 * (2^40 * lower 0) + 1099511639543 * upper r.val ∧
  2^193 * (2^40 * upper 0) ≤ 2 * dummyCut r * (1099511639543 * lower r.val) +
    1099511639543 * lower r.val
private instance (r : Fin 4) : Decidable (certified r) := by unfold certified; infer_instance

private theorem certificates (r : Fin 4) : certified r := by
  have h : ∀ i ∈ ([0,1,2,3] : List (Fin 4)), certified i := by decide
  apply h
  simp
  omega

private theorem ratio_close {w a b c d : ℕ} {num den S : ℝ} (hpos : 0 < den)
    (fp : 0 < S) (z : (a : ℝ) ≤ den * S ∧ den * S ≤ b)
    (f : (c : ℝ) ≤ num * S ∧ num * S ≤ d)
    (pos : 0 < w) (cl : 2 * w * b ≤ 2^193 * c + b) (cu : 2^193 * d ≤ 2 * w * a + a) :
    |(w : ℝ) / (↑(2^192 : ℕ)) - num / den| ≤ 1 / 2^193 := by
  have lp : 0 ≤ 2 * (w : ℝ) - 1 := by
    have h : (1 : ℝ) ≤ w := by exact_mod_cast pos
    linarith
  have up : 0 ≤ 2 * (w : ℝ) + 1 := by positivity
  have bot : (2 * (w : ℝ) - 1) * den ≤ 2^193 * num := by
    refine le_of_mul_le_mul_right ?_ fp
    rw [mul_assoc,mul_assoc (2^193 : ℝ)]
    refine (mul_le_mul_of_nonneg_left z.2 lp).trans
      (le_trans ?_ (mul_le_mul_of_nonneg_left f.1 (by positivity)))
    rw [sub_mul,one_mul,sub_le_iff_le_add]
    exact_mod_cast cl
  have top : 2^193 * num ≤ (2 * (w : ℝ) + 1) * den := by
    refine le_of_mul_le_mul_right ?_ fp
    rw [mul_assoc,mul_assoc (2 * (w : ℝ) + 1)]
    refine (mul_le_mul_of_nonneg_left f.2 (by positivity)).trans
      (le_trans ?_ (mul_le_mul_of_nonneg_left z.1 up))
    rw [add_mul,one_mul]
    exact_mod_cast cu
  rw [abs_sub_le_iff,Nat.cast_pow,Nat.cast_ofNat]
  constructor <;> field_simp <;> linarith

private theorem weighted (r m : ℕ) (hr : r ≤ 4) :
    ((m * lower r : ℕ) : ℝ) ≤ (m : ℝ) * theta r * denom ∧
    (m : ℝ) * theta r * denom ≤ ((m * upper r : ℕ) : ℝ) := by
  have b := theta_bounds r hr
  rw [Nat.cast_mul,Nat.cast_mul,mul_assoc]
  exact ⟨mul_le_mul_of_nonneg_left b.1 (by positivity),
    mul_le_mul_of_nonneg_left b.2 (by positivity)⟩

private theorem cut_le (r : Fin 4) : dummyCut r ≤ 2^192 := (certificates r).2.1

private theorem cut_error {X L : Type} (s : Stage X L) :
    |(dummyCut s.residue : ℝ) / 2^192 - s.dummy| ≤ 1 / 2^193 := by
  let r := s.residue
  obtain ⟨pos,_,cl,cu⟩ := certificates r
  have d := weighted r.val 1099511639543 r.isLt.le
  have num := weighted 0 (2^40) (by decide)
  have tp := theta_pos r.val r.isLt.le
  have dp : 0 < ((1099511639543 : ℕ) : ℝ) * theta r.val := by positivity
  have fp : 0 < denom := by
    unfold denom
    exact_mod_cast (show 0 < scale^145 * 2^214 by decide)
  have h := ratio_close (S := denom) (w := dummyCut r) (a := 1099511639543 * lower r.val)
    (b := 1099511639543 * upper r.val) (c := 2^40 * lower 0) (d := 2^40 * upper 0) dp fp d num pos cl cu
  rw [Nat.cast_pow,Nat.cast_pow,Nat.cast_zero,Nat.cast_ofNat,Nat.cast_ofNat] at h
  have eq : s.dummy = (2^40 * theta 0) / (1099511639543 * theta r.val) := by
    rw [Stage.dummy,dummyEnvelope,div_mul_eq_mul_div,div_div_eq_mul_div,mul_comm]
  rw [eq]
  exact h

private theorem relaxed {X L : Type} (s : Stage X L) :
    |(dummyCut s.residue : ℝ) / 2^192 - s.dummy| ≤ 1 / 2^161 :=
  (cut_error s).trans (one_div_le_one_div_of_le (by positivity)
    (pow_le_pow_right₀ (by norm_num) (by decide)))

end
end Whiteout.CoinDummy
