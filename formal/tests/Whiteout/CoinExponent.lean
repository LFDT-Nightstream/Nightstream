import tests.Whiteout.CoinCoset

/-! # Fixed-point payload exponent and clamped acceptance -/

namespace Whiteout.CoinExponent
open Whiteout.Privacy
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinCoset `Whiteout.CoinCoset
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-zk-prover/src/gaussian/fixed.rs:72–117 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private def sigmaMant : ℕ := 25256 * 2^38
private def reciprocal : ℕ := (2^(106+255) / sigmaMant^2) / 2^(106-2*38-2*12)
private def propReciprocal : ℕ := 10000 * 2^256 / (2*620^2)

private theorem profile :
    2^52 ≤ sigmaMant ∧ sigmaMant < 2^53 ∧
    2^105 < sigmaMant^2 ∧ sigmaMant^2 < 2^106 ∧
    620 * 2^(38+11) ≤ sigmaMant*100 ∧ sigmaMant*100 < 620 * 2^(38+12) ∧
    575 * 2^(38+12) < sigmaMant*100 ∧
    reciprocal = 2^280 / (2*25256^2) ∧ propReciprocal ≤ reciprocal ∧ reciprocal < 2^256 := by
  decide +kernel

-- akita-zk-prover/src/gaussian/sampler.rs:110–136 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private def distance (k : ℕ) (d : Digit) :=
  k*2^32 + if d.1.val = 0 then d.2.val * 2^20 else 2^32 - d.2.val * 2^20
private def t (k : ℕ) (d : Digit) := distance k d ^ 2 * reciprocal / 2^128
private def p (k : ℕ) := k^2 * propReciprocal / 2^64
private def x (k : ℕ) (d : Digit) := t k d - p k

private theorem distance_eq (k : ℕ) (d : Digit) :
    (distance k d : ℝ)^2 = (value k d : ℝ)^2 * 2^40 := by
  have h : (distance k d : ℤ) = |value k d| * 2^20 := by
    rw [distance,value]
    split
    · rw [abs_of_nonpos (by omega)]
      omega
    · rw [abs_of_nonneg (by omega)]
      omega
  have hh : (distance k d : ℝ) = |(value k d : ℝ)| * 2^20 := by exact_mod_cast h
  rw [hh,mul_pow,sq_abs,← pow_mul]

private theorem size (k : ℕ) (hk : k ≤ 100) (d : Digit) :
    distance k d ^ 2 ≤ 2^128 ∧ k^2 ≤ 2^64 := by
  have h : distance k d ≤ 101*2^32 := by unfold distance; split <;> omega
  exact ⟨(Nat.pow_le_pow_left h 2).trans (by decide),
    (Nat.pow_le_pow_left hk 2).trans (by decide)⟩

private theorem second_floor (a b : ℕ) (hb : 0 < b) : a ≤ (a / b + 1) * b :=
  ((Nat.div_lt_iff_lt_mul hb).mp (Nat.lt_succ_self (a/b))).le

private theorem floor_bound (v n d c : ℕ) (hd : 0 < d) (hc : 0 < c) (hv : v ≤ c) :
    let q := v * (n/d) / c
    (q : ℝ) ≤ v * (n : ℝ) / (d*c : ℝ) ∧ v * (n : ℝ) / (d*c : ℝ) ≤ q + 2 := by
  let q := v * (n/d) / c
  have lo : q * (d*c) ≤ v*n := by
    rw [mul_comm d c,← mul_assoc]
    exact (Nat.mul_le_mul_right d (Nat.div_mul_le_self _ _)).trans
      (by rw [mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self _ _))
  have hi : v*n ≤ (q+2) * (d*c) := by
    calc
      _ ≤ v * ((n/d+1)*d) := Nat.mul_le_mul_left _ (second_floor _ _ hd)
      _ = (v*(n/d)+v)*d := by ring
      _ ≤ ((q+1)*c+c)*d :=
        Nat.mul_le_mul_right d (Nat.add_le_add (second_floor _ _ hc) hv)
      _ = _ := by ring
  dsimp only
  rw [le_div_iff₀ (by positivity),div_le_iff₀ (by positivity)]
  exact ⟨by exact_mod_cast lo,by exact_mod_cast hi⟩

private theorem profile_selection :
    (List.range 13).find? (fun m => sigmaMant * 100 < 620 * 2^(38+m)) = some 12 ∧
    [155,172,191,212,235,260,286,310,323,338,355,375,398,420,440,470,500,535,575,620].find?
      (fun a => sigmaMant * 100 ≤ a * 2^(38+12)) = some 620 := by decide +kernel

private theorem t_bound (k : ℕ) (hk : k ≤ 100) (d : Digit) :
    (t k d : ℝ) ≤ (value k d : ℝ)^2 / (2*25256^2) * 2^192 ∧
    (value k d : ℝ)^2 / (2*25256^2) * 2^192 ≤ (t k d : ℝ) + 2 := by
  have h := floor_bound (distance k d ^ 2) (2^280) (2*25256^2) (2^128)
    (by decide) (by decide) (size k hk d).1
  have eq : (((distance k d)^2 : ℕ) : ℝ) * ((2^280 : ℕ) : ℝ) /
      (↑(2*25256^2 : ℕ) * ↑(2^128 : ℕ)) = (value k d : ℝ)^2 / (2*25256^2) * 2^192 := by
    rw [show (2^280 : ℕ) = 2^140 * 2^140 by decide +kernel]
    push_cast
    rw [distance_eq]
    ring
  dsimp only at h
  rw [eq] at h
  rw [t,show reciprocal = 2^280 / (2*25256^2) by decide +kernel]
  exact h

private theorem p_bound (k : ℕ) (hk : k ≤ 100) :
    (p k : ℝ) ≤ (k : ℝ)^2 / (2*(31/5)^2) * 2^192 ∧
    (k : ℝ)^2 / (2*(31/5)^2) * 2^192 ≤ (p k : ℝ) + 2 := by
  have h := floor_bound (k^2) (10000 * 2^256) (2*620^2) (2^64) (by decide) (by decide)
    ((Nat.pow_le_pow_left hk 2).trans (by decide))
  have eq : ((k^2 : ℕ) : ℝ) * ((10000 * 2^256 : ℕ) : ℝ) /
      (↑(2*620^2 : ℕ) * ↑(2^64 : ℕ)) = (k : ℝ)^2 / (2*(31/5)^2) * 2^192 := by
    push_cast
    ring
  dsimp only at h
  rw [eq] at h
  exact h

private def exponent (k : ℕ) (d : Digit) :=
  (value k d : ℝ)^2 / (2*25256^2) - (k : ℝ)^2 / (2*(31/5)^2)

private theorem exponent_nonneg (k : ℕ) (d : Digit) : 0 ≤ exponent k d :=
  neg_nonpos.mp (Real.exp_le_one_iff.mp (keep_unit k d).2)

private theorem x_bound (k : ℕ) (hk : k ≤ 100) (d : Digit) :
    |(x k d : ℝ) / 2^192 - exponent k d| ≤ 2 / 2^192 := by
  have a := t_bound k hk d
  have b := p_bound k hk
  have nonneg := mul_nonneg (exponent_nonneg k d) (by positivity : (0:ℝ) ≤ 2^192)
  rw [x,abs_sub_le_iff]
  constructor
  · rw [sub_le_iff_le_add,div_le_iff₀ (by positivity),add_mul,div_mul_cancel₀ _ (by positivity)]
    rcases le_total (p k) (t k d) with h | h
    · rw [Nat.cast_sub h,exponent,sub_mul]
      linarith
    · rw [Nat.sub_eq_zero_of_le h,Nat.cast_zero]
      linarith
  · rw [sub_le_iff_le_add,← add_div,le_div_iff₀ (by positivity),exponent,sub_mul]
    have h : (t k d : ℝ) ≤ (↑(t k d - p k) : ℝ) + p k := by
      exact_mod_cast (show t k d ≤ t k d - p k + p k by omega)
    linarith

private theorem x_fits (k : ℕ) (hk : k ≤ 100) (d : Digit) :
    t k d < 2^256 ∧ p k < 2^256 ∧ x k d < 2^256 := by
  have a : t k d < 2^256 := by
    rw [t,Nat.div_lt_iff_lt_mul (by decide)]
    exact lt_of_le_of_lt (Nat.mul_le_mul_right _ (size k hk d).1) (by decide +kernel)
  have b : p k < 2^256 := by
    rw [p,Nat.div_lt_iff_lt_mul (by decide)]
    exact lt_of_le_of_lt (Nat.mul_le_mul_right _ (size k hk d).2) (by decide +kernel)
  exact ⟨a,b,lt_of_le_of_lt (Nat.sub_le _ _) a⟩

private theorem exp_shift {a b e : ℝ} (ha : 0 ≤ a) (he : 0 ≤ e) (h : b - a ≤ e) :
    Real.exp (-a) - Real.exp (-b) ≤ e := by
  have u := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (a-b)) (Real.exp_nonneg (-a))
  rw [add_mul,← Real.exp_add,show a-b + -a = -b by ring,one_mul] at u
  have z := mul_le_mul_of_nonneg_right h (Real.exp_nonneg (-a))
  have w := mul_le_of_le_one_right he (Real.exp_le_one_iff.mpr (neg_nonpos.mpr ha))
  linarith

private theorem shifted (k : ℕ) (hk : k ≤ 100) (d : Digit) :
    |Real.exp (-((x k d : ℝ) / 2^192)) - keep k d| ≤ 2 / 2^192 := by
  have h := abs_sub_le_iff.mp (x_bound k hk d)
  exact abs_sub_le_iff.mpr
    ⟨exp_shift (by positivity) (by positivity) h.2,
      exp_shift (exponent_nonneg k d) (by positivity) h.1⟩

-- akita-zk-prover/src/gaussian/exp_ct.rs:36–80,187–214 at 5658dae258a29b1d407a54559b15ae7ae068dc04
private def mantissa (m : ℕ → ℕ) (k : ℕ) (d : Digit) :=
  if x k d = 0 then 2^192 else m (x k d)
private def shift (s : ℕ → ℕ) (k : ℕ) (d : Digit) :=
  if x k d = 0 then 0 else s (x k d)

private def exponentialAccuracy (m s : ℕ → ℕ) :=
  ∀ v, 0 < v → v < 2^256 →
    m v < 2^192 ∧ s v ≤ 256 ∧
    |(m v : ℝ) / 2^192 / 2^(s v) - Real.exp (-((v : ℝ) / 2^192))| ≤ 1/2^190

private theorem proposal_accuracy (m s : ℕ → ℕ) (h : exponentialAccuracy m s) :
    accuracy (mantissa m) (shift s) := by
  intro k hk d
  have bound := shifted k hk d
  by_cases zero : x k d = 0
  · rw [mantissa,shift,ite_eq_left zero,ite_eq_left zero]
    refine ⟨le_rfl,by decide,?_⟩
    norm_num [zero] at bound ⊢
    exact bound.trans (by norm_num)
  · obtain ⟨hm,hs,eq⟩ := h (x k d) (Nat.pos_of_ne_zero zero) (x_fits k hk d).2.2
    rw [mantissa,shift,ite_eq_right zero,ite_eq_right zero]
    refine ⟨hm.le,hs,(abs_sub_le _ _ _).trans ((add_le_add eq bound).trans ?_)⟩
    norm_num

private theorem acceptance (m s : ℕ → ℕ) (h : exponentialAccuracy m s) :
    1/4 ≤ success (trial (mantissa m) (shift s)) :=
  acceptance_lower _ _ (proposal_accuracy m s h)

private theorem returned (m s : ℕ → ℕ) (h : exponentialAccuracy m s)
    (f : ℤ → ℝ) (hf : Test f) :
    |given (trial (mantissa m) (shift s)) f - gaussian f| ≤ 936 * (1/2^193) :=
  conditioned _ _ (proposal_accuracy m s h) f hf

end
end Whiteout.CoinExponent
