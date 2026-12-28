import tests.Whiteout.CoinCdt

/-! # Integer certificates for the truncated starting Gaussian CDF -/

namespace Whiteout.CoinExact
open Whiteout.Privacy
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinCdt `Whiteout.CoinCdt
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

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

private def low : ℕ := squareLoop seed 0 15
private def high : ℕ := squareLoop (seed+3) 1 15

private theorem base_interval :
    (low : ℝ) / scale ≤ Real.exp (-1/2) ∧ Real.exp (-1/2) ≤ (high : ℝ) / scale := by
  have h := square_interval _ _ _ 15 seed_interval.1 seed_interval.2
  rw [← Real.exp_nat_mul,show (↑(2^15 : ℕ) : ℝ) * (-1/65536) = -1/2 by norm_num] at h
  exact h

private def sq (i : ℕ) := (i - 15 + (15 - i)) ^ 2
private def fixedWeight (a i : ℕ) := a ^ (sq i) * scale ^ (225 - sq i)
private def fixedMass (a n : ℕ) : ℕ :=
  Nat.rec (motive := fun _ => ℕ) 0 (fun i prior => prior + fixedWeight a i) n
private def cutAt (i : ℕ) := startCuts[i]?.getD 0
private def certified (i : ℕ) : Prop :=
  0 < cutAt i ∧
  2 * cutAt i * fixedMass high 31 ≤ 2^193 * fixedMass low (i+1) + fixedMass high 31 ∧
    2^193 * fixedMass high (i+1) ≤ 2 * cutAt i * fixedMass low 31 + fixedMass low 31
private instance certifiedD (i : ℕ) : Decidable (certified i) := by unfold certified; infer_instance

private theorem all_cuts : ∀ i ∈ List.range 30, certified i := by decide

private def weight (i : ℕ) := Real.exp (((i : ℝ) - 15)^2 * (-1/2))
private def mass (n : ℕ) := ∑ i ∈ Finset.range n, weight i

private theorem weight_eq (i : ℕ) : weight i = Real.exp (-1/2) ^ sq i := by
  rw [weight,← Real.exp_nat_mul]
  have h : ((i : ℝ) - 15)^2 = (sq i : ℝ) := by
    rw [sq,Nat.cast_pow]
    rcases le_total i 15 with hi | hi
    · rw [Nat.sub_eq_zero_of_le hi,zero_add,Nat.cast_sub hi]
      norm_num
      ring
    · rw [Nat.sub_eq_zero_of_le hi,add_zero,Nat.cast_sub hi]
      norm_num
  rw [h]

private def factor : ℝ := ((scale^225 : ℕ) : ℝ)

private theorem fixed_eq (i : ℕ) (hi : i < 31) (a : ℕ) :
    (fixedWeight a i : ℝ) = ((a : ℝ) / scale) ^ sq i * factor := by
  have bound : sq i ≤ 225 := by
    exact Nat.pow_le_pow_left (show i - 15 + (15 - i) ≤ 15 by omega) 2
  have sp : (0 : ℝ) < scale := by exact_mod_cast (show 0 < scale by decide)
  rw [fixedWeight,Nat.cast_mul,Nat.cast_pow,Nat.cast_pow,div_pow,factor,Nat.cast_pow,
    show (scale : ℝ) ^ 225 = (scale : ℝ) ^ sq i * (scale : ℝ) ^ (225 - sq i)
      by rw [← pow_add,Nat.add_sub_of_le bound],← mul_assoc,div_mul_cancel₀ _ (pow_ne_zero _ sp.ne')]

private theorem mass_bounds (n : ℕ) (hn : n ≤ 31) :
    (fixedMass low n : ℝ) ≤ mass n * factor ∧ mass n * factor ≤ (fixedMass high n : ℝ) := by
  induction n with
  | zero =>
    change ((0 : ℕ) : ℝ) ≤ mass 0 * factor ∧ mass 0 * factor ≤ ((0 : ℕ) : ℝ)
    simp [mass]
  | succ n ih =>
    have h := ih (by omega)
    have lo := pow_le_pow_left₀ (by positivity) base_interval.1 (sq n)
    have up := pow_le_pow_left₀ (Real.exp_pos _).le base_interval.2 (sq n)
    have nxt (a : ℕ) : fixedMass a (n+1) = fixedMass a n + fixedWeight a n := rfl
    have add : mass (n+1) = mass n + weight n := Finset.sum_range_succ _ _
    rw [nxt,nxt,Nat.cast_add,Nat.cast_add,add,add_mul,weight_eq,fixed_eq n hn,fixed_eq n hn]
    have fp : 0 ≤ factor := by unfold factor; positivity
    exact ⟨add_le_add h.1 (mul_le_mul_of_nonneg_right lo fp),
      add_le_add h.2 (mul_le_mul_of_nonneg_right up fp)⟩


private theorem total_pos : 0 < mass 31 :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨0,Finset.mem_range.mpr (by decide)⟩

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

private theorem cut_close (i : ℕ) (hi : i < 30) :
    |(cutAt i : ℝ) / (↑(2^192 : ℕ)) - mass (i+1) / mass 31| ≤ 1 / 2^193 := by
  have cert := all_cuts i (List.mem_range.mpr hi)
  obtain ⟨pos,cl,cu⟩ := cert
  have fp : 0 < factor := Nat.cast_pos.mpr (show 0 < scale^225 by decide)
  have z := mass_bounds 31 le_rfl
  have c := mass_bounds (i+1) (by omega)
  exact ratio_close (w := cutAt i) (S := factor) (den := mass 31) (num := mass (i+1))
    (a := fixedMass low 31) (b := fixedMass high 31)
    (c := fixedMass low (i+1)) (d := fixedMass high (i+1)) total_pos fp z c pos cl cu


private def truncated : Game ℕ where
  tape := Fin 31
  coins := {
    weight := fun i => weight i.val / mass 31
    nonneg := fun _ => div_nonneg (Real.exp_pos _).le total_pos.le
    total := by
      rw [← Finset.sum_div,Fin.sum_univ_eq_sum_range]
      exact div_self total_pos.ne'
  }
  out := Fin.val

private theorem truncated_cdf (i : ℕ) (hi : i < 30) :
    cdf truncated i = mass (i+1) / mass 31 := by
  change (∑ t : Fin 31, weight t.val / mass 31 * (if t.val ≤ i then 1 else 0)) =
    mass (i+1) / mass 31
  rw [Fin.sum_univ_eq_sum_range (fun j => weight j / mass 31 * (if j ≤ i then 1 else 0))]
  have r : (Finset.range 31).filter (fun j => j ≤ i) = Finset.range (i+1) := by
    ext j
    rw [Finset.mem_filter,Finset.mem_range,Finset.mem_range]
    omega
  simp only [mul_ite,mul_one,mul_zero,← Finset.sum_filter,r,← Finset.sum_div]
  rfl

private theorem start_exact :
    Close (Game.uniform fun u => Game.pure (start u))
      (truncated.map fun i => -60 + 4 * (i : ℤ)) (30 * (1 / 2^193)) := by
  apply start_error
  · exact fun t => Nat.le_of_lt_succ t.isLt
  · intro i hi
    have ht : i < 30 := hi
    rw [truncated_cdf i ht]
    have h := cut_close i ht
    rw [cutAt,List.getElem?_eq_getElem hi,Option.getD_some] at h
    exact h

end
end Whiteout.CoinExact
