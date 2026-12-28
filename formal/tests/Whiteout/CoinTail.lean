import tests.Whiteout.CoinExact

/-! # Full integer Gaussian comparison for a starting lift -/

namespace Whiteout.CoinTail
open Whiteout.Privacy
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  for m in [`CoinCdt,`CoinExact] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem first_tail : Real.exp (-128) ≤ 1 / 2 ^ 184 := by
  have h := pow_le_pow_left₀ (Real.exp_nonneg _) base_interval.2 256
  rw [← Real.exp_nat_mul,show (↑(256 : ℕ) : ℝ) * (-1/2) = -128 by norm_num] at h
  refine h.trans ?_
  rw [div_pow,div_le_div_iff₀ (pow_pos (Nat.cast_pos.mpr (by decide)) _) (by positivity),one_mul]
  exact_mod_cast (show high ^ 256 * 2 ^ 184 ≤ scale ^ 256 by decide)

private def point (f : ℤ → ℝ) (x : ℤ) := Real.exp ((x : ℝ)^2 * (-1/2)) * f (4*x)

private def majorant (j : ℕ) := 1 / 2^184 * (1/2 : ℝ)^j

private theorem tail_bound (f : ℤ → ℝ) (hf : Test f) (j : ℕ) (x : ℤ)
    (hx : x = 16 + j ∨ x = -16 - j) :
    0 ≤ point f x ∧ point f x ≤ majorant j := by
  have half : Real.exp (-1) ≤ 1 / 2 := by
    rw [Real.exp_neg,← one_div]
    exact one_div_le_one_div_of_le (by positivity) (by linarith [Real.add_one_le_exp 1])
  have slope : (x : ℝ)^2 * (-1/2) ≤ -128 + j * (-1) := by
    rcases hx with h | h <;> rw [h] <;> push_cast <;> linarith [sq_nonneg (j : ℝ),
      show (0 : ℝ) ≤ j by positivity]
  refine ⟨mul_nonneg (Real.exp_nonneg _) (hf _).1,?_⟩
  refine (mul_le_of_le_one_right (Real.exp_nonneg _) (hf _).2).trans
    ((Real.exp_monotone slope).trans ?_)
  rw [Real.exp_add,Real.exp_nat_mul]
  exact mul_le_mul first_tail (pow_le_pow_left₀ (Real.exp_nonneg _) half _)
    (pow_nonneg (Real.exp_nonneg _) _) (by positivity)

private def split : (Fin 31 ⊕ ℕ ⊕ ℕ) ≃ ℤ :=
  Equiv.ofBijective (Sum.elim (fun i : Fin 31 => (i.val : ℤ) - 15)
    (Sum.elim (fun i : ℕ => 16 + (i : ℤ)) (fun i : ℕ => -16 - (i : ℤ)))) (by
      constructor
      · rintro (i | i | i) (j | j | j) h <;> simp only [Sum.elim_inl,Sum.elim_inr] at h
        all_goals first | omega | congr 2; omega
      · intro x
        by_cases h : x > 15
        · exact ⟨.inr (.inl (x-16).toNat), by simp; omega⟩
        by_cases k : x < -15
        · exact ⟨.inr (.inr (-16-x).toNat), by simp; omega⟩
        exact ⟨.inl ⟨(x+15).toNat,by omega⟩,by simp; omega⟩)

private def clipped := truncated.map fun i => -60 + 4 * (i : ℤ)

private theorem finite_part (f : ℤ → ℝ) :
    ∑ i : Fin 31, point f (split (.inl i)) = mass 31 * clipped.mean f := by
  rw [clipped,Game.map,Game.mean_bind]
  change _ = mass 31 * ∑ i : Fin 31, (weight i.val / mass 31) *
    (Game.pure (-60 + 4 * (i.val : ℤ))).mean f
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [← mul_assoc,mul_div_cancel₀ _ total_pos.ne',Game.mean_pure]
  change point f ((i.val : ℤ) - 15) = _
  rw [point,Int.cast_sub,Int.cast_natCast,Int.cast_ofNat,weight,
    show 4 * ((i.val : ℤ) - 15) = -60 + 4 * i.val by omega]

private theorem small_rays (f : ℤ → ℝ) (hf : Test f) (q : ℕ → ℤ)
    (hq : ∀ j, q j = 16 + j ∨ q j = -16 - j) :
    Summable (fun j => point f (q j)) ∧
      0 ≤ ∑' j, point f (q j) ∧ ∑' j, point f (q j) ≤ 2 / 2^184 := by
  have h : Summable majorant :=
    (summable_geometric_of_lt_one (by norm_num : (0 : ℝ) ≤ 1/2) (by norm_num)).mul_left _
  have gt := fun j => (tail_bound f hf j (q j) (hq j)).1
  have le := fun j => (tail_bound f hf j (q j) (hq j)).2
  have s := Summable.of_nonneg_of_le gt le h
  refine ⟨s,tsum_nonneg gt,(s.tsum_le_tsum le h).trans ?_⟩
  unfold majorant
  rw [tsum_mul_left,tsum_geometric_of_lt_one (by norm_num) (by norm_num)]
  norm_num

private def raw (f : ℤ → ℝ) := ∑' i, point f i

private theorem tails (f : ℤ → ℝ) (hf : Test f) :
    mass 31 * clipped.mean f ≤ raw f ∧ raw f ≤ mass 31 * clipped.mean f + 4 / 2^184 := by
  obtain ⟨ps,pl,ph⟩ := small_rays f hf (fun j => split (.inr (.inl j))) (fun _ => Or.inl rfl)
  obtain ⟨ns,nl,nh⟩ := small_rays f hf (fun j => split (.inr (.inr j))) (fun _ => Or.inr rfl)
  have sum : Summable (fun i : ℕ ⊕ ℕ => point f (split (.inr i))) := Summable.sum _ ps ns
  have eq : raw f = mass 31 * clipped.mean f +
      ((∑' j, point f (split (.inr (.inl j)))) + (∑' j, point f (split (.inr (.inr j))))) := by
    rw [raw,← split.tsum_eq (point f), Summable.tsum_sum
      (f := fun i => point f (split i)) (hasSum_fintype _).summable sum,
      tsum_fintype,finite_part,Summable.tsum_sum
        (f := fun i => point f (split (.inr i))) ps ns]
  constructor <;> linarith


private theorem normalized (f : ℤ → ℝ) (hf : Test f) :
    |clipped.mean f - raw f / raw (fun _ => 1)| ≤ 4 / 2^184 := by
  have m : 1 ≤ mass 31 := by
    have h : weight 15 ≤ mass 31 :=
      Finset.single_le_sum (f := weight) (fun _ _ => Real.exp_nonneg _)
        (Finset.mem_range.mpr (by decide : 15 < 31))
    norm_num [weight] at h
    exact h
  have den := tails (fun _ => 1) (fun _ => ⟨zero_le_one,le_rfl⟩)
  rw [Game.mean_const,mul_one] at den
  have pos := lt_of_lt_of_le zero_lt_one (m.trans den.1)
  have num := tails f hf
  have range := clipped.range hf
  have mul := mul_le_mul_of_nonneg_left den.1 range.1
  have upper := mul_le_mul_of_nonneg_left den.2 range.1
  have d := mul_le_mul_of_nonneg_left (m.trans den.1) (by positivity : (0 : ℝ) ≤ 4 / 2^184)
  rw [abs_sub_le_iff]
  constructor
  · rw [sub_le_comm,le_div_iff₀ pos]
    linarith [mul_le_mul_of_nonneg_left range.2 (by positivity : (0 : ℝ) ≤ 4 / 2^184)]
  · rw [sub_le_iff_le_add,div_le_iff₀ pos]
    linarith

private theorem start_full (f : ℤ → ℝ) (hf : Test f) :
    |(Game.uniform fun u => Game.pure (start u)).mean f - raw f / raw (fun _ => 1)| ≤ 1 / 2^181 := by
  refine (abs_sub_le _ (clipped.mean f) _).trans
    ((add_le_add (start_exact f hf) (normalized f hf)).trans ?_)
  norm_num

end
end Whiteout.CoinTail
