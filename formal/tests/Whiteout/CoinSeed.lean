import tests.Whiteout.CoinExp
import tests.Whiteout.CoinRayTail

/-! # Transport seeds from the clipped public reciprocal and exponential -/

namespace Whiteout.CoinSeed
noncomputable section

run_cmd do
  for m in [`CoinRays,`CoinExp,`CoinExponent,`CoinHorner] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hidden := if m == `CoinHorner then [`product,`decode] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hidden :: s.openDecls }

private def sq : ℕ := 25256^2
private def cap := 8192 * sq
private def argument (v : ℕ) := v * (2^256/(32*sq)) / 2^64
private def target (v : ℕ) := (v : ℝ) / (32 * sq)
private def rounded (v : ℕ) :=
  let pair := ref (argument (min v cap))
  pair.1 / 2^pair.2

private theorem scaled (v : ℕ) (hv : v ≤ cap) :
    |(argument v : ℝ) / 2^192 - target v| ≤ 2 / 2^192 := by
  have h := floor_bound v (2^256) (32*sq) (2^64) (by decide) (by decide)
    (hv.trans (by decide))
  have eq : (v:ℝ) * ((2^256:ℕ):ℝ) / (↑(32*sq:ℕ) * ↑(2^64:ℕ)) = target v * 2^192 := by
    delta target
    push_cast
    ring
  dsimp only at h
  rw [eq] at h
  rw [argument,abs_sub_comm,abs_of_nonneg (sub_nonneg.mpr ((div_le_iff₀ (by positivity)).mpr h.1)),
    sub_le_iff_le_add',← add_div,le_div_iff₀ (by positivity)]
  exact h.2

private theorem clipped (v : ℕ) :
    |Real.exp (-target (min v cap)) - Real.exp (-target v)| ≤ 1/2^192 := by
  by_cases b : v ≤ cap
  · rw [min_eq_left b,sub_self,abs_zero]
    positivity
  rw [min_eq_right ((lt_of_not_ge b).le)]
  have small : target cap ≤ target v :=
    div_le_div_of_nonneg_right (Nat.cast_le.mpr ((lt_of_not_ge b).le)) (by positivity)
  rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_monotone (neg_le_neg small)))]
  refine (sub_le_self _ (Real.exp_nonneg _)).trans ?_
  rw [Real.exp_neg,← one_div]
  apply one_div_le_one_div_of_le (by positivity)
  have h : (2:ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp 1]
  have p := pow_le_pow_left₀ (by norm_num) h 192
  rw [← Real.exp_nat_mul] at p
  exact p.trans (Real.exp_monotone (by norm_num [target,cap,sq]))

private theorem truncate (m s : ℕ) :
    |((m / 2^s : ℕ):ℝ) / 2^192 - (m:ℝ) / 2^192 / 2^s| ≤ 1 / 2^192 := by
  have h := down m (2^s) (by positivity)
  rw [Nat.cast_pow,Nat.cast_ofNat] at h
  rw [div_right_comm (m:ℝ),← sub_div,abs_div,abs_of_pos (by positivity : (0:ℝ) < 2^192)]
  exact div_le_div_of_nonneg_right h (by positivity)

private theorem seed_error (v : ℕ) :
    |(rounded v:ℝ) / 2^192 - Real.exp (-target v)| ≤ 1 / 2^189 := by
  let a := argument (min v cap)
  have h := (accuracy a).2.2
  have t := truncate (ref a).1 (ref a).2
  have q := (exp_gap (by positivity : (0:ℝ) ≤ (a:ℝ) / 2^192)
    (show 0 ≤ target (min v cap) by unfold target; positivity)).trans (scaled _ (min_le_right _ _))
  have x := (abs_sub_le _ _ _).trans (add_le_add t h)
  have y := (abs_sub_le _ _ _).trans (add_le_add q (clipped v))
  exact ((abs_sub_le _ _ _).trans (add_le_add x y)).trans (by norm_num)

private def seed (v : ℕ) : Seed :=
  Seed.mk (rounded v) (Real.exp (-target v))
    ((Nat.div_le_self _ _).trans (accuracy (argument (min v cap))).1.le)
    (by rw [abs_of_pos (Real.exp_pos _),Real.exp_le_one_iff]; unfold target; exact neg_nonpos.mpr (by positivity))
    (seed_error v)

end
end Whiteout.CoinSeed
