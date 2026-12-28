import tests.Whiteout.PrivateLaw

/-! # Finite leftover hash bound for joint image laws -/

namespace Whiteout.LawHash
open Whiteout.Privacy
attribute [local instance] Game.finite
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.PrivateLaw `Whiteout.PrivateLaw
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {K S Y : Type} [Fintype K] [Fintype S] [Fintype Y]

private theorem sum_square (f : Y → ℝ) :
    (∑ y, f y) ^ 2 ≤ (Fintype.card Y : ℝ) * ∑ y, f y ^ 2 := by
  simpa using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Y => (1 : ℝ)) f

private theorem centered_close (p q : Game Y) :
    Close p q ((∑ y, |mass p y - mass q y|) / 2) := by
  intro f hf
  let c := fun y => 2 * f y - 1
  have mean (g : Game Y) : g.mean c = 2 * g.mean f - 1 := by
    simp only [c, Game.mean, mul_sub, Finset.sum_sub_distrib, mul_one, g.coins.total,
      Finset.mul_sum, mul_left_comm]
  rw [le_div_iff₀' (by norm_num), ← abs_of_pos (show (0 : ℝ) < 2 by norm_num), ← abs_mul,
    show 2 * (p.mean f - q.mean f) = p.mean c - q.mean c by rw [mean, mean]; ring,
    expand p Finset.univ (fun _ => Finset.mem_univ _) c,
    expand q Finset.univ (fun _ => Finset.mem_univ _) c, ← Finset.sum_sub_distrib]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  apply Finset.sum_le_sum
  intro y _
  rw [← sub_mul, abs_mul]
  apply mul_le_of_le_one_right (abs_nonneg _)
  exact abs_le.mpr ⟨by dsimp [c]; linarith [(hf y).1], by dsimp [c]; linarith [(hf y).2]⟩

variable [Nonempty Y]

private theorem deficit_square (p : Game Y) :
    (2 * deficit p (Game.uniform Game.pure)) ^ 2 ≤
      (Fintype.card Y : ℝ) * (p.mean (mass p) - 1 / Fintype.card Y) := by
  let q : Game Y := Game.uniform Game.pure
  have u (y : Y) : mass q y = 1 / Fintype.card Y := by
    classical
    dsimp only [q]
    delta mass
    rw [Game.mean_uniform]
    simp [Game.mean_pure, average]
  have total : ∑ y, mass p y = 1 := by
    have h := p.mean_const 1
    rw [expand p Finset.univ (fun _ => Finset.mem_univ _)] at h
    simpa only [mul_one] using h
  have d := (le_div_iff₀' (by norm_num : (0 : ℝ) < 2)).mp (minimal (centered_close p q))
  have dn : 0 ≤ 2 * deficit p q :=
    mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => le_max_right _ _)
  refine (sq_le_sq₀ dn (Finset.sum_nonneg fun _ _ => abs_nonneg _)).mpr d |>.trans ?_
  apply (sum_square _).trans
  apply le_of_eq
  congr 1
  rw [expand p Finset.univ (fun _ => Finset.mem_univ _)]
  simp only [sq_abs, u, sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.sum_mul, ← Finset.mul_sum, total, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul, ← sq]
  have hn : (Fintype.card Y : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  field_simp
  ring

private theorem exchange (f : K → S → ℝ) :
    average (fun k => average (f k)) = average (fun s => average (fun k => f k s)) := by
  simp only [average, ← Finset.sum_div]
  rw [Finset.sum_comm, div_right_comm]

private theorem average_mono {f g : K → ℝ} (h : ∀ k, f k ≤ g k) :
    average f ≤ average g :=
  div_le_div_of_nonneg_right (Finset.sum_le_sum fun k _ => h k) (Nat.cast_nonneg _)

private theorem average_scale (c : ℝ) (f : K → ℝ) :
    average (fun k => c * f k) = c * average f := by
  rw [average, average, ← Finset.mul_sum, mul_div_assoc]

variable [Nonempty K] [Nonempty S]

private theorem average_const (c : ℝ) : average (fun _ : K => c) = c := by
  simp [average, Fintype.card_ne_zero]

private theorem average_shift (f : K → ℝ) (c : ℝ) :
    average (fun k => f k - c) = average f - c := by
  rw [average, Finset.sum_sub_distrib, sub_div]
  exact congrArg (average f - ·) (average_const (K := K) c)

private theorem average_square (f : K → ℝ) :
    average f ^ 2 ≤ average (fun k => f k ^ 2) := by
  have hp : (0 : ℝ) < Fintype.card K := by positivity
  unfold average
  rw [div_pow]
  field_simp
  exact sum_square f

open scoped Classical in
private theorem collision (hash : K → S → Y)
    (coll : ∀ a b, a ≠ b → average (fun k => if hash k a = hash k b then (1 : ℝ) else 0) =
      1 / Fintype.card Y) :
    average (fun k =>
      let p := Game.uniform fun s => Game.pure (hash k s)
      p.mean (mass p)) ≤ 1 / Fintype.card Y + 1 / Fintype.card S := by
  have expandHash (k : K) :
      let p := Game.uniform fun s => Game.pure (hash k s)
      p.mean (mass p) = average (fun a => average (fun b =>
        if hash k b = hash k a then (1 : ℝ) else 0)) := by
    dsimp only
    rw [Game.mean_uniform]
    apply congrArg average
    funext a
    rw [Game.mean_pure]
    delta mass
    rw [Game.mean_uniform]
    apply congrArg average
    exact funext fun b => Game.mean_pure _ _
  rw [show (fun k => (Game.uniform fun s => Game.pure (hash k s)).mean
    (mass (Game.uniform fun s => Game.pure (hash k s)))) = _ from funext expandHash]
  rw [exchange, ← average_const (K := S) (1 / Fintype.card Y + 1 / Fintype.card S)]
  apply average_mono
  intro a
  rw [exchange]
  calc
    _ ≤ average (fun b => 1 / Fintype.card Y + if b = a then (1 : ℝ) else 0) := by
      apply average_mono
      intro b
      by_cases e : b = a
      · subst b
        simp only [ite_true, average_const]
        exact le_add_of_nonneg_left (by positivity)
      · rw [coll b a e, ite_eq_right e, add_zero]
    _ = _ := by
      rw [average, Finset.sum_add_distrib, add_div]
      simp [Fintype.card_ne_zero]

open scoped Classical in
private theorem leftover (hash : K → S → Y)
    (coll : ∀ a b, a ≠ b → average (fun k => if hash k a = hash k b then (1 : ℝ) else 0) =
      1 / Fintype.card Y) :
    average (fun k => deficit (Game.uniform fun s => Game.pure (hash k s))
      (Game.uniform Game.pure)) ≤ Real.sqrt ((Fintype.card Y : ℝ) / Fintype.card S) / 2 := by
  let p := fun k => Game.uniform fun s => Game.pure (hash k s)
  rw [le_div_iff₀' (by norm_num), ← average_scale]
  apply Real.le_sqrt_of_sq_le
  refine (average_square _).trans ((average_mono (fun k => deficit_square (p k))).trans ?_)
  rw [average_scale, average_shift]
  have centered := sub_le_iff_le_add'.mpr (collision hash coll)
  exact (mul_le_mul_of_nonneg_left centered (Nat.cast_nonneg (Fintype.card Y))).trans_eq
    (by rw [← mul_div_assoc, mul_one])

end
end Whiteout.LawHash
