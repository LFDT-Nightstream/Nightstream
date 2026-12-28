import tests.Whiteout.CoinWord

/-! # Coupled shift and acceptance cuts with an independent dummy word -/

namespace Whiteout.CoinGate
open Whiteout.Privacy
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.CoinWord `Whiteout.CoinWord
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure Gates (N : ℕ) where
  scale : ℕ
  minus : ℕ
  keep : ℕ
  dummy : ℕ
  pos : 0 < scale
  fits : dummy ≤ N

variable {N : ℕ} [NeZero N] {X : Type}

private def draw (g : Gates N) (a b r : X) : Game X :=
  Game.uniform fun z : Fin N => Game.uniform fun i : Fin N =>
    let u := i.val * g.scale / N
    Game.pure (if z.val < g.dummy ∧ u < g.keep then if u < g.minus then a else b else r)

private def mix (m k d a b r : ℝ) := r + d * (k * (b-r) + m * (a-b))

private theorem exact_word (g : Gates N) (a b r : X) (f : X → ℝ) :
    let m := cut N g.scale g.minus
    let k := cut N g.scale g.keep
    (draw g a b r).mean f =
      mix (fraction N (min m k)) (fraction N k) (fraction N g.dummy) (f a) (f b) (f r) := by
  let m := cut N g.scale g.minus
  let k := cut N g.scale g.keep
  have hk : k ≤ N := min_le_left _ _
  let gate := fun i : Fin N => if i.val < k then if i.val < m then f a else f b else f r
  have branch : average gate = f r + fraction N k * (f b-f r) +
      fraction N (min m k) * (f a-f b) := by
    have decomp (i : Fin N) : gate i =
        (if i.val < k then f b else f r) +
        (if i.val < min m k then f a-f b else 0) := by
      unfold gate
      split_ifs <;> first | omega | ring
    have h : average gate = average (fun i : Fin N => if i.val < k then f b else f r) +
        average (fun i : Fin N => if i.val < min m k then f a-f b else 0) := by
      simp only [average,decomp,Finset.sum_add_distrib,add_div]
    rw [h,cutMean hk,cutMean ((min_le_right _ _).trans hk),sub_zero,zero_add]
  rw [draw,Game.mean_uniform]
  have h : average (fun z : Fin N => (Game.uniform fun i : Fin N =>
      Game.pure (if z.val < g.dummy ∧ i.val * g.scale / N < g.keep then
        if i.val * g.scale / N < g.minus then a else b else r)).mean f) =
      average (fun z : Fin N => if z.val < g.dummy then average gate else f r) := by
    apply congrArg average
    funext z
    by_cases hz : z.val < g.dummy
    · rw [ite_eq_left hz,Game.mean_uniform]
      apply congrArg average
      funext i
      rw [Game.mean_pure]
      simp only [hz,true_and,scaled_lt g.pos,gate,k,m,apply_ite f]
    · rw [ite_eq_right hz,Game.mean_uniform]
      have c : average (fun _ : Fin N => f r) = f r := by
        simpa using cutMean (N := N) (k := 0) (Nat.zero_le N) (f r) (f r)
      refine Eq.trans ?_ c
      apply congrArg average
      funext i
      rw [Game.mean_pure,ite_eq_right (fun h => hz h.1)]
  dsimp only
  rw [h,cutMean g.fits,branch]
  unfold mix
  dsimp only [m,k]
  ring

private theorem unit_gap {a b : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1) :
    |a - b| ≤ 1 := abs_sub_le_iff.mpr ⟨by linarith,by linarith⟩

private theorem perturb {m k d u v w a b r : ℝ}
    (hm : 0 ≤ m) (hk : m ≤ k) (hk1 : k ≤ 1) (hw : 0 ≤ w ∧ w ≤ 1)
    (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1) (hr : 0 ≤ r ∧ r ≤ 1) :
    |mix u v w a b r - mix m k d a b r| ≤ |u-m| + |v-k| + |w-d| := by
  let t := k * (b-r) + m * (a-b)
  have ht : |t| ≤ 1 := by
    have e : t = m * (a-r) + (k-m)*(b-r) := by unfold t; ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul,abs_of_nonneg hm,abs_of_nonneg (sub_nonneg.mpr hk)]
    exact (add_le_add (mul_le_of_le_one_right hm (unit_gap ha hr))
      (mul_le_of_le_one_right (sub_nonneg.mpr hk) (unit_gap hb hr))).trans (by linarith)
  have e : mix u v w a b r - mix m k d a b r =
      w * ((u-m)*(a-b) + (v-k)*(b-r)) + (w-d)*t := by unfold mix t; ring
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul,abs_of_nonneg hw.1]
    refine (mul_le_of_le_one_left (abs_nonneg _) hw.2).trans ((abs_add_le _ _).trans ?_)
    rw [abs_mul,abs_mul]
    exact add_le_add (mul_le_of_le_one_right (abs_nonneg _) (unit_gap ha hb))
      (mul_le_of_le_one_right (abs_nonneg _) (unit_gap hb hr))
  · rw [abs_mul]
    exact mul_le_of_le_one_right (abs_nonneg _) ht

end
end Whiteout.CoinGate
