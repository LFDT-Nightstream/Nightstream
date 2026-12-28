import tests.Whiteout.HistoryPrivacy

/-! # A Gaussian proposal through rejection, normalization and independent outputs -/

namespace Whiteout.CoinPayload
open Whiteout.Privacy Filter Topology
attribute [local instance] Game.finite
noncomputable section

variable {X Y : Type} (g : Game (Option X))

private abbrev Accepted := {t : g.tape // (g.out t).isSome}

private theorem sum_kept (f : X → ℝ) :
    (∑ t : Accepted g, g.coins.weight t.val * f ((g.out t.val).get t.property)) =
      g.mean (fun o => o.elim 0 f) := by
  let h := fun t : g.tape => g.coins.weight t * (g.out t).elim 0 f
  let s := Finset.univ.filter fun t => (g.out t).isSome
  have restrict := Finset.sum_subtype (F := inferInstanceAs (Fintype (Accepted g))) (p := fun t => (g.out t).isSome) s
    (by intro t; exact Finset.mem_filter.trans (and_iff_right (Finset.mem_univ _))) h
  have kept (x : Option X) (p : x.isSome) : f (x.get p) = x.elim 0 f := by
    cases x with
    | none => contradiction
    | some => rfl
  refine Eq.trans ?_ (restrict.symm.trans ?_)
  · apply Finset.sum_congr rfl
    intro t _
    exact congrArg (g.coins.weight t.val * ·) (kept _ t.property)
  · dsimp only [s]
    rw [Finset.sum_filter, Game.mean]
    apply Finset.sum_congr rfl
    intro t _
    dsimp only [h]
    cases g.out t <;> simp [Option.elim]

private def normalized (pos : 0 < success g) : Game X where
  tape := Accepted g
  coins := {
    weight := fun t => g.coins.weight t.val / success g
    nonneg := fun t => div_nonneg (g.coins.nonneg _) pos.le
    total := by
      have kept := sum_kept g (fun _ => 1)
      simp only [mul_one] at kept
      rw [← Finset.sum_div,kept]
      exact div_self pos.ne'
  }
  out := fun t => (g.out t.val).get t.property

private theorem normalized_mean (pos : 0 < success g) (f : X → ℝ) :
    (normalized g pos).mean f = given g f := by
  change (∑ t : Accepted g, g.coins.weight t.val / success g *
    f ((g.out t.val).get t.property)) = _
  simp only [div_mul_eq_mul_div, ← Finset.sum_div, sum_kept]
  rfl

private def retry : ℕ → Game (Option X) :=
  Nat.rec (motive := fun _ => Game (Option X)) (Game.pure none) fun _ rest =>
    g.bind fun o => o.elim rest (fun x => Game.pure (some x))

private theorem geometric (pos : 0 < success g) (m : ℕ) (f : Option X → ℝ) :
    (retry g m).mean f =
      given g (f ∘ some) + (f none - given g (f ∘ some)) * (1 - success g)^m := by
  induction m with
  | zero =>
    change (Game.pure none).mean f = _
    rw [Game.mean_pure,pow_zero,mul_one,add_sub_cancel]
  | succ m ih =>
    let prev := retry g m
    have recurrence : (retry g (m+1)).mean f = g.mean (fun o => o.elim (prev.mean f) (f ∘ some)) := by
      change (g.bind fun o => o.elim prev (fun x => Game.pure (some x))).mean f = _
      rw [Game.mean_bind]
      apply congrArg g.mean
      funext o
      cases o with
      | none => rfl
      | some => exact Game.mean_pure _ _
    rw [recurrence,centered pos]
    dsimp only [prev]
    rw [ih,pow_succ]
    ring

private theorem success_le : success g ≤ 1 := by
  exact (g.range (f := fun x => x.elim 0 (fun _ => 1))
    (by rintro (_ | x) <;> simp [Option.elim])).2

private theorem exhausted (pos : 0 < success g) (m : ℕ) :
    (retry g m).mean (fun x => x.elim 1 (fun _ => 0)) = (1 - success g)^m := by
  let f : Option X → ℝ := fun x => x.elim 1 (fun _ => 0)
  have eq : given g (f ∘ some) = 0 := by
    have zero : (fun x : Option X => x.elim 0 (f ∘ some)) = fun _ => (0 : ℝ) := by
      funext x
      cases x <;> rfl
    rw [given,zero,Game.mean_const,zero_div]
  rw [geometric g pos m f,eq]
  change 0 + (1 - 0) * (1 - success g)^m = _
  ring

private theorem limit (pos : 0 < success g) (f : Option X → ℝ) :
    Tendsto (fun m => (retry g m).mean f) atTop (𝓝 ((normalized g pos).mean (f ∘ some))) := by
  have pow := tendsto_pow_atTop_nhds_zero_of_lt_one
    (sub_nonneg.mpr (success_le g)) (sub_lt_self 1 pos)
  have tend := (pow.const_mul (f none - given g (f ∘ some))).const_add (given g (f ∘ some))
  rw [mul_zero,add_zero] at tend
  rw [normalized_mean]
  exact tend.congr (fun m => (geometric g pos m f).symm)

private theorem quarter_pos {a : Game (Option X)} (ha : 1/4 ≤ success a) : 0 < success a :=
  lt_of_lt_of_le (by norm_num) ha

private theorem tail (ha : 1/4 ≤ success g) (m : ℕ) :
    Close (retry g m) ((normalized g (quarter_pos ha)).map some) ((3/4 : ℝ)^m) := by
  intro f hf
  have hmap : ((normalized g (quarter_pos ha)).map some).mean f = given g (f ∘ some) := by
    rw [Game.map, Game.mean_bind, ← normalized_mean g (quarter_pos ha)]
    apply congrArg (normalized g (quarter_pos ha)).mean
    exact funext fun _ => Game.mean_pure _ _
  have hp := given_range (quarter_pos ha) (f := f ∘ some) (fun x => hf _)
  have gap : |f none - given g (f ∘ some)| ≤ 1 :=
    abs_sub_le_iff.mpr ⟨(sub_le_self _ hp.1).trans (hf none).2,
      (sub_le_self _ (hf none).1).trans hp.2⟩
  have lo := sub_nonneg.mpr (success_le g)
  rw [geometric g (quarter_pos ha),hmap,add_sub_cancel_left,abs_mul,
    abs_of_nonneg (pow_nonneg lo _)]
  exact (mul_le_of_le_one_left (pow_nonneg lo _) gap).trans
    (pow_le_pow_left₀ lo (by linarith) _)

variable {a b : Game (Option X)} {ε : ℝ}

private theorem conditioned (h : Close a b ε) (ha : 1/4 ≤ success a) (hb : 0 < success b) :
    Close (normalized a (quarter_pos ha)) (normalized b hb) (4 * ε) := by
  intro f hf
  rw [normalized_mean,normalized_mean]
  have nonneg : 0 ≤ ε := (abs_nonneg _).trans (h (fun _ => 0) (by intro; simp))
  refine (h.condition (quarter_pos ha) hb f hf).trans ?_
  rw [div_le_iff₀ (quarter_pos ha)]
  linarith [mul_le_mul_of_nonneg_left ha nonneg]

private def independent (d : Game X) : (n : ℕ) → Game (Fin n → X) :=
  Nat.rec (motive := fun n => Game (Fin n → X)) (Game.pure Fin.elim0)
    (fun _ tail => d.bind fun x => tail.map (Fin.cons (α := fun _ => X) x))

private theorem product_bound {p q : Game X} (h : Close p q ε) (n : ℕ) :
    Close (independent p n) (independent q n) (n * ε) := by
  induction n with
  | zero =>
    rw [Nat.cast_zero,zero_mul]
    exact Close.refl _
  | succ n ih =>
    have step := h.bind (e := fun _ => n * ε) (fun x => ih.map (Fin.cons (α := fun _ => X) x))
    rw [Game.mean_const] at step
    rw [Nat.cast_succ,add_mul,one_mul]
    exact step

private theorem payload (h : Close a b ε) (ha : 1/4 ≤ success a) (hb : 0 < success b)
    (n : ℕ) (post : (Fin n → X) → Y) :
    Close ((independent (normalized a (quarter_pos ha)) n).map post)
      ((independent (normalized b hb) n).map post) (n * (4 * ε)) :=
  (product_bound (conditioned h ha hb) n).map post

private theorem bounded_payload (h : Close a b ε) (ha : 1/4 ≤ success a) (hb : 0 < success b)
    (m n : ℕ) (post : (Fin n → Option X) → Y) :
    Close ((independent (retry a m) n).map post)
      ((independent ((normalized b hb).map some) n).map post)
      (n * ((3/4 : ℝ)^m + 4 * ε)) :=
  (product_bound ((tail a ha m).trans ((conditioned h ha hb).map some)) n).map post

end
end Whiteout.CoinPayload
