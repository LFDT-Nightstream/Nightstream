import tests.Whiteout.AdaptivePrivacy
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum

/-! # Statistical distance and finite simulation games -/

namespace Whiteout.Privacy
open Retry
noncomputable section

structure Game (α : Type) where
  tape : Type
  [finite : Fintype tape]
  coins : @Law tape finite
  out : tape → α

attribute [local instance] Game.finite

variable {α β : Type} {ε δ : ℝ}

def Test (f : α → ℝ) := ∀ x, 0 ≤ f x ∧ f x ≤ 1

def Game.mean (g : Game α) (f : α → ℝ) := ∑ t, g.coins.weight t * f (g.out t)

def Close (a b : Game α) (ε : ℝ) : Prop :=
  ∀ f, Test f → |a.mean f - b.mean f| ≤ ε

theorem Close.trans {a b c : Game α} (h : Close a b ε) (k : Close b c δ) :
    Close a c (ε + δ) := fun f hf =>
  (abs_sub_le _ (b.mean f) _).trans (add_le_add (h f hf) (k f hf))

theorem Game.mean_const (g : Game α) (c : ℝ) : g.mean (fun _ => c) = c := by
  rw [Game.mean, ← Finset.sum_mul, g.coins.total, one_mul]

theorem Game.mono (g : Game α) {f h : α → ℝ} (le : ∀ x, f x ≤ h x) :
    g.mean f ≤ g.mean h :=
  Finset.sum_le_sum (fun t _ => mul_le_mul_of_nonneg_left (le _) (g.coins.nonneg t))

theorem Game.range (g : Game α) {f : α → ℝ} (hf : Test f) :
    0 ≤ g.mean f ∧ g.mean f ≤ 1 := by
  constructor
  · exact (g.mean_const 0).ge.trans (g.mono fun x => (hf x).1)
  · exact (g.mono (h := fun _ => 1) fun x => (hf x).2).trans (g.mean_const 1).le

def Game.bind (g : Game α) (k : α → Game β) : Game β where
  tape := (t : g.tape) × (k (g.out t)).tape
  coins := {
    weight := fun t => g.coins.weight t.1 * (k (g.out t.1)).coins.weight t.2
    nonneg := fun t => mul_nonneg (g.coins.nonneg _) ((k (g.out t.1)).coins.nonneg _)
    total := by
      rw [Fintype.sum_sigma]
      refine Eq.trans ?_ g.coins.total
      refine Finset.sum_congr rfl fun t _ => ?_
      dsimp only
      rw [← Finset.mul_sum]
      exact (congrArg (g.coins.weight t * ·) (k (g.out t)).coins.total).trans (mul_one _)
  }
  out := fun t => (k (g.out t.1)).out t.2

theorem Game.mean_bind (g : Game α) (k : α → Game β) (f : β → ℝ) :
    (g.bind k).mean f = g.mean (fun x => (k x).mean f) := by
  unfold Game.mean
  change (∑ t : (t : g.tape) × (k (g.out t)).tape,
    g.coins.weight t.1 * (k (g.out t.1)).coins.weight t.2 * f ((k (g.out t.1)).out t.2)) = _
  rw [Fintype.sum_sigma]
  simp only [Finset.mul_sum, mul_assoc]

def Game.uniform [Fintype α] [Nonempty α] (k : α → Game β) : Game β :=
  Game.bind {
    tape := α
    coins := {
      weight := fun _ => 1 / Fintype.card α
      nonneg := fun _ => by positivity
      total := by simp [Fintype.card_ne_zero]
    }
    out := id } k

theorem Game.mean_uniform [Fintype α] [Nonempty α] (k : α → Game β) (f : β → ℝ) :
    (Game.uniform k).mean f = average (fun x => (k x).mean f) := by
  rw [Game.uniform, Game.mean_bind]
  simp only [Game.mean, average, id_eq, div_eq_inv_mul, mul_one, Finset.mul_sum]

theorem Game.mean_error (g : Game α) {f h e : α → ℝ} (le : ∀ x, |f x - h x| ≤ e x) :
    |g.mean f - g.mean h| ≤ g.mean e := by
  simp only [Game.mean, ← Finset.sum_sub_distrib, ← mul_sub]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun t _ => ?_)
  rw [abs_mul, abs_of_nonneg (g.coins.nonneg t)]
  exact mul_le_mul_of_nonneg_left (le _) (g.coins.nonneg t)

theorem Close.bind {a b : Game α} {k l : α → Game β} {e : α → ℝ}
    (h : Close a b ε) (step : ∀ x, Close (k x) (l x) (e x)) :
    Close (a.bind k) (b.bind l) (a.mean e + ε) := by
  intro f hf
  rw [Game.mean_bind, Game.mean_bind]
  exact (abs_sub_le _ (a.mean (fun x => (l x).mean f)) _).trans
    (add_le_add (a.mean_error fun x => step x f hf) (h _ fun x => (l x).range hf))

theorem adaptive_simulation {K : Type} [Field K] [Fintype K]
    {clear : Slots K → Slots K} (causal : Causal clear)
    (real sim : Slots K → Game α) (err : Slots K → ℝ)
    (residual : ∀ p, Close (real p) (sim (masked causal p)) (err p)) :
    Close (Game.uniform real) (Game.uniform sim) (average err) := by
  intro f hf
  rw [Game.mean_uniform, Game.mean_uniform, ← masked_uniform causal (fun w => (sim w).mean f)]
  unfold average
  rw [← sub_div, abs_div, abs_of_nonneg (Nat.cast_nonneg (Fintype.card (Slots K)) : (0 : ℝ) ≤ _), ← Finset.sum_sub_distrib]
  exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun p _ => residual p f hf)) (Nat.cast_nonneg _)

end
end Whiteout.Privacy
