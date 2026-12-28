import tests.Whiteout.Privacy

/-! # Simulation across successive protocol steps -/

namespace Whiteout.Privacy
open Retry
noncomputable section

variable {α : Type} {ε δ : ℝ}

def Game.pure (x : α) : Game α where
  tape := Unit
  coins := ⟨fun _ => 1, fun _ => zero_le_one, by simp⟩
  out := fun _ => x

theorem Game.mean_pure (x : α) (f : α → ℝ) : (Game.pure x).mean f = f x := by
  change (∑ _ : Unit, (1 : ℝ) * f x) = f x
  simp

def next (a : Attempt α) (rest : Game (Option α)) : Game (Option α) :=
  match a with
  | .fatal => .pure none
  | .retryable => rest
  | .success x => .pure (some x)

def step (trial : Game (Attempt α)) (rest : Game (Option α)) : Game (Option α) :=
  trial.bind (fun a => next a rest)

def wrapper (trial : Game (Attempt α)) : Game (Option α) :=
  step trial (step trial (step trial (.pure none)))

theorem wrapper_run (trial : Game (Attempt α)) (f : Option α → ℝ) :
    (wrapper trial).mean f =
      trial.mean (fun a => trial.mean (fun b => trial.mean (fun c =>
        f (Attempts.run ⟨a,b,c⟩)))) := by
  unfold wrapper step
  rw [Game.mean_bind]
  apply congrArg trial.mean
  funext a
  cases a with
  | fatal | success _ =>
    simp only [next, Game.mean_pure, Attempts.run, Attempt.result, Game.mean_const]
  | retryable =>
    rw [next, Game.mean_bind]
    apply congrArg trial.mean
    funext b
    cases b with
    | fatal | success _ =>
      simp only [next, Game.mean_pure, Attempts.run, Attempt.result, Game.mean_const]
    | retryable =>
      rw [next, Game.mean_bind]
      apply congrArg trial.mean
      funext c
      cases c <;> simp only [next, Game.mean_pure, Attempts.run, Attempt.result]

def again : Attempt α → ℝ
  | .retryable => 1
  | _ => 0

theorem Close.step {trial sim : Game (Attempt α)} {rest tail : Game (Option α)}
    (h : Close trial sim ε) (k : Close rest tail δ) :
    Close (step trial rest) (step sim tail) (trial.mean again * δ + ε) := by
  have eq : trial.mean again * δ = trial.mean (fun a => again a * δ) := by
    simp only [Game.mean, Finset.sum_mul, mul_assoc]
  rw [eq]
  apply h.bind
  intro a
  cases a with
  | fatal | success _ => intro f _; simp [next, again]
  | retryable => simpa [next, again] using k

theorem Close.wrapper {trial sim : Game (Attempt α)} (h : Close trial sim ε) :
    Close (wrapper trial) (wrapper sim) ((1 + trial.mean again + (trial.mean again)^2) * ε) := by
  have empty : Close (Game.pure (none : Option α)) (Game.pure none) 0 := by
    intro f _
    simp
  have three := h.step (h.step (h.step empty))
  rw [show (1 + trial.mean again + trial.mean again ^ 2) * ε =
    trial.mean again * (trial.mean again * (trial.mean again * 0 + ε) + ε) + ε by ring]
  exact three

def success (g : Game (Option α)) : ℝ := g.mean (fun x => x.elim 0 (fun _ => 1))

def given (g : Game (Option α)) (f : α → ℝ) : ℝ :=
  g.mean (fun x => x.elim 0 f) / success g

theorem given_range {g : Game (Option α)} {f : α → ℝ} (pos : 0 < success g) (hf : Test f) :
    0 ≤ given g f ∧ given g f ≤ 1 := by
  constructor
  · apply div_nonneg _ pos.le
    refine (g.mean_const 0).ge.trans (g.mono ?_)
    rintro (_ | x)
    · exact le_rfl
    · exact (hf x).1
  · rw [given, div_le_iff₀ pos, one_mul]
    apply g.mono
    rintro (_ | x)
    · exact le_rfl
    · exact (hf x).2

theorem centered {g : Game (Option α)} (pos : 0 < success g) (f : α → ℝ) (c : ℝ) :
    g.mean (fun x => x.elim c f) = c + (given g f - c) * success g := by
  rw [sub_mul, given, div_mul_cancel₀ _ pos.ne']
  calc
    _ = g.mean (fun _ => c) + (g.mean (fun x => x.elim 0 f) - c * success g) := by
      simp only [success, Game.mean, Finset.mul_sum, ← Finset.sum_sub_distrib,
        ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro t _
      cases g.out t <;> simp [Option.elim]
      ring
    _ = _ := by rw [Game.mean_const]

theorem Close.condition {a b : Game (Option α)} (h : Close a b ε)
    (ha : 0 < success a) (hb : 0 < success b) (f : α → ℝ) (hf : Test f) :
    |given a f - given b f| ≤ ε / success a := by
  have test : Test (fun x : Option α => x.elim (given b f) f) := by
    rintro (_ | x)
    · exact given_range hb hf
    · exact hf x
  have gap := h _ test
  rw [centered ha, centered hb, sub_self, zero_mul, add_zero, add_sub_cancel_left, abs_mul,
    abs_of_pos ha] at gap
  exact (le_div_iff₀ ha).mpr gap

theorem simulated_proofs {K : Type} [Field K] [Fintype K]
    {clear : Slots K → Slots K} (causal : Causal clear)
    (real sim : Slots K → Game (Attempt α)) (err : Slots K → ℝ)
    (residual : ∀ p, Close (real p) (sim (masked causal p)) (err p))
    (actual : Game (Option α))
    (shared : Close actual (wrapper (Game.uniform real)) δ)
    (ha : 0 < success actual) (hb : 0 < success (wrapper (Game.uniform sim)))
    (f : α → ℝ) (hf : Test f) :
    |given actual f - given (wrapper (Game.uniform sim)) f| ≤
      (δ + (1 + (Game.uniform real).mean again + ((Game.uniform real).mean again)^2) *
        average err) / success actual :=
  (shared.trans (adaptive_simulation causal real sim err residual).wrapper).condition ha hb f hf

end
end Whiteout.Privacy
