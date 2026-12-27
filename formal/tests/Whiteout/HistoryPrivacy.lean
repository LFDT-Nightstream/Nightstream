import tests.Whiteout.RunPrivacy

/-! # Composition of privacy across commands and observed retries -/

namespace Whiteout.Privacy
open Retry
noncomputable section

variable {α β : Type} {ε δ : ℝ}

theorem Close.refl (a : Game α) : Close a a 0 := by
  intro f _
  simp

def Game.map (g : Game α) (f : α → β) := g.bind (fun x => Game.pure (f x))

theorem Close.map {a b : Game α} (h : Close a b ε) (f : α → β) :
    Close (a.map f) (b.map f) ε := by
  intro test ht
  simp only [Game.map, Game.mean_bind, Game.mean_pure]
  exact h _ (fun x => ht (f x))

abbrev Observations (α : Type) := List (Attempt α)

def record (a : Attempt α) (rest : Game (Observations α)) : Game (Observations α) :=
  match a with
  | .retryable => rest.map (.retryable :: ·)
  | .fatal => .pure [.fatal]
  | .success x => .pure [.success x]

def reached (trial : Game (Attempt α)) (rest : Game (Observations α)) :=
  trial.bind (fun a => record a rest)

def observed (trial : Game (Attempt α)) : Game (Observations α) :=
  reached trial (reached trial (reached trial (.pure [])))

def traceResult (trace : Observations α) : Option α :=
  trace.foldr Attempt.result none

theorem observed_result (trial : Game (Attempt α)) (f : Option α → ℝ) :
    (observed trial).mean (fun trace => f (traceResult trace)) = (wrapper trial).mean f := by
  have aux (rest : Game (Observations α)) (tail : Game (Option α))
      (h : rest.mean (fun trace => f (traceResult trace)) = tail.mean f) :
      (reached trial rest).mean (fun trace => f (traceResult trace)) =
      (step trial tail).mean f := by
    rw [reached, step, Game.mean_bind, Game.mean_bind]
    apply congrArg trial.mean
    funext a
    cases a with
    | fatal | success _ => simp [record, next, Game.mean_pure, traceResult, Attempt.result]
    | retryable =>
      simp only [record, next, Game.map, Game.mean_bind, Game.mean_pure]
      exact h
  exact aux _ _ (aux _ _ (aux _ _ (by simp [Game.mean_pure, traceResult])))

theorem Close.reached {a b : Game (Attempt α)} {rest tail : Game (Observations α)}
    (h : Close a b ε) (k : Close rest tail δ) :
    Close (reached a rest) (reached b tail) (a.mean again * δ + ε) := by
  have eq : a.mean again * δ = a.mean (fun x => again x * δ) := by
    simp only [Game.mean, Finset.sum_mul, mul_assoc]
  rw [eq]
  apply h.bind
  intro x
  cases x with
  | fatal | success _ => intro f _; simp [record, again]
  | retryable =>
    simp only [record, again, one_mul]
    exact k.map _

def reachFactor (trial : Game (Attempt α)) := 1 + trial.mean again + (trial.mean again)^2

theorem Close.observed {a b : Game (Attempt α)} (h : Close a b ε) :
    Close (observed a) (observed b) (reachFactor a * ε) := by
  have three := h.reached (h.reached (h.reached (Close.refl (.pure []))))
  rw [show reachFactor a * ε =
    a.mean again * (a.mean again * (a.mean again * 0 + ε) + ε) + ε by
      unfold reachFactor
      ring]
  exact three

variable {State Command Setup Public : Type}

abbrev History (State Command α : Type) := List (Command × Observations α × State)
abbrev Policy (State Command : Type) := State → Command

def chain (trial : State → Command → Game (Attempt α))
    (advance : State → Command → Observations α → State)
    (plan : List (Policy State Command)) : State → Game (History State Command α) :=
  plan.foldr (fun choose tail state =>
    let cmd := choose state
    (observed (trial state cmd)).bind fun seen =>
      let nextState := advance state cmd seen
      (tail nextState).map ((cmd, seen, nextState) :: ·)) (fun _ => .pure [])

def chainError (trial : State → Command → Game (Attempt α))
    (advance : State → Command → Observations α → State) (err : State → Command → ℝ)
    (plan : List (Policy State Command)) : State → ℝ :=
  plan.foldr (fun choose tail state =>
    let cmd := choose state
    let t := trial state cmd
    (observed t).mean (fun seen => tail (advance state cmd seen)) +
      reachFactor t * err state cmd) (fun _ => 0)

theorem chain_simulation {real sim : State → Command → Game (Attempt α)}
    {err : State → Command → ℝ}
    (perCall : ∀ s c, Close (real s c) (sim s c) (err s c))
    (advance : State → Command → Observations α → State)
    (plan : List (Policy State Command)) (state : State) :
    Close (chain real advance plan state) (chain sim advance plan state)
      (chainError real advance err plan state) := by
  induction plan generalizing state with
  | nil => exact Close.refl _
  | cons choose plan ih =>
    simp only [chain, chainError, List.foldr_cons]
    apply (perCall state (choose state)).observed.bind
    intro seen
    exact (ih (advance state (choose state) seen)).map _

def creates (setup : Game Setup) (publish : Setup → Public)
    (start : Public → State) (trial : Setup → State → Command → Game (Attempt α))
    (advance : State → Command → Observations α → State) (plan : List (Policy State Command)) :
    Game (Public × History State Command α) :=
  setup.bind fun seed =>
    (chain (trial seed) advance plan (start (publish seed))).map (publish seed, ·)

theorem shared_setup_simulation (setup : Game Setup) (publish : Setup → Public)
    (start : Public → State) (real : Setup → State → Command → Game (Attempt α))
    (sim : Public → State → Command → Game (Attempt α))
    (advance : State → Command → Observations α → State) (plan : List (Policy State Command))
    (err : Setup → State → Command → ℝ)
    (perCall : ∀ seed s c, Close (real seed s c) (sim (publish seed) s c) (err seed s c))
    (actual : Game (Public × History State Command α))
    (shared : Close actual (creates setup publish start real advance plan) δ) :
    Close actual (creates setup publish start (sim ∘ publish) advance plan)
      (δ + setup.mean (fun seed =>
        chainError (real seed) advance (err seed) plan (start (publish seed)))) := by
  apply shared.trans
  rw [← add_zero (setup.mean _)]
  exact (Close.refl setup).bind (fun seed =>
    (chain_simulation (perCall seed) advance plan (start (publish seed))).map _)

theorem chainError_le (real : State → Command → Game (Attempt α))
    (advance : State → Command → Observations α → State) (err : State → Command → ℝ)
    (bound : ∀ s c, reachFactor (real s c) * err s c ≤ ε)
    (plan : List (Policy State Command)) (state : State) :
    chainError real advance err plan state ≤ plan.length * ε := by
  induction plan generalizing state with
  | nil => simp [chainError]
  | cons choose plan ih =>
    let t := real state (choose state)
    have tail : (observed t).mean (fun seen =>
        chainError real advance err plan (advance state (choose state) seen)) ≤ plan.length * ε :=
      ((observed t).mono (h := fun _ => (plan.length : ℝ) * ε) (fun _ => ih _)).trans
        ((observed t).mean_const _).le
    rw [List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    exact add_le_add tail (bound state (choose state))

theorem ordered_creates (setup : Game Setup) (publish : Setup → Public)
    (start : Public → State) (real : Setup → State → Command → Game (Attempt α))
    (sim : Public → State → Command → Game (Attempt α))
    (advance : State → Command → Observations α → State) (plan : List (Policy State Command))
    (err : Setup → State → Command → ℝ) (budget : Setup → ℝ)
    (perCall : ∀ seed s c, Close (real seed s c) (sim (publish seed) s c) (err seed s c))
    (cap : ∀ seed s c, err seed s c ≤ budget seed)
    (actual : Game (Public × History State Command α))
    (shared : Close actual (creates setup publish start real advance plan) δ) :
    Close actual (creates setup publish start (sim ∘ publish) advance plan)
      (δ + plan.length * (3 * setup.mean budget)) := by
  have perSeed (seed : Setup) (s : State) (c : Command) :
      reachFactor (real seed s c) * err seed s c ≤ 3 * budget seed := by
    have cost : 0 ≤ err seed s c := (abs_nonneg _).trans
      (perCall seed s c _ (fun _ => ⟨le_refl 0, zero_le_one⟩))
    have retry := (real seed s c).range (f := again)
      (by intro x; cases x <;> simp [again])
    refine mul_le_mul ?_ (cap seed s c) cost (by norm_num)
    unfold reachFactor
    nlinarith [retry.1, retry.2]
  intro f hf
  refine ((shared_setup_simulation setup publish start real sim advance plan err
    perCall actual shared) f hf).trans (add_le_add le_rfl ?_)
  have mean : setup.mean (fun seed => (plan.length : ℝ) * (3 * budget seed)) =
      plan.length * (3 * setup.mean budget) := by
    simp only [Game.mean, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro _ _
    ring
  rw [← mean]
  apply setup.mono
  intro seed
  exact chainError_le _ _ _ (perSeed seed) _ _

theorem adaptive_creates {K : Type} [Field K] [Fintype K]
    (setup : Game Setup) (publish : Setup → Public) (start : Public → State)
    (clear : Setup → State → Command → Slots K → Slots K)
    (causal : ∀ seed s c, Causal (clear seed s c))
    (real : Setup → State → Command → Slots K → Game (Attempt α))
    (sim : Public → State → Command → Slots K → Game (Attempt α))
    (advance : State → Command → Observations α → State) (plan : List (Policy State Command))
    (err : Setup → State → Command → Slots K → ℝ) (budget : Setup → ℝ)
    (residual : ∀ seed s c p, Close (real seed s c p)
      (sim (publish seed) s c (masked (causal seed s c) p)) (err seed s c p))
    (cap : ∀ seed s c, average (err seed s c) ≤ budget seed)
    (actual : Game (Public × History State Command α))
    (shared : Close actual (creates setup publish start
      (fun seed s c => Game.uniform (real seed s c)) advance plan) δ) :
    Close actual (creates setup publish start
      (fun seed s c => Game.uniform (sim (publish seed) s c)) advance plan)
      (δ + plan.length * (3 * setup.mean budget)) :=
  ordered_creates setup publish start (fun seed s c => Game.uniform (real seed s c))
    (fun pub s c => Game.uniform (sim pub s c)) advance plan
    (fun seed s c => average (err seed s c)) budget
    (fun seed s c => adaptive_simulation (causal seed s c) _ _ _ (residual seed s c))
    cap actual shared

end
end Whiteout.Privacy
