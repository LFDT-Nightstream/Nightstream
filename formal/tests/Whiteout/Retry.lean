import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

namespace Whiteout.Retry

variable {α Ω : Type}

inductive Attempt (α : Type) where
  | fatal
  | retryable
  | success (proof : α)

/-- An early error (including missing setup or randomness) gives no finish result.
The Boolean on a finish error is the adapter's rerunnable flag. -/
def Attempt.ofFinish : Option (Except Bool α) → Attempt α
  | none | some (.error false) => .fatal
  | some (.error true) => .retryable
  | some (.ok p) => .success p

structure Attempts (α : Type) where
  first : Attempt α
  second : Attempt α
  third : Attempt α

def Attempt.result (a : Attempt α) (onRetry : Option α) : Option α :=
  match a with
  | .fatal => none
  | .retryable => onRetry
  | .success p => some p

/-- The three attempts of PrivateW::prove_fresh_only, after its input checks.
The final retryable error ends the call. Unreached results are arbitrary. -/
def Attempts.run (a : Attempts α) : Option α :=
  a.first.result (a.second.result (a.third.result none))

def Attempts.reachSecond (a : Attempts α) : Prop := a.first = .retryable

def Attempts.reachThird (a : Attempts α) : Prop :=
  a.reachSecond ∧ a.second = .retryable

def Attempts.Checked (a : Attempts α) (accept : α → Prop) : Prop :=
  (∀ p, a.first = .success p → accept p) ∧
  (a.reachSecond → ∀ p, a.second = .success p → accept p) ∧
  (a.reachThird → ∀ p, a.third = .success p → accept p)

theorem returned_accepted {a : Attempts α} {accept : α → Prop}
    (checked : a.Checked accept) {p : α} (returned : a.run = some p) : accept p := by
  unfold Attempts.run at returned
  cases h₁ : a.first with
  | fatal => simp [h₁, Attempt.result] at returned
  | success q =>
    simp [h₁, Attempt.result] at returned
    exact returned ▸ checked.1 q h₁
  | retryable =>
    cases h₂ : a.second with
    | fatal => simp [h₁, h₂, Attempt.result] at returned
    | success q =>
      simp [h₁, h₂, Attempt.result] at returned
      exact returned ▸ checked.2.1 h₁ q h₂
    | retryable =>
      cases h₃ : a.third with
      | fatal | retryable => simp [h₁, h₂, h₃, Attempt.result] at returned
      | success q =>
        simp [h₁, h₂, h₃, Attempt.result] at returned
        exact returned ▸ checked.2.2 ⟨h₁, h₂⟩ q h₃

variable [Fintype Ω]

structure Law (Ω : Type) [Fintype Ω] where
  weight : Ω → ℝ
  nonneg : ∀ ω, 0 ≤ weight ω
  total : ∑ ω, weight ω = 1

open scoped Classical in
private noncomputable def eventWeight (event : Prop) (w : ℝ) : ℝ :=
  if event then w else 0

noncomputable def Law.prob (μ : Law Ω) (event : Ω → Prop) : ℝ :=
  ∑ ω, eventWeight (event ω) (μ.weight ω)

/-- Conditional bounds in multiplied form, including zero-probability prefixes. -/
structure AtReach (μ : Law Ω) (reached : Ω → Prop) (attempt : Ω → Attempt α)
    (δ ε : ℝ) : Prop where
  fatal : μ.prob (fun ω => reached ω ∧ attempt ω = .fatal) ≤ δ * μ.prob reached
  retry : μ.prob (fun ω => reached ω ∧ attempt ω = .retryable) ≤ ε * μ.prob reached

structure Bounds (μ : Law Ω) (a : Ω → Attempts α) (δ ε : ℝ) : Prop where
  first : AtReach μ (fun _ => True) (fun ω => (a ω).first) δ ε
  second : AtReach μ (fun ω => (a ω).reachSecond) (fun ω => (a ω).second) δ ε
  third : AtReach μ (fun ω => (a ω).reachThird) (fun ω => (a ω).third) δ ε

theorem failure_partition (μ : Law Ω) (a : Ω → Attempts α) :
    μ.prob (fun ω => (a ω).run = none) =
      μ.prob (fun ω => (a ω).first = .fatal) +
      μ.prob (fun ω => (a ω).reachSecond ∧ (a ω).second = .fatal) +
      μ.prob (fun ω => (a ω).reachThird ∧ (a ω).third = .fatal) +
      μ.prob (fun ω => (a ω).reachThird ∧ (a ω).third = .retryable) := by
  classical
  unfold Law.prob
  simp only [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro ω _
  cases a ω with
  | mk x y z =>
    cases x <;> cases y <;> cases z <;>
      simp [Attempts.run, Attempts.reachThird, Attempts.reachSecond, Attempt.result, eventWeight]

theorem failure_probability_le {μ : Law Ω} {a : Ω → Attempts α} {δ ε : ℝ}
    (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (bounds : Bounds μ a δ ε) :
    μ.prob (fun ω => (a ω).run = none) ≤ δ * (1 + ε + ε^2) + ε^3 := by
  have full : μ.prob (fun _ => True) = 1 := by simp [Law.prob, eventWeight, μ.total]
  have firstFatal : μ.prob (fun ω => (a ω).first = .fatal) ≤ δ := by
    simpa only [full, true_and, mul_one] using bounds.first.fatal
  have second : μ.prob (fun ω => (a ω).reachSecond) ≤ ε := by
    simpa only [full, true_and, mul_one, Attempts.reachSecond] using bounds.first.retry
  have third : μ.prob (fun ω => (a ω).reachThird) ≤ ε^2 := by
    rw [pow_two]
    exact bounds.second.retry.trans (mul_le_mul_of_nonneg_left second hε)
  rw [failure_partition]
  calc
    _ ≤ δ + δ * ε + δ * ε^2 + ε * ε^2 :=
      add_le_add (add_le_add (add_le_add firstFatal
        (bounds.second.fatal.trans (mul_le_mul_of_nonneg_left second hδ)))
        (bounds.third.fatal.trans (mul_le_mul_of_nonneg_left third hδ)))
        (bounds.third.retry.trans (mul_le_mul_of_nonneg_left third hε))
    _ = _ := by ring

theorem honest_failure_le {μ : Law Ω} {a : Ω → Attempts α} {δ ε : ℝ} {accept : α → Prop}
    (hδ : 0 ≤ δ) (hε : 0 ≤ ε) (bounds : Bounds μ a δ ε)
    (checked : ∀ ω, (a ω).Checked accept) :
    μ.prob (fun ω => ¬ ∃ p, (a ω).run = some p ∧ accept p) ≤ δ * (1 + ε + ε^2) + ε^3 := by
  have same : (fun ω => ¬ ∃ p, (a ω).run = some p ∧ accept p) =
      (fun ω => (a ω).run = none) := by
    funext ω
    cases h : (a ω).run with
    | none => simp
    | some p => simp [returned_accepted (checked ω) h]
  rw [same]
  exact failure_probability_le hδ hε bounds

end Whiteout.Retry
