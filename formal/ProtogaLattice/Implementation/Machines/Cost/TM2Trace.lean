import Mathlib.Computability.TuringMachine.Computable

/-!
# Compositional `StateTransition.EvalsToInTime` trace helpers for `FinTM2`

Adapted from `openai/ten-proofs` (`GapCVP.lean`, `TraceGolf` and `compact_machine_step_tac`,
Apache License 2.0) for Lean 4.36 and Mathlib's `Turing.FinTM2` / `StateTransition.EvalsToInTime`.
-/

namespace ProtogaLattice.Exec.IVC.TM2TraceGolf

open StateTransition (EvalsToInTime)

/-- Simplify a single `FinTM2` transition step with the caller's machine definitions. -/
macro "compact_machine_step_tac" "[" definitions:term,* "]" : tactic =>
  `(tactic|
    (simp [$[$definitions:term],*, Turing.haltList, Turing.FinTM2.step,
      Turing.TM2.step, Turing.TM2.stepAux] <;>
      try { congr 2; funext stack; fin_cases stack <;>
        simp [Function.update] } <;>
      try rfl))

/-- Zero-step trace from a state to itself. -/
def refl {α : Type*} {step : α → Option α} (source : α) :
    EvalsToInTime step source (some source) 0 where
  steps := 0
  evals_in_steps := rfl
  steps_le_m := Nat.le_refl 0

/-- Single-step trace for an explicit `FinTM2` transition. -/
def oneStep {α : Type*} {step : α → Option α} (source target : α)
    (transition : step source = some target) :
    EvalsToInTime step source (some target) 1 where
  steps := 1
  evals_in_steps := transition
  steps_le_m := Nat.le_refl 1

/-- Relax the transition budget of an existing trace. -/
def rebound {α : Type*} {step : α → Option α}
    {source : α} {target : Option α} {oldBudget newBudget : ℕ}
    (trace : EvalsToInTime step source target oldBudget)
    (budget : oldBudget ≤ newBudget) :
    EvalsToInTime step source target newBudget where
  steps := trace.steps
  evals_in_steps := trace.evals_in_steps
  steps_le_m := trace.steps_le_m.trans budget

/-- Package an exact `k`-step `flip bind step` iterate into `EvalsToInTime`. -/
def fromIterate {α : Type*} {step : α → Option α}
    {source : α} {target : Option α} {k budget : ℕ}
    (run : (flip bind step)^[k] (some source) = target)
    (le : k ≤ budget) :
    EvalsToInTime step source target budget where
  steps := k
  evals_in_steps := run
  steps_le_m := le

/-- Chain two `EvalsToInTime` traces, adding their step budgets. -/
def trans {α : Type*} {step : α → Option α}
    {a b : α} {c : Option α} {m n : ℕ}
    (first : EvalsToInTime step a (some b) m)
    (second : EvalsToInTime step b c n) :
    EvalsToInTime step a c (m + n) where
  steps := first.steps + second.steps
  evals_in_steps := by
    rw [Nat.add_comm, Function.iterate_add_apply, first.evals_in_steps, second.evals_in_steps]
  steps_le_m := Nat.add_le_add first.steps_le_m second.steps_le_m

theorem rebound_steps {α : Type*} {step : α → Option α}
    {source : α} {target : Option α} {oldBudget newBudget : ℕ}
    (trace : EvalsToInTime step source target oldBudget) (budget : oldBudget ≤ newBudget) :
    (rebound trace budget).steps = trace.steps := rfl

theorem trans_steps {α : Type*} {step : α → Option α}
    {a b : α} {c : Option α} {m n : ℕ}
    (first : EvalsToInTime step a (some b) m) (second : EvalsToInTime step b c n) :
    (trans first second).steps = first.steps + second.steps := rfl

end ProtogaLattice.Exec.IVC.TM2TraceGolf
