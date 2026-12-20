import W24Report

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators

noncomputable section

variable {Aux : Type}

abbrev Attempt (Aux : Type) := (S : SetupVector) → Aux → Option (Break S)

def finder (tryBreak : Attempt Aux) : Setup.Finder views.get (2 ^ 20) Aux :=
  fun S a => (tryBreak S a).bind (report S)

theorem finder_iff (tryBreak : Attempt Aux) (S : SetupVector) (a : Aux) :
    (finder tryBreak S a).isSome ↔ ∃ z, tryBreak S a = some z ∧ Held S z := by
  unfold finder
  cases tryBreak S a with
  | none => simp
  | some z => simp [report_iff]

abbrev Challenge (i : Index) :=
  Matrix (Fin (views.get i).rows) (Fin (views.get i).cols) (Rq (views.get i).degree)

def solve (tryBreak : Attempt Aux) (i : Index) (M : Challenge i) (coins : SetupVector × Aux) :
    Option ((views.get i).Kernel M) :=
  Setup.embedded fits (finder tryBreak) i M coins

variable [Fintype Aux]

def advantage (tryBreak : Attempt Aux) (i : Index) : ℝ :=
  𝔼 M : Challenge i, 𝔼 coins : SetupVector × Aux,
    if (solve tryBreak i M coins).isSome then (1 : ℝ) else 0

attribute [local instance low] Classical.propDecidable

/-- Akita Lemma 10.20 (i). Setup and auxiliary data are sampled independently and
uniformly. Each solver runs the same attempt with its challenge embedded once. -/
theorem shared_setup_eq (tryBreak : Attempt Aux) :
    (𝔼 S : SetupVector, 𝔼 a : Aux,
      if ∃ z, tryBreak S a = some z ∧ Held S z then (1 : ℝ) else 0) =
      ∑ i : Index, advantage tryBreak i := by
  rw [← show (𝔼 S : SetupVector, 𝔼 a : Aux,
      if (finder tryBreak S a).isSome then (1 : ℝ) else 0) =
        ∑ i : Index, advantage tryBreak i from Setup.shared_setup_eq fits (finder tryBreak)]
  exact Finset.expect_congr rfl fun S _ => Finset.expect_congr rfl fun a _ =>
    if_congr (finder_iff tryBreak S a).symm rfl rfl

/-- A finite computation with explicit suspended transitions. Each step counts one
transition. Applying this model to a concrete implementation requires costing those
transitions and the embedding and output operations. -/
inductive Steps (α : Type)
  | done (value : α)
  | step (next : Unit → Steps α)

namespace Steps
variable {α : Type}

def cost : Steps α → ℕ
  | .done _ => 0
  | .step next => (next ()).cost + 1

def result : Steps α → α
  | .done value => value
  | .step next => (next ()).result

def map {β : Type} (f : α → β) : Steps α → Steps β
  | .done value => .done (f value)
  | .step next => .step (fun u => map f (next u))

theorem map_result {β : Type} (f : α → β) (work : Steps α) :
    (work.map f).result = f work.result := by
  induction work with
  | done => rfl
  | step _ ih => exact ih ()

theorem map_cost {β : Type} (f : α → β) (work : Steps α) :
    (work.map f).cost = work.cost := by
  induction work with
  | done => rfl
  | step _ ih => exact congrArg (· + 1) (ih ())

def cut : ℕ → Steps α → Steps (Option α)
  | _, .done value => .done (some value)
  | 0, .step _ => .done none
  | t + 1, .step next => .step (fun u => cut t (next u))

theorem cut_cost (t : ℕ) (work : Steps α) :
    (work.cut t).cost = min t work.cost := by
  induction work generalizing t with
  | done value => simp [cut, cost]
  | step next ih =>
    cases t with
    | zero => simp [cut, cost]
    | succ t =>
      change ((next ()).cut t).cost + 1 = min (t + 1) ((next ()).cost + 1)
      rw [ih]
      omega

def runFor (t : ℕ) (work : Steps α) := (work.cut t).result

theorem runFor_eq (t : ℕ) (work : Steps α) :
    work.runFor t = if work.cost ≤ t then some work.result else none := by
  unfold runFor
  induction work generalizing t with
  | done value => simp [cut, cost, result]
  | step next ih =>
    cases t with
    | zero => simp [cut, cost, result]
    | succ t => simp [cut, cost, result, ih]

end Steps

abbrev Computation (Aux : Type) := (S : SetupVector) → Aux → Steps (Option (Break S))

def stopped (run : Computation Aux) (t : ℕ) : Attempt Aux :=
  fun S a => ((run S a).runFor t).join

/-- Run the capped computation on a single embedded challenge. Only transitions
in the computation are counted. Reordering and selecting the output are separate. -/
def solverRun (run : Computation Aux) (t : ℕ) (i : Index)
    (M : Challenge i) (coins : SetupVector × Aux) : Steps (Option ((views.get i).Kernel M)) :=
  let s := Setup.embed (views.get i) M coins.1
  ((run s coins.2).cut t).map fun result =>
    (result.join.bind (report s)).bind fun out =>
      if named : out.1 = i then
        some (cast (by unfold Solution s; rw [named, Setup.view_embed (fits i)]) out.2)
      else none

omit [Fintype Aux] in
theorem solverRun_spec (run : Computation Aux) (t : ℕ) (i : Index)
    (M : Challenge i) (coins : SetupVector × Aux) :
    (solverRun run t i M coins).result = solve (stopped run t) i M coins ∧
    (solverRun run t i M coins).cost ≤ t := by
  unfold solverRun
  constructor
  · rw [Steps.map_result]
    unfold solve Setup.embedded finder stopped Steps.runFor
    congr 1
    funext out
    split <;> rfl
  · rw [Steps.map_cost, Steps.cut_cost]
    exact min_le_left _ _

def expectedSteps (run : Computation Aux) : ℝ :=
  𝔼 S : SetupVector, 𝔼 a : Aux, ((run S a).cost : ℝ)

theorem embedded_steps (run : Computation Aux) (i : Index) :
    (𝔼 M : Challenge i, 𝔼 coins : SetupVector × Aux,
      ((run (Setup.embed (views.get i) M coins.1) coins.2).cost : ℝ)) = expectedSteps run := by
  unfold expectedSteps
  rw [Setup.expect_embed (fits i) fun S => 𝔼 a : Aux, ((run S a).cost : ℝ)]
  refine Finset.expect_congr rfl fun M _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]

/-- Akita Lemma 10.20 (ii). Stop the common computation before selecting the MSIS
solver. The single tail term counts suspended transitions, excluding the separate
deterministic cost of embedding and reporting. -/
theorem timeout (run : Computation Aux) {t : ℕ} (positive : 0 < t) :
    (𝔼 S : SetupVector, 𝔼 a : Aux,
      if ∃ z, (run S a).result = some z ∧ Held S z then (1 : ℝ) else 0) ≤
      expectedSteps run / t + ∑ i : Index, advantage (stopped run t) i := by
  rw [← shared_setup_eq]
  unfold expectedSteps
  simp only [Finset.expect_div, ← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun S _ => Finset.expect_le_expect fun a _ => ?_
  unfold stopped
  rw [Steps.runFor_eq]
  by_cases late : (run S a).cost ≤ t
  · rw [ite_eq_left late, Option.join_some]
    exact le_add_of_nonneg_left (by positivity)
  · rw [ite_eq_right late]
    have lower : (1 : ℝ) ≤ (run S a).cost / (t : ℝ) := by
      rw [le_div_iff₀ (by positivity), one_mul]
      exact_mod_cast (Nat.le_of_lt (Nat.lt_of_not_le late))
    exact le_trans (by split <;> norm_num : (if ∃ z, (run S a).result = some z ∧ Held S z
        then (1 : ℝ) else 0) ≤ 1)
      (lower.trans (le_add_of_nonneg_right (by split <;> norm_num)))

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.finder_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.shared_setup_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.embedded_steps
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.solverRun_spec
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.timeout

end
end ProtogaLattice.Akita.Fresh24.W24
