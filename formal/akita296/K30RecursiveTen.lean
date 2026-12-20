import K30Recursive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Recursive

open Exec
open Stage (Plan Tool Allowed queryGap)
open Terminal (Family Parsing chance)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

variable (d : Deployment) {Msg Tape : Type} (parse : Parsing Msg) (p : Family d Msg Tape)
  [Finite Msg] [Fintype Tape]

def Projectable (allow : Allowed d Msg Tape) (ε : ℝ) : Prop :=
  ∀ x, Stage.Admitted allow x → ∀ c k, ∃ u : Tool d Msg Tape c, allow c u ∧
    chance d (queryGap d parse p x c k u) ≤ ε

theorem select (allow : Allowed d Msg Tape) (empty : ∀ c, allow c (fun _ _ _ _ => none))
    {ε : ℝ} (raw : Projectable d parse p allow ε) :
    ∃ x, Stage.Admitted allow x ∧ ∀ c k, chance d (queryGap d parse p x c k (x c k)) ≤ ε := by
  refine Stage.assemble allow (fun c => ⟨_, empty c⟩)
    (fun x c k u => chance d (queryGap d parse p x c k u) ≤ ε) ?_ raw
  intro x y c k u deep
  have same : queryGap d parse p x c k u = queryGap d parse p y c k u := by
    unfold queryGap
    rw [Stage.generate_congr d parse p x y c k deep]
  exact iff_of_eq (congrArg (fun event => chance d event ≤ ε) same)

def allowance : ℝ := (771 + (count d : ℝ)) / 2^20

theorem strict : allowance d ≤ 960 / 2^20 ∧ (960 : ℝ) / 2^20 < 1 / 2^10 := by
  have bound : (count d : ℝ) ≤ 189 := by exact_mod_cast limit d
  exact ⟨div_le_div_of_nonneg_right (by linarith) (by positivity), by norm_num⟩

variable [Nonempty Tape]

theorem budget (x : Plan d Msg Tape)
    (bounded : ∀ s z, (p s z).QueryBound queries)
    (akita : (∑ i, Terminal.advantage d parse p i) ≤ 1 / 2^12)
    (binding : chance d (kernel d parse p x) ≤ 1 / 2^13)
    (hash : chance d (collision d parse p x) ≤ 1 / 2^13)
    (closing : chance d (memory d parse p x) ≤ 1 / 2^13)
    (roots : chance d (root d parse p x) ≤ 1 / 2^13)
    (raw : ∀ c k, chance d (queryGap d parse p x c k (x c k)) ≤ 1 / 2^20) :
    chance d (forgery d parse p) ≤ chance d (failure d parse p x) ∧
      chance d (failure d parse p x) ≤ allowance d := by
  refine ⟨false_le d parse p x, (loss d parse p x bounded).trans ?_⟩
  refine (add_le_add (add_le_add le_rfl akita)
    (add_le_add hash (add_le_add closing
      (add_le_add binding (add_le_add roots (gap_le d parse p x raw)))))).trans ?_
  unfold allowance
  exact le_of_eq (by ring)

theorem ten (allow : Allowed d Msg Tape)
    (empty : ∀ c, allow c (fun _ _ _ _ => none))
    (bounded : ∀ s z, (p s z).QueryBound queries)
    (akita : (∑ i, Terminal.advantage d parse p i) ≤ 1 / 2^12)
    (raw : Projectable d parse p allow (1 / 2^20))
    (binding : ∀ x, Stage.Admitted allow x → chance d (kernel d parse p x) ≤ 1 / 2^13)
    (hash : ∀ x, Stage.Admitted allow x → chance d (collision d parse p x) ≤ 1 / 2^13)
    (closing : ∀ x, Stage.Admitted allow x → chance d (memory d parse p x) ≤ 1 / 2^13)
    (roots : ∀ x, Stage.Admitted allow x → chance d (root d parse p x) ≤ 1 / 2^13) :
    ∃ x, Stage.Admitted allow x ∧
      chance d (forgery d parse p) ≤ chance d (failure d parse p x) ∧
      chance d (failure d parse p x) ≤ allowance d ∧ allowance d < 1 / 2^10 := by
  obtain ⟨x, ok, each⟩ := select d parse p allow empty raw
  obtain ⟨compare, le⟩ := budget d parse p x bounded akita
    (binding x ok) (hash x ok) (closing x ok) (roots x ok) each
  exact ⟨x, ok, compare, le, lt_of_le_of_lt (strict d).1 (strict d).2⟩

end
end ProtogaLattice.Akita.K30.Recursive

#audit_axioms ProtogaLattice.Akita.K30.Recursive.select
#audit_axioms ProtogaLattice.Akita.K30.Recursive.strict
#audit_axioms ProtogaLattice.Akita.K30.Recursive.budget
#audit_axioms ProtogaLattice.Akita.K30.Recursive.ten
