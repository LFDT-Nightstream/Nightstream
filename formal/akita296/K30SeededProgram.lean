import K30Seeded

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Seeded

open Exec
open Terminal (Family Parsing)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

structure Programs (d : Deployment) (Msg Tape : Type) where
  Code : Fin 3 → Type
  idle : ∀ c, Code c
  eval : ∀ c, Code c → ∀ r, Stage.Tool (register d r) Msg Tape c

variable (d : Deployment) {Msg Tape : Type} (parse : Parsing Msg)
  (p : ∀ r, Family (register d r) Msg Tape) (P : Programs d Msg Tape)

abbrev Schedule := Stage.PlanBy d P.Code

def plans (schedule : Schedule d P) (r : Seed) : Stage.Plan (register d r) Msg Tape :=
  fun c k => P.eval c (schedule c k) r

variable [Finite Msg] [Fintype Tape]

noncomputable def candidateGap (schedule : Schedule d P) (c : Fin 3) (k : Fin (d.prior c))
    (u : P.Code c) : ℝ :=
  average d fun r =>
    Stage.queryGap (register d r) parse (p r) (plans d P schedule r) c k (P.eval c u r)

def Projectable (ε : ℝ) : Prop :=
  ∀ schedule c k, ∃ u, candidateGap d parse p P schedule c k u ≤ ε

theorem select {ε : ℝ} (raw : Projectable d parse p P ε) :
    ∃ schedule, ∀ c k, queryGap d parse p (plans d P schedule) c k ≤ ε := by
  refine Stage.assembleBy d P.Code P.idle
    (fun x c k u => candidateGap d parse p P x c k u ≤ ε) ?_ raw
  intro x y c k u deep
  have same : candidateGap d parse p P x c k u = candidateGap d parse p P y c k u := by
    apply congrArg (average d (Msg := Msg) (Tape := Tape))
    funext r
    have agree : Stage.Deep (plans d P x r) (plans d P y r) c k :=
      fun j hj => congrArg (fun v => P.eval c v r) (deep j hj)
    unfold Stage.queryGap
    rw [Stage.generate_congr (register d r) parse (p r) _ _ c k agree]
  rw [same]

variable [Nonempty Tape]

theorem program_ten (bounded : ∀ r s z, (p r s z).QueryBound queries)
    (akita : advantage d parse p ≤ 1 / 2^12)
    (raw : Projectable d parse p P (1 / 2^20))
    (binding : ∀ x, kernel d parse p (plans d P x) ≤ 1 / 2^13)
    (hash : ∀ x, collision d parse p (plans d P x) ≤ 1 / 2^13)
    (closing : ∀ x, memory d parse p (plans d P x) ≤ 1 / 2^13)
    (roots : ∀ x, root d parse p (plans d P x) ≤ 1 / 2^13) :
    ∃ x, forgery d parse p ≤ failure d parse p (plans d P x) ∧
      failure d parse p (plans d P x) ≤ Recursive.allowance d ∧
      Recursive.allowance d < 1 / 2^10 ∧
      ∀ r, Recursive.Resources (register d r) parse (p r) (plans d P x r) := by
  obtain ⟨x, each⟩ := select d parse p P raw
  exact ⟨x, ten d parse p (plans d P x) bounded akita
    (binding x) (hash x) (closing x) (roots x) each⟩

end ProtogaLattice.Akita.K30.Seeded

#audit_axioms ProtogaLattice.Akita.K30.Seeded.select
#audit_axioms ProtogaLattice.Akita.K30.Seeded.program_ten
