import K30JointSeeded

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Seeded

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

structure Programs (d : Deployment) (Msg Tape : Type) where
  Code : Fin 3 → Type
  idle : ∀ c, Code c
  eval : ∀ c, Code c → ∀ r, Stage.Tool (register d r) Msg Tape c

variable (d : Deployment) {Msg Tape : Type} (parse : Reader Msg)
  (p : ∀ r, Family (register d r) Msg Tape) (P : Programs d Msg Tape)

abbrev Schedule := ∀ c, Fin (d.prior c) → P.Code c

def plans (schedule : Schedule d P) (r : Seed) : Stage.Plan (register d r) Msg Tape :=
  fun c k => P.eval c (schedule c k) r

variable [Finite Msg] [Fintype Tape]

def candidateGap (schedule : Schedule d P) (c : Fin 3) (k : Fin (d.prior c)) (u : P.Code c) : ℝ :=
  average d fun r =>
    Stage.queryGap (register d r) parse (p r) (plans d P schedule r) c k (P.eval c u r)

def Projectable (ε : ℝ) : Prop :=
  ∀ schedule c k, ∃ u, candidateGap d parse p P schedule c k u ≤ ε

theorem select {ε : ℝ} (raw : Projectable d parse p P ε) :
    ∃ schedule, ∀ c k, queryGap d parse p (plans d P schedule) c k ≤ ε := by
  refine K30.Stage.assembleFor d.prior d.depth P.Code P.idle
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

theorem program_ten [Nonempty Tape] (bounded : ∀ r s z, (p r s z).QueryBound queries)
    (akita : advantage d parse p ≤ 1 / 2^12)
    (raw : Projectable d parse p P (1 / 2^20))
    (msis : ∀ x, binding d parse p (plans d P x) ≤ 1 / 2^13)
    (hash : ∀ x, digest d parse p (plans d P x) ≤ 1 / 2^13)
    (roots : ∀ x, root d parse p (plans d P x) ≤ 1 / 2^13) :
    ∃ x, forgery d parse p ≤ failure d parse p (plans d P x) ∧
      failure d parse p (plans d P x) ≤ allowance d ∧ allowance d < 1 / 2^10 ∧
      ∀ r, Work (register d r) parse (p r) (plans d P x r) := by
  obtain ⟨x, each⟩ := select d parse p P raw
  exact ⟨x, ten d parse p (plans d P x) bounded akita (msis x) (hash x) (roots x) each⟩

end
end ProtogaLattice.Akita.K30.Joint.Seeded

#audit_axioms ProtogaLattice.Akita.K30.Joint.Seeded.select
#audit_axioms ProtogaLattice.Akita.K30.Joint.Seeded.program_ten
