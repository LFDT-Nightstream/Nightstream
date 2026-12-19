import K30FreshOpening

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical
open NightstreamFPrime.Spec.RandomOracle

variable {Root Proof Out Result : Type}

abbrev Transcript (Root Proof : Type) := List (Point Root Proof × Fin (2 ^ 20))

def observed (p : Program Root Proof Out) (h : Oracle Root Proof) : Transcript Root Proof :=
  (p.queries h).map fun k => (k, h k)

def finish (p : Program Root Proof Out) (pick : Transcript Root Proof → Out → Result) :
    Program Root Proof Result :=
  match p with
  | .done out => .done (pick [] out)
  | .query k next => .query k fun y => finish (next y) fun log => pick ((k, y) :: log)

variable (p : Program Root Proof Out) (pick : Transcript Root Proof → Out → Result)

theorem finish_run (h : Oracle Root Proof) :
    (finish p pick).run h = pick (observed p h) (p.run h) := by
  induction p generalizing pick with
  | done => rfl
  | query k next ih =>
    rw [finish, OracleComp.run, ih]
    rfl

theorem finish_queries (h : Oracle Root Proof) :
    (finish p pick).queries h = p.queries h := by
  induction p generalizing pick with
  | done => rfl
  | query k next ih =>
    rw [finish, OracleComp.queries, ih]
    rfl

theorem finish_bound {q : ℕ} (bounded : p.QueryBound q) :
    (finish p pick).QueryBound q := by
  induction bounded generalizing pick with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ fun y => ih y _

theorem observed_inputs (h : Oracle Root Proof) :
    (observed p h).map Prod.fst = p.queries h := by
  simp [observed, Function.comp_def]

theorem same_execution (h h' : Oracle Root Proof)
    (same : ∀ x ∈ p.queries h, h x = h' x) :
    p.run h = p.run h' ∧ observed p h = observed p h' := by
  induction p with
  | done => exact ⟨rfl, rfl⟩
  | query k next ih =>
    simp only [OracleComp.queries, List.mem_cons] at same
    have eq := same k (Or.inl rfl)
    have t := ih (h k) (fun x hx => same x (Or.inr hx))
    simp only [observed] at t
    simp only [observed, OracleComp.run, OracleComp.queries, List.map_cons, ← eq,
      t.1, t.2, and_self]

namespace Experiment

variable {B : Accumulator Root Proof}

theorem same_opening (e e' : Experiment Root Proof B) (f : e.Fold) (f' : e'.Fold)
    (log : List (Point Root Proof)) (test : e.test = e'.test)
    (matrix : key e.app e.seed = key e'.app e'.seed)
    (target_eq : target e.app e.seed f.fresh = target e'.app e'.seed f'.fresh)
    (receipt : f.proof.2.1 = f'.proof.2.1) :
    e.recover log f = e'.recover log f' := by
  unfold recover
  rw [test, matrix, target_eq, receipt]

theorem logged (e : Experiment Root Proof B) (h : Oracle Root Proof)
    (f : e.Fold) (ok : e.reached h f) (safe : ¬ e.failure h) :
    let v := e.recover ((observed e.producer h).map Prod.fst) f
    (e.old f).Accepted (e.app.scheme e.seed) (e.app.relation e.seed) ∧
      solves (key e.app e.seed) (target e.app e.seed f.fresh) v := by
  rw [observed_inputs]
  exact ⟨(accepted_split _ _ _ _ _ _ _ _ ok.2).1, (e.opening_pair h f ok safe).1⟩

end Experiment

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.observed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.finish
#audit_axioms ProtogaLattice.Akita.K30.Fresh.finish_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.finish_queries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.finish_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.observed_inputs
#audit_axioms ProtogaLattice.Akita.K30.Fresh.same_execution
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.same_opening
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Experiment.logged
