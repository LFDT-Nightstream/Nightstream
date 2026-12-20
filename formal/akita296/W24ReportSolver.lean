import W24ReportMeter

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24
open scoped BigOperators

noncomputable section

/-- Per-view fees for filling the unused setup coordinates and for returning the
decoded kernel in challenge order. Each reservation adds one dispatch step. -/
structure SolverFees where
  embed : Index → ℕ
  report : Index → ℕ

def SolverFees.limit (fees : SolverFees) (t : ℕ) (i : Index) :=
  fees.embed i + 1 + (fees.report i + 1 + t)

variable {Aux : Type} (fees : SolverFees) (run : Computation Aux) (t : ℕ) (i : Index)

def strictSolver (M : Challenge i) (coins : SetupVector × Aux) :=
  Steps.reserve (fun _ =>
    Steps.reserve (fun _ => solverRun run t i M coins) (fees.report i)) (fees.embed i)

theorem strictSolver_within (M : Challenge i) (coins : SetupVector × Aux) :
    (strictSolver fees run t i M coins).Within (solve (stopped run t) i M coins)
      (fees.limit t i) := by
  refine Steps.reserve_within _ ?_
  refine Steps.reserve_within _ ?_
  exact solverRun_spec run t i M coins

theorem strictSolver_chance [Fintype Aux] :
    (𝔼 M : Challenge i, 𝔼 coins : SetupVector × Aux,
      if (strictSolver fees run t i M coins).result.isSome then (1 : ℝ) else 0) =
      advantage (stopped run t) i := by
  refine Finset.expect_congr rfl fun M _ => Finset.expect_congr rfl fun coins _ => ?_
  rw [(strictSolver_within fees run t i M coins).1]

/-- A resource-indexed assumption may apply to all solver programs bounded on
every matrix and tape. The supplied solver is the one used by the shared-setup
identity. This theorem only transfers a bound for that solver. -/
theorem advantage_le [Fintype Aux] {ε : ℝ}
    (bound : (∀ M coins, (strictSolver fees run t i M coins).cost ≤ fees.limit t i) →
      (𝔼 M : Challenge i, 𝔼 coins : SetupVector × Aux,
        if (strictSolver fees run t i M coins).result.isSome then (1 : ℝ) else 0) ≤ ε) :
    advantage (stopped run t) i ≤ ε := by
  rw [← strictSolver_chance fees run t i]
  exact bound fun M coins => (strictSolver_within fees run t i M coins).2

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.strictSolver_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.strictSolver_chance
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.advantage_le

end
end ProtogaLattice.Akita.Fresh24.W24
