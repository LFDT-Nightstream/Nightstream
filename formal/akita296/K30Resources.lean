import K30Route

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Route

open Exec Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Bundle (project)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

attribute [local instance low] Classical.propDecidable
noncomputable section

variable {e k : ℕ} {r : Registration e k} {h : Admitted r} {Wire : Type}
  (f : Route h Wire) (s : Supply) (p : Prover r Wire) (coins : Coins r Wire) {q : ℕ}

noncomputable def invocations : ℕ := ∑ i, (f.packet i).runs s (project p i coins) (coins i)

noncomputable def slotReads : ℕ := ∑ i, (f.packet i).requests s (project p i coins) (coins i)

/-- Local replay reads and an allowance for all other packet domains on every full invocation.
Bundle.fork_queries bounds the latter by q whole answers per invocation. -/
noncomputable def requests (q : ℕ) : ℕ :=
  f.slotReads s p coins + 2049 * q * f.invocations s p coins

def perRun (q : ℕ) := 2049 * (q + maxStages) + 2 + 2049 * q

theorem reads_bound (bounded : p.QueryBound q) :
    f.requests s p coins q ≤ perRun q * f.invocations s p coins := by
  rw [requests, perRun, add_mul]
  apply Nat.add_le_add_right
  rw [slotReads, invocations, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ =>
    (f.packet i).requests_le s _ (Bundle.bound_project p i coins bounded) (coins i)

variable [Finite Wire]

theorem calls (bounded : p.QueryBound q) :
    (𝔼 t, (f.invocations s p t : ℝ)) ≤ Fintype.card r.Index * (proverCalls q : ℝ) := by
  exact (Bundle.expected_work (b := retries) p (fun i => (f.packet i).runs s)
    bounded (fun i v hv => (f.packet i).expected s v hv retries)).1

theorem expected (bounded : p.QueryBound q) :
    (𝔼 t, (f.requests s p t q : ℝ)) ≤
      (perRun q : ℝ) * (Fintype.card r.Index * (proverCalls q : ℝ)) := by
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (f.calls s p bounded) (Nat.cast_nonneg (perRun q)))
  rw [Finset.mul_expect]
  exact Finset.expect_le_expect fun t _ => by exact_mod_cast f.reads_bound s p t bounded

theorem limits (bounded : p.QueryBound queries) :
    (𝔼 t, (f.invocations s p t : ℝ)) ≤ 535919085159176531345391 ∧
    (𝔼 t, (f.requests s p t queries : ℝ)) ≤ 4608006601881047838674491906422750 := by
  have count : (Fintype.card r.Index : ℝ) ≤ 17 := by exact_mod_cast h.packet_limit
  have bound := mul_le_mul_of_nonneg_right count
    (Nat.cast_nonneg (α := ℝ) (proverCalls queries))
  refine ⟨(f.calls s p bounded).trans (bound.trans ?_),
    (f.expected s p bounded).trans ((mul_le_mul_of_nonneg_left bound (Nat.cast_nonneg _)).trans ?_)⟩
  all_goals norm_num [perRun, proverCalls, queries, maxStages, maxTree]

theorem costs (bounded : p.QueryBound queries) :
    Fintype.card r.Index ≤ 17 ∧ retries = 2^64 ∧
    (∀ i, 2 + (h.row i).loops ≤ 4096 ∧ 4 * (h.row i).tree ≤ maxTree ∧
      (f.packet i).track.root + stages (h.row i) ≤ maxStages) ∧
    (𝔼 t, (f.invocations s p t : ℝ)) ≤ 535919085159176531345391 ∧
    (𝔼 t, (f.requests s p t queries : ℝ)) ≤ 4608006601881047838674491906422750 :=
  ⟨h.packet_limit, rfl, fun i => ⟨by have := loops_le (h.row i); omega,
    Nat.mul_le_mul_left _ (tree_le _), (f.packet i).room⟩, f.limits s p bounded⟩

end
end ProtogaLattice.Akita.K30.Route

#audit_axioms ProtogaLattice.Akita.K30.Route.reads_bound
#audit_axioms ProtogaLattice.Akita.K30.Route.calls
#audit_axioms ProtogaLattice.Akita.K30.Route.expected
#audit_axioms ProtogaLattice.Akita.K30.Route.limits
#audit_axioms ProtogaLattice.Akita.K30.Route.costs
