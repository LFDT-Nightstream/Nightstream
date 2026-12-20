import K30FreshDistribution

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

open NightstreamFPrime.Spec.RandomOracle
attribute [local instance] pointSpace

variable {I K Root Proof Out Z : Type}

def observed (o : Out) (xs : List (Point Root Proof)) : Program Root Proof Out :=
  .queryAll o xs

theorem observed_run (o : Out) (xs : List (Point Root Proof)) (h : Oracle Root Proof) :
    (observed o xs).run h = o := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => exact ih

theorem observed_queries (o : Out) (xs : List (Point Root Proof)) (h : Oracle Root Proof) :
    (observed o xs).queries h = xs := by
  induction xs with
  | nil => rfl
  | cons p _ ih => exact congrArg (List.cons p) ih

variable (C : Test Root Proof) (A : Key) (select : Out → Option (Request Root Proof))

theorem observed_rare {Info : Type} (p : Program Root Proof (Out × Info)) (h : Oracle Root Proof) :
    rare C A (observed (p.run h).1 (p.queries h)) select h ↔
      rare C A p (select ∘ Prod.fst) h := by
  simp only [rare, Fresh.Ticket.Rare, Fresh.Ticket.queried, OracleComp.queries_thenQueries,
    observed_queries, observed_run, Function.comp_apply]

namespace Tree

variable [Field K] [Fintype I] [LinearOrder I] (decode : I → Option (Point Root Proof))
    (φ : Z → I → K) (t : Tree (Point Root Proof) Z K Out)

def record (h : Oracle Root Proof) (M : Mask I K) : Program Root Proof Out :=
  observed (t.result decode φ h M) (t.transcript decode φ h M)

variable [Finite Root] [Finite Proof] [Fintype K]

theorem rare_le {q : ℕ} (bounded : t.Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    (𝔼 h, 𝔼 M, if rare C A (t.record decode φ h M) select h then (1 : ℝ) else 0) ≤
      1 / 2 ^ 26 := by
  have eq := t.distribution decode φ (fun h o xs =>
    if rare C A (observed o xs) select h then (1 : ℝ) else 0)
  unfold record
  rw [eq]
  refine Finset.expect_le Finset.univ_nonempty fun M _ => ?_
  simp_rw [observed_rare]
  exact Fresh.rare_le C A (t.oracleProgram decode φ M) (select ∘ Prod.fst)
    (t.oracleProgram_bound decode φ M bounded) budget

end Tree

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.observed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.observed_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.observed_queries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.observed_rare
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.record
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Tree.rare_le
