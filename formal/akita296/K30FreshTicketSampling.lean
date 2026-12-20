import K30FreshTape
import K30FreshScarce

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

attribute [local instance] cubeOrder

namespace Sampling

variable {K : Type} [Field K] {m n : ℕ}

attribute [local instance] pointSpace

variable {Addr Out : Type} [Fintype K]

theorem transcript [DecidableEq K] (decode : Cube m → Option Addr) (h : Addr → Ticket)
    {t : Tree Addr (Wire K m) K Out} {q : ℕ} (bounded : t.Bounded q)
    (event : Out → List Addr → ℝ) :
    (𝔼 M, event (t.result decode feature h M) (t.transcript decode feature h M)) =
      𝔼 coins : Fin q → K,
        let p := sampler decode (logged t []) coins
        event (p.run h).1 (p.queries h) := by
  have eq := original decode h bounded (fun x qs =>
    event x ((Basis.empty K m).access decode qs))
  simp only [access, Basis.trace_eq, Tree.result, Tree.transcript] at eq ⊢
  exact eq

variable {Root Proof : Type} [Finite Root] [Finite Proof]

theorem rare_le (C : Test Root Proof) (A : Key)
    (select : Out → Option (Request Root Proof))
    (decode : Cube m → Option (Point Root Proof))
    (t : Tree (Point Root Proof) (Wire K m) K Out) {q : ℕ}
    (bounded : t.Bounded q) (budget : q + 16 ≤ 2 ^ 40) :
    (𝔼 h, 𝔼 M, if rare C A (t.record decode feature h M) select h then (1 : ℝ) else 0) ≤
      1 / 2 ^ 26 := by
  have eq (h : Oracle Root Proof) := transcript decode h bounded (fun o xs =>
    if rare C A (observed o xs) select h then (1 : ℝ) else 0)
  unfold Tree.record
  simp_rw [eq]
  rw [Finset.expect_comm]
  refine Finset.expect_le Finset.univ_nonempty fun coins _ => ?_
  simp_rw [observed_rare]
  exact Fresh.rare_le C A _ (select ∘ Prod.fst)
    (sampler_bound decode (logged_bound bounded) coins) budget

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.transcript
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.rare_le
