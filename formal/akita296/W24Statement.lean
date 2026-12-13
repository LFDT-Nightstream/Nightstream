import W24Joint

/-! Akita Theorem 10.45. The false-execution experiment contains no
private retries. The extraction experiment has the same original marginal. -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
namespace ProtogaLattice.Akita.Fresh24.Starstream

open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open ProtogaLattice.Exec
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type} {A : Type} [Registration A] [Execution A] (registry : Id → A) (program : Program Id Seed)

/-- The entry is the one chosen by the first wire of the original execution. -/
def FalseExecution (s : SetupVector) (seed : Seed) (oracle : Oracle Id) : Prop :=
  let p := original registry s (program s seed) oracle
  Accepted registry s p ∧ ¬TrueStatement (statement registry p)

variable [Finite Id] [Fintype Seed]

def falseAcceptance : ℝ :=
  𝔼 s : SetupVector, 𝔼 seed : Seed, 𝔼 table : Oracle Id,
    if FalseExecution registry program s seed table then (1 : ℝ) else 0

theorem lift_probability {A B C : Type} [Fintype A] [Fintype B] [Fintype C] [Nonempty C]
    (value : A → B → ℝ) :
    (𝔼 a : A, 𝔼 b : B, value a b) =
      𝔼 sample : A × B × C, value sample.1 sample.2.1 := by
  rw [expect_pair]
  refine Finset.expect_congr rfl fun a _ => ?_
  rw [expect_pair]
  exact Finset.expect_congr rfl fun b _ => (Finset.expect_const Finset.univ_nonempty _).symm

theorem marginal :
    falseAcceptance registry program =
      probability (fun s sample => FalseExecution registry program s sample.1 sample.2.1) := by
  refine Finset.expect_congr rfl fun s _ => ?_
  exact lift_probability (fun seed table => if FalseExecution registry program s seed table then 1 else 0)

theorem false_le_execution :
    falseAcceptance registry program ≤ probability (MissExecution registry program) := by
  rw [marginal]
  refine probability_mono fun s sample bad => ⟨bad.1, ?_⟩
  exact fun ok => bad.2 (recovered_true registry s ok)

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.lift_probability
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.marginal
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.false_le_execution

end
end ProtogaLattice.Akita.Fresh24.Starstream
