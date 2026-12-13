import W24OpeningTheorem
import W24RegisteredCreate
import W24CircuitEvidenceRegistration

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1100000

namespace ProtogaLattice.Akita.Fresh24

open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

namespace W24.Opening

def PinnedAt (s : SetupVector) : Prop :=
  ∀ {Wire Seed : Type} [Finite Wire] [Fintype Seed] [Nonempty Seed]
    (f : Format Wire) (program : ProverFamily Wire Seed) (q : ℕ) (stream : Lazy.StreamFees)
    (fees : SolverFees),
    (∀ seed, (program s seed).QueryBound q) → q ≤ 2 ^ 21 →
    let family := standalone f
    let success := ∑ i, fixedView family program q stream fees s i
    missed family program s ≤ 22 / 2 ^ 18 + success ∧
    (success ≤ 39 / 2 ^ 18 → missed family program s ≤ 61 / 2 ^ 18 ∧
      missed family program s < 1 / 2 ^ 10) ∧
    (∀ seed, Costs f program q s seed) ∧
    ∀ i matrix coins, (solver family program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time q stream)

theorem pinned_at (s : SetupVector) : PinnedAt s := by
  intro Wire Seed _ _ _ f program q stream fees bounded limit family success
  dsimp only [success]
  rw [← fixed_sum]
  refine ⟨pinned_bound family program q stream s bounded limit, ?_,
    fun seed => costs f program q s seed (bounded seed) limit,
    solver_cost family program q stream fees⟩
  intro bound
  have h := pinned_ten f program q stream s bounded limit bound
  exact ⟨h.1, h.2.1⟩

end W24.Opening

namespace Transaction.Wire.Deployed

/-- Akita Theorems 10.45 and 10.46 under DR-034. Each field applies to the same
verified expansion. The two application fields bound separate experiments. -/
structure KnowledgeAt (s : W24.SetupVector) : Prop where
  setup : W24.SetupCoverage s
  opening : W24.Opening.PinnedAt s
  small : SmallAt s
  medium : MediumAt s

theorem knowledge_at {s : W24.SetupVector} (pin : Factored.Small.Sealed.Pinned s) :
    KnowledgeAt s :=
  ⟨W24.coverage pin, W24.Opening.pinned_at s, small_at pin, medium_at pin⟩

theorem knowledge (certificate : SeedCommit.checkRegistry = true) :
    ∃! s, KnowledgeAt s := by
  obtain ⟨s, setup, unique⟩ := W24.certified_setup certificate
  exact ⟨s, knowledge_at setup.pin, fun t h => unique t h.setup⟩

end Transaction.Wire.Deployed
end ProtogaLattice.Akita.Fresh24

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.pinned_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.knowledge_at
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Deployed.knowledge
