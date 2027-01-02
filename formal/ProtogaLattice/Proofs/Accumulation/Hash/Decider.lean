import ProtogaLattice.Spec.Accumulation.Hash.Decider
import ProtogaLattice.Proofs.Accumulation.Hash.Relation

/-!
# The decider accepts exactly the accumulation relation

Paper: ePrint 2025/753, Construction 10.4 (`D_ACC`) and Definition 5.7.

`decider_iff`: the decider accepts an accumulator's instance and witness exactly when they are in
`AccRelation`. The relation speaks of some message that encodes to the word, as Definition 5.6's
`C⁻¹(u)`, and the decider of the message it is given. The code's injectivity joins the two.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

variable {F K Root : Type*} [Field F] [Field K] [Algebra F K] [DecidableEq K] [DecidableEq Root]
  {m κ k ν : ℕ}

/-- The decider accepts exactly the accumulation relation. -/
theorem decider_iff (commit : ((Fin ν → Bool) → K) → Root) (C : LinearCode K k ν)
    (S : EquationSystem F m κ k) (a : AccInstance Root K m κ ν) (W : AccWitness K k ν) :
    decider commit C S a W = true ↔ AccRelation commit C S a W := by
  simp only [decider, Bool.and_eq_true, decide_eq_true_eq, AccRelation]
  constructor
  · rintro ⟨⟨⟨hr, hμ⟩, hη⟩, hw⟩
    refine ⟨hr, hw.symm, ?_⟩
    rw [hw] at hμ ⊢
    exact (Claim.holds_encode_iff C S _ _).mpr ⟨hμ, hη⟩
  · rintro ⟨hr, hw, hc⟩
    rw [← hw] at hc
    obtain ⟨hμ, hη⟩ := (Claim.holds_encode_iff C S _ _).mp hc
    rw [hw] at hμ
    exact ⟨⟨⟨hr, hμ⟩, hη⟩, hw.symm⟩

end ProtogaLattice.Protocols.HashAccumulation
