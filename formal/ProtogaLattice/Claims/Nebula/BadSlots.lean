import ProtogaLattice.Spec.Nebula.Memory.Game

/-! # Frequency of unbalanced memory segments -/

namespace ProtogaLattice.Claims.Nebula

open ProtogaLattice.Protocols.Memory

variable {E Digest σ : Type} [CommRing E]

/-- For a valid plan whose words fit the field, consider an accepted run whose segment at slot k
matches its commitment. The frequency of such runs passing an unbalanced product test at k is at
most the independent-copy fingerprint bound plus the average retry-disagreement term. -/
theorem bad_slot_frequency {K Coins : Type} [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K]
    {q copies : ℕ} [CharP K q] [Fintype Coins]
    (ctx : Context (Fin copies → K) Digest) (app : Application ctx.plan.toGeometry σ)
    (g : ChallengeGame (Fin copies → K) Digest σ Coins ctx.plan.sMax)
    (valid : ctx.plan.Valid) (fits : ctx.plan.FitsWord q) (k : Fin ctx.plan.sMax) :
    freq (g.BadAt ctx app k) ≤
      ((ctx.plan.maxTuples : ℚ≥0) / Fintype.card K) ^ copies + g.retryTerm ctx app k :=
  g.badAt_frequency ctx app valid fits k

end ProtogaLattice.Claims.Nebula
