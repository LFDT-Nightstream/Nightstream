import ProtogaLattice.Implementation.Folding.Stack.Twist
import ProtogaLattice.Proofs.Folding.Range.Nega

/-!
# The ring twist of `ℤ_q[X]/(X^N + 1)`

Decision records: `paper/decisions/DR-015-merged-sumcheck.md`,
`paper/decisions/DR-022-field-ring.md` and `paper/decisions/DR-027-stacked-claims.md`, section 3.

`negaRingTwist`: the `RingTwist` of `Implementation.Folding.Stack.Twist` for `negaCoeffRep`
(`Proofs.Folding.Range.Nega`), with the twist `negaTwR` and its identity `cf_negaTwR_mul` of
`Foundations.Ring.Nega.Twist`.
-/

namespace ProtogaLattice.Protocols

open ProtogaLattice.Math

/-- The ring twist of `X^N + 1` (`Foundations.Ring.Nega.Twist`). -/
noncomputable def negaRingTwist (q N : ℕ) [Fact q.Prime] [NeZero N] :
    RingTwist (negaCoeffRep q N) where
  tw := negaTwR
  ct_tw_mul c p := by simpa only [← negaCoeffRep_coeff, Fin.val_zero] using cf_negaTwR_mul c p

end ProtogaLattice.Protocols
