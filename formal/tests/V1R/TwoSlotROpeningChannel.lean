import ProtogaLattice.Proofs.Compression.Opening.StageOneBound
import tests.Meta.AxiomAudit

/-!
# The opening verifier's transcript and Stage 1: small instances and the audit

Decision record: `paper/decisions/DR-053-opening-argument-objects.md`, section 12.

* `equality_point`: the ring's coordinates come first in the equality point.
* `constant_round`: a round of no coefficients keeps the claim.
* `empty_pool`: a message of no bytes holds no challenge.
* `first_event`: the first event of a transcript is recorded.
-/

namespace ProtogaLattice.Tests.TwoSlotROpeningChannel

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Exec.IVC.Lane.OpeningKeccak
  ProtogaLattice.Exec.IVC.Lane.OpeningStageOne ProtogaLattice.Exec.IVC.Lane.CompressedArgument

theorem equality_point (a b c : E) : equalityPoint 1 [a, b, c] = [c, a, b] := rfl

theorem constant_round (claim tau r : E) : advance claim tau [] r = claim - tau * 0 + 0 := rfl

theorem empty_pool : pool 1 [] = none := rfl

theorem first_event (between : List Event → List Bytes) (preamble : Bytes) (bytes : ℕ) :
    (((channel between).squeeze (start between preamble) bytes).2.events).length = 1 := rfl

end ProtogaLattice.Tests.TwoSlotROpeningChannel

#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningKeccak.squeeze_fst
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningKeccak.work_fst
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningKeccak.absorb_events
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStageOne.abovePolynomial_coeff_zero
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStageOne.abovePolynomial_coeff_succ
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStageOne.agree_card_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStageOne.eval_abovePolynomial
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningStageOne.advance_agree_card_le
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningChannel.equality_point
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningChannel.constant_round
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningChannel.empty_pool
#audit_axioms ProtogaLattice.Tests.TwoSlotROpeningChannel.first_event
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningKeccak.replay_bound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.OpeningKeccak.verify_bound
