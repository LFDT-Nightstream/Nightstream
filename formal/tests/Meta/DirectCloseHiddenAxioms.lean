import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSided
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenLane
import tests.Meta.AxiomAudit

/-! # Axiom audit for the register that keeps each accumulator's points committed -/

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.slot_surjective
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.mix_sub
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.side_truth
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.side_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.claimed_of_mix
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.argument_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.Fits.of_sizes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.argument_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.argument_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.game_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.game_complete_prob
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.alphaColumn_lt
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.tauColumn_lt
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenKindInputs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenInputs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenKind_read
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRegisterFC_check
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRegisterOpens_iff
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRows_sound
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRows_length
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenRows_blind
