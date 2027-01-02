import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolvedMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseAlignedOutput
import tests.Meta.AxiomAudit

/-! # Axiom audit for the register with every reduction of its message on a rearranged table -/

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.moved_cleared
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Split.moved_lossless
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.game_complete_coins
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.moved_lossless
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.moved_complete_coins
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.solvedNamed_card
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.solvedPointsShape_named
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenSolved_clears
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenSolved_moved_complete_on
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenSolved_moved_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.AlignedWire.card_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.alignedWireBytes_frame
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.alignedSolved_against_limit
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.alignedSolved_at_measurement
