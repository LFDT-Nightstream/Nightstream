import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenShared
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSharedOutput
import tests.Meta.AxiomAudit

/-! # Axiom audit for the register with committed points and each `D` named once -/

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.renamed_fits
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Sided.renamed_lossless
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.mle_periodic_any
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.towerD_form
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.tower_matrix_forms
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.sharedNamed_covered
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.sharedNamed_of
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenNamed_towerLane
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenNamed_matrixLane
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hiddenShared_lossless
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.sharedPointsShape_elements
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.sharedPoints_against_limit
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.sharedPoints_at_measurement
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.sharedPoints_other_shapes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.furtherReductions_at_shapes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.threeElements_lose
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.degreeFour_same_start
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.degreeTwo_rows_overflow
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.furtherReductions_count
