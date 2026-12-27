import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneInterface
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.RowLane
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneRows
import tests.Meta.AxiomAudit

/-! # Axiom audit for the closing lane in the register of the direct close -/

#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.form_of_lt
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.form_of_le
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.sum_terms
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.column_eq
#audit_axioms ProtogaLattice.Exec.Circuit.rowGate_totalDegree
#audit_axioms ProtogaLattice.Exec.Circuit.eval_rowGate
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.gate_eq
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.gate_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.cleared_iff
#audit_axioms ProtogaLattice.Exec.Circuit.rowGateAt_totalDegree
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.residual_eq
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.member_cleared_iff
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.batch_degree
#audit_axioms ProtogaLattice.Exec.Circuit.RowLane.batch_cleared_iff
#audit_axioms ProtogaLattice.Exec.Circuit.rowLane_honest_table
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.index_lt
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.kVar_eval
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.kVar_depends
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.kConst_depends
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.kConst_eval
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeKindBase_le
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeKindInputs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeInputs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeAbsent_iff
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeInputs_side
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closePresence_iff
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeRegisterFC_check
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeRows_sound
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeLane_binds
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.closeLane_complete
