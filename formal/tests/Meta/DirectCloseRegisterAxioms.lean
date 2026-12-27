import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneInterface
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.RowLane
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
