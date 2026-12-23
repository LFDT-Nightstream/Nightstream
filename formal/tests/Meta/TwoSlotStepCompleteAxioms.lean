import ProtogaLattice.Proofs.FPrime.TwoSlot.Complete
import tests.Meta.AxiomAudit

/-! # Axiom audit for the completeness and the size of the two-slot step circuits -/

#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.ofNat_mod
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.arrange_slots
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stateHash_depths
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stateHash_arrange
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stateHash_next
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.transition_x
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.transition_base
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.transition_fold
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.inputForms_eval
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepOn_pre
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.circuitFill_rows
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.step_complete
