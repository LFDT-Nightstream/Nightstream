import ProtogaLattice.Proofs.FPrime.TwoSlot.Complete
import ProtogaLattice.Proofs.FPrime.TwoSlot.Size
import ProtogaLattice.Proofs.FPrime.TwoSlot.V1
import tests.Meta.AxiomAudit

/-! # Axiom audit for the completeness, the size and the span layout of the two-slot step circuits -/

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
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.pickFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stateForms_length
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stateHashFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.guardsFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.foldFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hashCoreFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.checksFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.hashesFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.lightGuard_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.lightGadget_fc_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepLight_v1
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepLight_v1_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepInSlot_light_v1
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepRows_light_v1
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepEnd_light_v1
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepLayout_laneEncodes
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.step_complete_spans
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepLight_v1_complete
