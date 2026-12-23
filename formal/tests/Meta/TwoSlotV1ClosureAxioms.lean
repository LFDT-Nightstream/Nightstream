import ProtogaLattice.Proofs.FPrime.TwoSlot.RefreshSize
import ProtogaLattice.Proofs.FPrime.TwoSlot.V1Gadgets
import tests.Meta.AxiomAudit

/-! # Axiom audit for the refresh step circuit's size and the two-slot step circuits at v1 -/

#audit_axioms ProtogaLattice.Exec.Circuit.condEqsFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.recombPairs_length
#audit_axioms ProtogaLattice.Exec.Circuit.recombCheckFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.refreshNcFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.lamChecksFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.refreshInstances_length
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshCheckFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.ringDotFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.refreshSlackFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.refreshFoldFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshTranscriptFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.callsFrom_refreshOps
#audit_axioms ProtogaLattice.Exec.Circuit.callsFrom_refreshOps_shape
#audit_axioms ProtogaLattice.Exec.Circuit.refreshMsgs_length_sum
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshVerifierFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.refreshGuard_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.refreshGadget_fc_sized
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepRefresh_v1
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.refreshStepCalls_v1_nine
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.refreshStepCalls_v1_ten
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepRefresh_v1_sized_nine
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepRefresh_v1_sized_ten
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepInSlot_refresh_v1
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepRows_refresh_v1_nine
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepRows_refresh_v1_ten
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepEnd_refresh_v1_nine
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.stepEnd_refresh_v1_ten
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.v1Gadgets_light
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.v1Gadgets_refresh
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.v1Gadgets_sound
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.v1Gadgets_complete
