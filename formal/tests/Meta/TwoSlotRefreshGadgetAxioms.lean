import ProtogaLattice.Implementation.FPrime.TwoSlot.Layout
import ProtogaLattice.Implementation.FPrime.TwoSlot.RefreshTranscript
import tests.Meta.AxiomAudit

/-! # Axiom audit for the refresh fold verifier of the two-slot step circuit -/

#audit_axioms ProtogaLattice.Exec.Circuit.opsV_refreshOps
#audit_axioms ProtogaLattice.Exec.Circuit.sampleChallenges_take_elems
#audit_axioms ProtogaLattice.Exec.Circuit.getD_refreshOuts_mid
#audit_axioms ProtogaLattice.Exec.Circuit.getD_refreshOuts_tail
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshChallenges_eq_ops
#audit_axioms ProtogaLattice.Exec.Circuit.LRefreshProof.map_msgs
#audit_axioms ProtogaLattice.Exec.Circuit.map_flatMap_vecForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_flatMap_eFormsList
#audit_axioms ProtogaLattice.Exec.Circuit.map_refreshChildForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_refreshMsgForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_refreshValueForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_refreshClaimForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_refreshFForms
#audit_axioms ProtogaLattice.Exec.Circuit.map_refreshOps
#audit_axioms ProtogaLattice.Exec.Circuit.refreshOps_depend
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshTranscriptFC_sound_digest
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshTranscriptFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.LRefreshProof.msgs_depends
#audit_axioms ProtogaLattice.Exec.Circuit.LRefreshProof.eval_agree
#audit_axioms ProtogaLattice.Exec.Circuit.LRefreshProof.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshTranscriptFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneRefreshTranscriptFC_noPre
