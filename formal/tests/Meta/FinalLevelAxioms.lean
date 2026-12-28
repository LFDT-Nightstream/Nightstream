import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalLevel
import tests.Meta.AxiomAudit

/-! # Axiom audit for the level and the numbers of the milestone of the final composition -/

#audit_axioms ProtogaLattice.Compression.Game.Restorer.all_replay_of_atMost_zero
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.rest_follow_nil
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.fine_follow_nil
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_committedHonest_zero
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_milestone_zero
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.truncated_milestone_slack
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.committedHonest_mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.direct_close_table_zero_of_valid
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_milestone_of_valid
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.milestone_target_mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.milestone_attack_antitone
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.milestone_raise
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.sound_envelope
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_milestone_of_breaker
