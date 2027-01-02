import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedSeparated
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedParts
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedRuns
import tests.Meta.AxiomAudit

/-! # Axiom audit for the milestone with the honest machines at profiles of their own, and
for the parts of the final proof and the runs of draws of its committed game -/

#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.evidenceChance_ge_of_seed
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.HonestSide.mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.weak_printer_of_floor
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.finalHonest_of_accepted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.SeparatedMilestone.sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.SeparatedMilestone.weak_printer
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.SeparatedMilestone.target_ge_of_forgery
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.SeparatedMilestone.of_milestone
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.not_separated_of_rejecting
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.not_separated_of_breaker
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.FinalParts.calls_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.FinalParts.runs_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.FinalParts.runsLe_runs
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.FinalParts.restorations_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.FinalParts.restorations_mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.FinalParts.uniform_atMost
#audit_axioms ProtogaLattice.Compression.Game.RunsLe.of_drawsLe
#audit_axioms ProtogaLattice.Compression.TGame.protocol_real_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.final_real_drawsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.final_runsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.truncated_tables_of_accepted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.Argued.truncated_runsLe
