import ProtogaLattice.Proofs.Compression.Commit.AlignedLift
import ProtogaLattice.Proofs.Compression.Game.FaithfulCodes
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalMilestone
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalWitness
import tests.Meta.AxiomAudit

/-! # Axiom audit for the repaired milestone of the final composition -/

#audit_axioms ProtogaLattice.Compression.Game.Restorer.exists_prints_of_faithful
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.clean_move
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Drawn.all_into
#audit_axioms ProtogaLattice.Compression.Game.Restorer.all_erase_of_clean
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.clean_eq
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Codes.not_faithful_clean
#audit_axioms ProtogaLattice.Compression.aligned_path_lift_cut
#audit_axioms ProtogaLattice.Compression.fiat_shamir_fixed_of_no_control
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.finalHonest_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.direct_close_honest_printer_exists
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_milestone_of_no_control
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.direct_close_table_zero_of_cleanCodes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.prints_cleanCodes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.cleanCodes_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_faithful_cleanCodes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.not_milestone_of_cleanCodes
