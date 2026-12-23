import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotFoldKnowledge
import tests.Meta.AxiomAudit

/-! # Axiom audit for the two-slot fold's special soundness against the scheme's relations -/

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.verify_selected
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.other_slot
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.running_of_selected
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.fresh_of_opening
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.light_tree_extract
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.refresh_tree_extract
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.light_tree_extracted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.refresh_tree_extracted
