import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotClasses
import tests.Meta.AxiomAudit

/-! # Axiom audit for the machine classes at which the two-slot knowledge hypotheses hold -/

#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.split_stage
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.indexed_length_le
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.stageBounded.stage
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.stageBounded.nifs
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.stageBounded.next
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.stageBounded_closed
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.foldl_advance_take
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.exists_stageBounded
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.exists_foldAdmitted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.finite_opening
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.assumption1_of_kernel
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.knowledge_classes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.tree_coverage_classes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.fold_classes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.reference_classes
