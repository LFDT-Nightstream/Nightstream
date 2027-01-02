import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotFoldCoverage
import tests.Meta.AxiomAudit

/-! # Axiom audit for the two-slot fold's special soundness on trees and the open step above it -/

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.verify_selected
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.other_slot
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.running_of_selected
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.fresh_of_opening
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.light_tree_extract
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.refresh_tree_extract
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.light_tree_extracted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.refresh_tree_extracted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.breaks_of_solution
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.FoldTree.extracted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.FoldSearch.failures_subset
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.assumption1_of_tree_coverage
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.knowledgeSound_of_tree_coverage
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.exists_break
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.tree_coverage_of_kernel
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.tree_coverage_one
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.tree_coverage_false_of_empty
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.tree_coverage_false_of_neg
