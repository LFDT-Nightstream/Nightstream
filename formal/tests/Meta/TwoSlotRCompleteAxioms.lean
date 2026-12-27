import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRComplete
import tests.Meta.AxiomAudit

/-! # Axiom audit for the completeness of variant R -/

#audit_axioms ProtogaLattice.Protocols.TwoSlot.refreshCount_succ
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.certify_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.family_map
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.family_mem
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.mem_ofFn_family
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.certifier_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.Book.certify_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.entry_sat
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.commit_opens
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.out_commit
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.extension_hash
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.transition_of_fold
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.latticeFold_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.fold_books
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.first_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.advance_binds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.advance_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.run_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.prove_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.tailSet_sat
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.length_tailSet_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.tailInputs_final
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.final_opens
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.final_checks
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.honest_accepts
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.complete_of_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_complete_of_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.folds_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.r_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.ideal_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.r_complete_poseidon
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.r_complete_poseidon_application
