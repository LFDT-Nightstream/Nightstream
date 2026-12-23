import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotLongRun
import tests.Meta.AxiomAudit

/-! # Axiom audit for the additive one-fold knowledge assumption of the two-slot scheme and its long runs -/

#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.plus_zero
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.plus_succ
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.Within.last
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.additive_chain
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.assumption1_of_additive
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.opening_of_additive
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.additive_of_break_report
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.assumption1_of_additive_fold
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.opening_of_additive_fold
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.additive_fold_of_kernel
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.knowledgeSound_of_additive_fold
