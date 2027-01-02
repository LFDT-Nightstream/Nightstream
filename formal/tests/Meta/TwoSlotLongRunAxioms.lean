import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotAdditiveInstance
import tests.Meta.AxiomAudit

/-! # Axiom audit for the additive one-fold knowledge assumption of the two-slot scheme and its long runs -/

#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.plus_zero
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.plus_succ
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.Within.last
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.additiveStep_empty
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.additiveStep_of_profiles
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.additive_chain
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.assumption1_of_additive
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.hardwired_admitted
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.opening_of_additive
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.not_additiveStep_of_unopened
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.additive_of_break_report
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.assumption1_of_additive_fold
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.opening_of_additive_fold
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.additive_fold_of_kernel
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.additive_fold_one
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.additive_fold_false_of_empty
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.additive_fold_false_of_neg
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.knowledgeSound_of_additive_fold
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.plus_none
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.plus_time_lt_then
#audit_axioms ProtogaLattice.Protocols.IVC.MachineProfile.plus_time_lt_then_succ
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct.parent_run_plus
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct.rewritten_length_le private_in ProtogaLattice.Proofs.IVC.Scheme.TwoSlotAdditiveInstance
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct.framed_next
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct.framed_report
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct.framed_report_hardwired
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.tableClass.stage
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.stageBounded.report
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.additiveStep_of_break
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.additive_fold_classes
#audit_axioms ProtogaLattice.Exec.IVC.AdaptiveFoldGame.exists_stageWire
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.exists_stageWire
