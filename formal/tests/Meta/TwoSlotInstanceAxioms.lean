import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotComplete
import ProtogaLattice.Proofs.Folding.TwoSlot.OpenedCoverage
import tests.Meta.AxiomAudit

/-! # Axiom audit for the two-slot IVC on the lane cube and its checked-witness verifier -/

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.digest_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.length_digest_elems
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.kindElem_injective
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.stateElems_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.stateHash_binds
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.limit_inside
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.finalCheck_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.finalCheck_relaxes
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.step_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.knowledgeSound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.knowledgeSoundAt
#audit_axioms ProtogaLattice.Exec.laneRefreshHonestStep_decides
#audit_axioms ProtogaLattice.Exec.IVC.digitRange_eq_sum
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.light_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.refresh_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.write_correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.correct
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.complete
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.OpenedVerifier.forget_enforced
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.opened_needs_verifier
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.covered_of_empty
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.opened_empty_run_covered
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.openedVerifier_forget
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.opened_scheme_enforced
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.laneOpened_accepts
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.laneOpened_enforced
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.commit_zero
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.laneOpened_empty
#audit_axioms ProtogaLattice.Exec.TwoSlot.Coverage.laneOpened_depth_zero
