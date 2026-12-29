import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseAccumulated
import tests.Meta.AxiomAudit

/-! # Axiom audit for the accumulator digests of a claim whose extraction is a history, and for
the declared word of the game on any first table -/

#audit_axioms ProtogaLattice.Protocols.TwoSlot.accumulated_mono
#audit_axioms ProtogaLattice.Protocols.TwoSlot.afterFolds_light
#audit_axioms ProtogaLattice.Protocols.TwoSlot.accumulated_early
#audit_axioms ProtogaLattice.Protocols.TwoSlot.afterFolds_65
#audit_axioms ProtogaLattice.Protocols.TwoSlot.accumulated_light
#audit_axioms ProtogaLattice.Protocols.TwoSlot.accumulated_light_iff
#audit_axioms ProtogaLattice.Protocols.TwoSlot.foldsFrom_afterFolds
#audit_axioms ProtogaLattice.Protocols.TwoSlot.afterFolds_4290
#audit_axioms ProtogaLattice.Protocols.TwoSlot.accumulated_refresh
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.back_ne_history
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.hacc_step
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.walk_accumulated
#audit_axioms ProtogaLattice.Protocols.IVC.IdealScheme.directExtraction_accumulated
#audit_axioms ProtogaLattice.Protocols.IVC.coinExtractionOf_accumulated
#audit_axioms ProtogaLattice.Protocols.IVC.coinClose_accumulated_trace
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.hacc_default
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.Accumulated.light
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.Accumulated.refresh
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.Accumulated.early
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.Accumulated.first
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.coinClose_settled_trace
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.ExtractionSettled.collision_of_absent
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.anchored_settlement_share_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.anchored_settlement_knowledge
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.free_settlement_at_on
