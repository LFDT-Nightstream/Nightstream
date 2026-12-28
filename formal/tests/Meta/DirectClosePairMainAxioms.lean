import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolvedMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseAlignedOutput
import tests.Meta.AxiomAudit

/-! # Axiom audit for the main sum-check on two committed tables and the committed tables of
each aligned map -/

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mergeTable_mul
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mergeTable_early
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mergeTable_late
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mle_blocks
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pair_truth_nil
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pair_truth_final
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairComb_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairMainGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairMainGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairMainGame_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.table_early
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.table_late
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.earlyCell_swapped
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.pointGroups_group_off
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.pointGroups_main_free
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.AlignedMap.blockAt_apart
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.AlignedMap.blocks_hold
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.AlignedMap.committed_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.AlignedMap.bytes_eq
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.alignedMap_at_measurement
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.alignedMap_format_bound
