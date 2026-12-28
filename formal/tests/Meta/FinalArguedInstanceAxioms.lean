import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaimEnds
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedClear
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalArguedTruncated
import tests.Meta.AxiomAudit

/-! # Axiom audit for the truncated-table instance around any argument with public rounds -/

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ends_true
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.publicPairMainGame_ends
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairTest_congr
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.publicSolvedSplitGame_ends
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.solvedTest_congr
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.clearArgue_accepts_iff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.clearArgue_rejects_absent
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_clear_argueComplete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_clear_final_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.commit₁_lift
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.commit₂_lift
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.argue_accepts
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.fine_argueComplete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.branch_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.rest_ends
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.branch_reads
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.rest_reads
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.Truncation.fine_reads
