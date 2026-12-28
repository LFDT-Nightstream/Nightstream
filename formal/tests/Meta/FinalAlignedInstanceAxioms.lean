import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedCodec
import tests.Meta.AxiomAudit

/-! # Axiom audit for the chain to an instance of the milestone for the final register -/

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.publicSplitSumcheck_codable
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.publicPairMainGame_codable
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.publicSolvedSplitGame_codable
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.Blind.finite_sized
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.argued_codable
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_real_codable
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Argued.fine_exists_codec
