import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRuns
import tests.Meta.AxiomAudit

/-!
# Variant R: the runs of draws of the direct close's game, audited

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1. The axiom audit
of `Proofs.Compression.Game.DrawRuns` and `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRuns`: the
game of the direct close with drawn positions has runs of at most six draws, and six is the least
such bound when both messages exist.
-/

#audit_axioms ProtogaLattice.Compression.Game.RunsLe.bind
#audit_axioms ProtogaLattice.Compression.Game.runsLe_codedSumcheck
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.runsLe_compactMainGame
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.runsLe_sharedGame
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.argument_runsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_runsLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_not_runsLe_five
