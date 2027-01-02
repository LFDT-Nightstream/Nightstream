import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinWire
import tests.Meta.AxiomAudit

/-! # Axiom audit for the lengths of the direct close's proof string -/

#audit_axioms ProtogaLattice.RoK.Duplex.absorbCalls_le
#audit_axioms ProtogaLattice.RoK.Duplex.squeezeCalls_le
#audit_axioms ProtogaLattice.Compression.Game.WireLe.mono
#audit_axioms ProtogaLattice.Compression.Game.WireLe.bind
#audit_axioms ProtogaLattice.Compression.Game.WireLe.finiteRecv
#audit_axioms ProtogaLattice.Compression.Game.WireLe.powerDraws
#audit_axioms ProtogaLattice.Compression.Game.WireLe.exists_codec
#audit_axioms ProtogaLattice.Compression.Game.WireLe.draw_of
#audit_axioms ProtogaLattice.Compression.Game.WireLe.recv_of
#audit_axioms ProtogaLattice.Compression.Game.WireLe.codedSumcheck
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.card_vector_pow
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.wireLe_compactMainGame
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.wireLe_sharedGame
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.wireLe_game
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_finiteRecv
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.game_powerDraws
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.exists_codec
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.card_option_vector_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Lengths.restrict
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Lengths.restrict_vectors
