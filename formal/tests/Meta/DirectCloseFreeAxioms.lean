import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairPath
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFree
import tests.Meta.AxiomAudit

/-! # Axiom audit for the paths of a game, the main sum-check on two committed tables along a
path, and the game whose first committed table is any table -/

#audit_axioms ProtogaLattice.Compression.Game.Path.node_pos
#audit_axioms ProtogaLattice.Compression.Game.Path.result_unbind
#audit_axioms ProtogaLattice.Compression.Game.Ends.result
#audit_axioms ProtogaLattice.Compression.Game.sumcheckRun_point
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mle_block
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mle_cover
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mle_onCells_cover
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairEnd_point
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairMainGame_result
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.pairMainGame_reads
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.Free.weighted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.Free.junk_weight
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.Free.on_cells
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Groups.Free.off_cells
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeArgument_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeArgument_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.free_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.free_real_sound
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeArgument_complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeGame_complete_coins
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.free_moved_complete_coins
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freeGame_order
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.game_order
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.freePlay_accepted
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.free_walk_anchored
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.free_restores_le_add_on
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.Solved.free_extraction_at_on
