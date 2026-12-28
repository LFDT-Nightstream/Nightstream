import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairPath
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
