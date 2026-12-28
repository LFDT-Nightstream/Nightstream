import ProtogaLattice.Proofs.Compression.Commit.Embed
import ProtogaLattice.Proofs.Compression.Commit.TableReader
import tests.Meta.AxiomAudit

/-! # Axiom audit for the maps of game trees and the instance of the final composition -/

#audit_axioms ProtogaLattice.Compression.Game.Drawn.into_of_not_isDraw
#audit_axioms ProtogaLattice.Compression.Game.Pos.Answered.mono
#audit_axioms ProtogaLattice.Compression.Game.follow_answered
#audit_axioms ProtogaLattice.Compression.Game.Emb.prob_into_le
#audit_axioms ProtogaLattice.Compression.Game.Emb.entry_mem
#audit_axioms ProtogaLattice.Compression.Game.Emb.walk_pos
#audit_axioms ProtogaLattice.Compression.Game.Restorer.AtMost.along
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Names.memo
#audit_axioms ProtogaLattice.Compression.Game.Emb.prob_replay_fresh_le private_in ProtogaLattice.Proofs.Compression.Commit.Embed
#audit_axioms ProtogaLattice.Compression.Game.Emb.prob_replay_le
#audit_axioms ProtogaLattice.Compression.Game.plain_densityLe
#audit_axioms ProtogaLattice.Compression.Game.plain_avoids
#audit_axioms ProtogaLattice.Compression.Game.Emb.plain_live
#audit_axioms ProtogaLattice.Compression.Game.Emb.plain_result
#audit_axioms ProtogaLattice.Compression.Game.Emb.ite_live
#audit_axioms ProtogaLattice.Compression.Game.Emb.ite_result_pos
#audit_axioms ProtogaLattice.Compression.Game.Emb.ite_result_neg
#audit_axioms ProtogaLattice.Compression.Game.StageCostLe.densityLe
#audit_axioms ProtogaLattice.Compression.CommitProtocol.audit_live
#audit_axioms ProtogaLattice.Compression.CommitProtocol.checked_avoids
#audit_axioms ProtogaLattice.Compression.CommitProtocol.checked_densityLe
#audit_axioms ProtogaLattice.Compression.CommitProtocol.audit_result
#audit_axioms ProtogaLattice.Compression.Game.Restorer.names_of_forall
#audit_axioms ProtogaLattice.Compression.share_le_of_prob
#audit_axioms ProtogaLattice.Compression.Committed.prob_unexplained_le
#audit_axioms ProtogaLattice.Compression.two_checkpoint_opening_of_reads
