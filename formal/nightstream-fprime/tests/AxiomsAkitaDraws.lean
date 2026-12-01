import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDrawsGuard

/-! Axiom audits for the draws of the paths and of the stages of the opening
(`Replay/StageDraws.lean`, `Replay/StageDrawsAgrees.lean`, `Replay/StageDrawsGuard.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.draws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.draws_nil
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.draws_draw
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.draws_recv
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.draws_append
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.samples_of_draws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.key
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.count
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.index
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.Space
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.read
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.value
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.move
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.move_first
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Draw.value_eq_read
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.roundDraws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tensorDraws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.closingDraws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.lastDraws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stageDraws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pathDraws
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.draws_plainPath
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.draws_eqCodePath
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.roundsFrom_moves
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.draws_tensorAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.draws_closingAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.draws_lastAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.draws_treeFull
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.draws_pathAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Root.weights_of_reply
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.draws_of_samples
