import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.CompleteCount
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Works
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Terminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.Complete30Levels

/-! Axiom audits for the byte-level completeness of the byte verifier of `key30.aks`: the counter
of the replay and the messages that it reads from the bytes of honest data
(`Replay/CompleteCount.lean`), and theorem B "←" at the works (`Replay/Complete30Works.lean`), at the terminal
(`Replay/Complete30Terminal.lean`) and at the levels 1 to 6 (`Replay/Complete30Levels.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.reads_take_zipIdx
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stateBefore_next
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.reads_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.reads_fun
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.readers_at
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Encode.place_data
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.honest_read
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stateBefore_honest
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Pools
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pools_of_accept
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.index30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.mem30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.nonceIndices30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.nonceIndices30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.nonceIndices30_length
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.works30_of_stepOk
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stepOk30_of_accepts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.works30_of_accepts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Payload30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.payload30_guard
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Digests30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Last30.digests
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.digests30_of_accept
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.drawn30_before
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.last30_of_passed
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.terminal30_of_last
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Tier.runs_of_shows
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.levels30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openingShape30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openings30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openings30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openings30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.opening30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level1
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level2
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level3
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level4
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level5
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.model30_level6
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.level30_ok₁₂
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stepOk_of_model
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.level30_ok₃₆
