import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundWire

/-! Axiom audits for declarations of `Replay/SoundWire.lean`, `Replay/SoundBase.lean`. -/

#audit_axioms NightstreamFPrime.Spec.RandomOracle.OracleComp.run_map
#audit_axioms NightstreamFPrime.Spec.RandomOracle.OracleComp.queries_map
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.answered_of_trace
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.wireAddress_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.path_parts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.final_length
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.final_wire
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.final_reply
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.logTable_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.messagesOf_decoded
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.recordOf_listed
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.withOracles_reideal
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Public.reideal_reideal
