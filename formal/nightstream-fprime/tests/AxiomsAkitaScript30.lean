import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Script30

/-! Axiom audits for the stage script of `key30.aks` (`Replay/StageScript.lean`,
`Replay/Script30.lean`) and for the facts of a work at an index that it uses
(`Replay/CausalTrace.lean`, `Replay/StageReadings.lean`, `Replay/DigestFree.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eq_map_getD
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.digest_causal
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.work_lt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.work_mono
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.exists_last
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.work_le_last
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.work_bits
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.bits_of_scripted
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.terminal_last
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.work_answer
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.stage_unique
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.bytes_late
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.digest_late
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.Closed.script
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.end30_w26
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.end30_w27
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.end30_of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.closed30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.table30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifierRun_bound30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifierRun_asked30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eventsBefore_parts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eventsBefore_read
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.workAt_squeeze
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.workAt_passed
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.drawAt_squeeze
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eventsBefore_split
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eventsBefore_ne
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.work_of_scripted
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.erased_free
