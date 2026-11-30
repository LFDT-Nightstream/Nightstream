import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Members30
import NightstreamFPrime.Export.BoundedDepth.FinalKey30Sound

/-! Axiom audits for the members of the recording prover for a family of statements with distinct
sessions, the instance for a row of `key30.aks` (`Replay/Members30.lean`), and the law of the
joined table of the final verifier (`Export/BoundedDepth/FinalKey30Sound.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.bytesMsg_inj
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.eventsAt_channel
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.sessionEvent_eventsAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.sessionMember_member
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.sessionMember_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pageMember30_page
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_sound30Family
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pairSession30_short
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pair30_sessions
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pair30_statements
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pair30_guard
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pairMembers30_member
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.overlayOn_at
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.overlayOn_outside
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.expect_extendOn
#audit_axioms NightstreamFPrime.Export.BoundedDepth.FinalKey30.expect_graft
