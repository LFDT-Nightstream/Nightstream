import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStagePage
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDigest

/-! Axiom audits for the readings of two transcripts with the same answers
(`Replay/JoinStagePage.lean`) and for the bytes of a key that no operation writes
(`Replay/StageDigest.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix.views_of_replies
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Tier.Agrees.congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stateBefore_bytes
