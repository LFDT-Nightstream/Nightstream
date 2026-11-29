import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Output30

/-! Axiom audits for the output of the extractor of the byte verifier for `key30.aks`
(`Replay/Output30.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rootPlace30_of_length
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stagePage30_statement
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.opensAt_const
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_output30
