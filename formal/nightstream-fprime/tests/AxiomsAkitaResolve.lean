import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Resolve

/-! Axiom audits for the address of the model for the events of the sponge
(`Replay/Resolve.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.bytesOf_append
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.flatten_inj
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.bytesOf_foldl
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.toList_foldl
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.size_foldl
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.digestInput
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.fieldDigest_input
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.digestInput_inj
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.canonical_inj
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eInput
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.ringDigest_input
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eInput_injective
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tInput
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rowsDigestOf_input
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tInput_inj
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rowsOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rowsOf_rowsOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rowsOf_of_input
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stateOf_rows
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tBlockAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eBlockAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tFound
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eFound
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tFound_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eFound_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tFound_mono
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.eFound_mono
