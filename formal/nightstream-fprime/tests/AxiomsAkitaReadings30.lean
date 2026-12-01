import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Reads30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Readings30
import NightstreamFPrime.Spec.Compression.Akita.Replay.Readings30Agrees

/-! Axiom audits for the readings of the notes and of the stages of `key30.aks`
(`Replay/Reads30.lean`, `Replay/Readings30.lean`, `Replay/Readings30Agrees.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rootClaimIn30_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.rootClaimIn30_payload
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.offValueIn_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.offPointIn_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.offClaimIn_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.offClaimIn_payload
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.packClaimIn_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.packClaimIn_payload
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.state30_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.partials30_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.terminalStatementIn30_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.note30_value
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.note30_point
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.reads30_fused
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.reads30_last
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.noteAt30_reads
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Stages.FoldReads.decoded
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Script.base_at
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.FoldAt.reads_on
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.FoldsAt.reads_on
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.exists_coupled
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Blocks30.card_phi
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Blocks30.Apart.sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.blocks30_guard
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.readings30_of_coupled
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.readings30_field
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.exists_readings30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.key30RootGroup_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.key30Group₁_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.first30_le
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Tier.agrees_of_reads30
