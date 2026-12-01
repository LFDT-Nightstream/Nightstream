import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundBase

/-! Axiom audits for the replay with two answer functions of an ideal sponge
(`Replay/SoundBase.lean` and the files that it imports). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.AgreeOn
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.AgreeOn.refl
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.AgreeOn.symm
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.AgreeOn.suffix
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.agreeOn_answerOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Public.reideal
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Public.reideal_self
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Public.withSponge_spongeOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.core_reideal
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.asks_none
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.runFrom_reideal
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.channelStart_reideal
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.stateBefore_reideal
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.Absorbs
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.absorbs_path
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.absorbs_absorb
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.step_absorbs
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Replayer.runFrom_absorbs
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.absorbs_events_trans
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.squeeze_absorbs
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.squeeze_squeezes
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.channelStart_absorbs
