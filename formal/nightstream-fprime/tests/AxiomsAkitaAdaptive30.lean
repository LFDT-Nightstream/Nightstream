import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Real30

/-! Axiom audits for the adaptive statement of the byte verifier of `key30.aks`: the members
`Paged.Members` of the recording prover (`Replay/SoundDeps.lean`), the forms of the game layer for
an adversary that gives its statement with its bytes (`Replay/SoundGame.lean` to
`Replay/SoundBound.lean`), and the key30 forms (`Replay/Model30.lean`, `Replay/Sound30.lean`,
`Replay/Output30.lean`, `Replay/Knowledge30.lean`, `Replay/Vector30.lean`, `Replay/Real30.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.resolveAt_first
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Script.bits_of_ops
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.Members.ops
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.Members.scripted
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.resolveOf_const
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.bits_member
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.erased_member
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.resolveOf_local
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.resolveOf_back
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.gameOf_eval
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.gameOf_trace
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openGame_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Script.gameOf_bound
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.simulateOf_law
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.gameOf_law
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.oracleOf_law
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.wires_eq_wiresOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.closedProverOf_run
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.closedProver_eq
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Script.positions_eq_positionsOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Script.positionsOf_inl
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Script.positionsOf_alike
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.positionsOf_hit
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.record_of_freshOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.chain_card_le
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.chain_trim
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.positionsOf_dep
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.positionsOf_chain
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.resolveOf_dep
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Paged.resolveOf_chain
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.gameOf_queried
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.entry_of_freshOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.scripted_of_acceptedOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.acceptedOf_iff
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.seenOf_entry
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.seenOf_run
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.closedGameOf_law
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.reads_of_goodOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.boundFor_const
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.fits_of_member
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.bad_closed_leOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.closedProverOf_spread
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.guardedOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.soundOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.sound_realOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Blocks30.accepts_restated
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Hyp30.restated
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_bound30_restated
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.bound30_for
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openGame30_lawOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_sound30Of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_sound30Of_real
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_output30Of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_knowledge30Of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_knowledge30Of_real
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.broken30_solvedOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_uniform30Of
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.broken30_termOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.real30_eachOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_uniform30Of_real
