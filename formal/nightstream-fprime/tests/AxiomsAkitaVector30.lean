import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Vector30

/-! Axiom audits for the byte verifier that reads the setup array of the public input and for its
one inequality with the Module-SIS term for `key30.aks` (`Replay/VerifierRun.lean`,
`Replay/SoundGame.lean`, `Replay/SoundReads.lean`, `Replay/Sound30.lean`, `Replay/Output30.lean`,
`Replay/Knowledge30.lean`, `Replay/Vector30.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_eq_open
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_accept_iff
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openGame
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Model.openAccepted
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openGame30_law
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_sound30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_sound30_real
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_output30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.breakOpen30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_knowledge30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_knowledge30_real
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.wordAt
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.wordsOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.wordAt_row
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.ringOf_wordsOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.payloadWords
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.payloadOf_words
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.setupRows30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.payloadOf_setupRows30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Public.registered
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.registered30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Public.withSetup
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.withSetup_kept
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.withSetup_facts
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.expect_four
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Coins30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.instFintypeCoins30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Lost30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.Broken30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.broken30_solved
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openFinder30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_uniform30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.long_equiv
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.StreamIndex
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.streamIndex_nonempty
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.streamsOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.paged_streamsOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.sum_streams
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.paged_streams_le
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.streamsFinder
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.event_streams
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.streams_of_each
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.streams_of_each_add
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.breakFinder30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.break30_paged
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.lost30_eachOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.lost30_each
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.openStreamsFinder30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyOpen_paged30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.uniform30_guard
