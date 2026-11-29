import tests.AxiomAudit
import NightstreamFPrime.Spec.Compression.Akita.Replay.Uniform30

/-! Axiom audits for the knowledge form of the bound of the byte verifier for `key30.aks` and for
the solutions of Module-SIS of its extractor (`Replay/Knowledge30.lean`,
`Replay/Break30.lean`, `Replay/Uniform30.lean`). -/

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.indicator_knowledge
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.indicator_real
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_knowledge30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.verifyProof_knowledge30_real
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Setup.view_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Setup.shared_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.PathKey.shared_of_agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Key.shared_of_agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.OpeningKey.shared_of_agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Batch.OpenKey.shared_of_agree
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.cell_flatOf
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.matrixOf_shared
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.reach30_fits
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.cell_prefix30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.reach30_le
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.agree30
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tower30_keys
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tower30_solved
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.break30_solved
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pagesFrom_cons
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pagesFrom_append
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pagesFrom_congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pagesFrom_grow
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.expand_pages
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.expand_prefix
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.setupFor_sealed
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.fold30_reach
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.reach30_pages
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.terminal30_reach
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.coherent30_of_expand
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.setupFor_get
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.coherent30_of_setup
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Setup.Solved.congr
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Setup.finderOf_isSome
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Setup.event_setup
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.size_withVector
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.get_withVector
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.cell_withVector
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.tower30_solved_vector
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.break30_uniform
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.paged_expect_le
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.pages30_large
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.break30_paged
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Replay.break30_expanded
