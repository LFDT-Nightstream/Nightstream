import ProtogaLattice.Proofs.Transcript.HashTree.Complete
import ProtogaLattice.Proofs.Transcript.HashTree.Reader
import tests.Meta.AxiomAudit

/-! # Axiom audit for the hash tree on the sponge and its straight-line reader -/

#audit_axioms ProtogaLattice.RoK.Duplex.unflat_flat
#audit_axioms ProtogaLattice.RoK.HashTree.pathDigest_openPath
#audit_axioms ProtogaLattice.RoK.HashTree.verifies_openPath
#audit_axioms ProtogaLattice.RoK.HashTree.map_fst_openPath
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.run_pathDigestM
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.verifiesOn_openOn
#audit_axioms ProtogaLattice.RoK.HashTree.mem_chainsUpTo
