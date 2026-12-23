import ProtogaLattice.Proofs.Transcript.HashTree.Extract
import tests.Meta.AxiomAudit

/-! # Axiom audit for the hash tree on the sponge and its straight-line reader -/

#audit_axioms ProtogaLattice.RoK.Duplex.unflat_flat
#audit_axioms ProtogaLattice.RoK.HashTree.pathDigest_openPath
#audit_axioms ProtogaLattice.RoK.HashTree.verifies_openPath
#audit_axioms ProtogaLattice.RoK.HashTree.map_fst_openPath
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.run_pathDigestM
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.verifiesOn_openOn
#audit_axioms ProtogaLattice.RoK.HashTree.mem_chainsUpTo
#audit_axioms ProtogaLattice.RoK.OracleComp.length_trace_le
#audit_axioms ProtogaLattice.RoK.Duplex.squeeze_of_room
#audit_axioms ProtogaLattice.RoK.Duplex.squeeze_of_full
#audit_axioms ProtogaLattice.RoK.Duplex.buffered_addAt
#audit_axioms ProtogaLattice.RoK.Duplex.ofFn_of_buffered
#audit_axioms ProtogaLattice.RoK.Duplex.foldlM_absorbOne_of_room
#audit_axioms ProtogaLattice.RoK.Duplex.absorb_blocks
#audit_axioms ProtogaLattice.RoK.Duplex.hash_anatomy
#audit_axioms ProtogaLattice.RoK.traceEscapes_mono
#audit_axioms ProtogaLattice.RoK.btChain_roots_mono
#audit_axioms ProtogaLattice.RoK.lookup_of_mem
#audit_axioms ProtogaLattice.RoK.HashTree.digestsUnique_nil
#audit_axioms ProtogaLattice.RoK.HashTree.digestsUnique_cons_of_mem
#audit_axioms ProtogaLattice.RoK.HashTree.digestsUnique_cons_newOut
#audit_axioms ProtogaLattice.RoK.HashTree.digestsUnique_cons_newIn
#audit_axioms ProtogaLattice.RoK.HashTree.digest_ne_of_not_mem_digEsc
#audit_axioms ProtogaLattice.RoK.HashTree.digestsUnique_known
#audit_axioms ProtogaLattice.RoK.HashTree.getD_take_of_lt
#audit_axioms ProtogaLattice.RoK.HashTree.hashVec_anatomy
#audit_axioms ProtogaLattice.RoK.HashTree.readVec_hashVec
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.read_pathDigestM
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.readTree_eq_of_verifiesOn
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.leaf_unique_of_verifiesOn
