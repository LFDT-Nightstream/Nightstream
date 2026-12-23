import ProtogaLattice.Proofs.Transcript.HashTree.StableBound
import ProtogaLattice.Proofs.Transcript.Duplex.MultiBlock
import tests.Meta.AxiomAudit

/-! # Axiom audit for the permutation-model groundwork of the Fiat-Shamir compilation -/

#audit_axioms ProtogaLattice.RoK.not_btChain_cons_newIn
#audit_axioms ProtogaLattice.RoK.forward_fresh_of_btChain
#audit_axioms ProtogaLattice.RoK.mem_or_fresh_of_btChain
#audit_axioms ProtogaLattice.RoK.OracleComp.Ensures.run
#audit_axioms ProtogaLattice.RoK.HashTree.readVec_mono
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.read_mono
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.readTree_append_of_eq_some
#audit_axioms ProtogaLattice.RoK.HashTree.chainBase_eq_or_mem
#audit_axioms ProtogaLattice.RoK.HashTree.reverse_chainBlocks
#audit_axioms ProtogaLattice.RoK.HashTree.mem_of_btChain
#audit_axioms ProtogaLattice.RoK.HashTree.btChain_restrict
#audit_axioms ProtogaLattice.RoK.HashTree.unflat_decodeVec_cons
#audit_axioms ProtogaLattice.RoK.HashTree.readVec_restrict
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.read_restrict
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.readTree_of_append_eq_some
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.readTree_append_eq
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.readWord_append_eq
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.readWord_append_eq_of_opensOn
#audit_axioms ProtogaLattice.RoK.HashTree.card_stableEsc_le
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.permEscapes_of_readWord_append_ne
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.card_readWord_append_ne_le
#audit_axioms ProtogaLattice.RoK.HashTree.SpongeTree.readWord_append_ne_le
#audit_axioms ProtogaLattice.RoK.MultiBlock.fresh_of_separated
#audit_axioms ProtogaLattice.RoK.MultiBlock.card_walk_fresh_le
#audit_axioms ProtogaLattice.RoK.MultiBlock.card_walkRates_mem_le
#audit_axioms ProtogaLattice.RoK.MultiBlock.walkRate_nonneg
#audit_axioms ProtogaLattice.RoK.MultiBlock.coefficient_le_walkRate
#audit_axioms ProtogaLattice.RoK.MultiBlock.card_walkEvent_le
