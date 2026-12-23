import ProtogaLattice.Proofs.Transcript.Code.AgreementPairs
import ProtogaLattice.Proofs.Accumulation.Hash.BaseWord
import tests.Meta.AxiomAudit

/-! # Axiom audit for the agreement lemmas of the accumulation step's knowledge soundness -/

#audit_axioms ProtogaLattice.RoK.Code.sum_pairGen
#audit_axioms ProtogaLattice.RoK.Code.MutualCorrelatedAgreement.families_le
#audit_axioms ProtogaLattice.RoK.Code.MutualCorrelatedAgreement.pairs_le
#audit_axioms ProtogaLattice.RoK.Code.exists_agree_of_not_agreementFails
#audit_axioms ProtogaLattice.RoK.Code.not_agreementFails_pair
#audit_axioms ProtogaLattice.RoK.Code.eq_of_agree_of_card_compl_lt
#audit_axioms ProtogaLattice.RoK.Code.exists_pair_of_not_agreementFails
#audit_axioms ProtogaLattice.RoK.Code.exists_interleave_of_not_agreementFails
#audit_axioms ProtogaLattice.RoK.Code.exists_interleave_pair_of_not_agreementFails
#audit_axioms ProtogaLattice.RoK.Code.exists_algebraMap_leftInverse
#audit_axioms ProtogaLattice.RoK.Code.hammingDist_liftWord
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.eq_liftWord_of_hammingDist_lt
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.exists_msg_of_hammingDist_lt
#audit_axioms ProtogaLattice.RoK.Code.LinearCode.liftWord_msg_injective
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.exists_freshWord_of_hammingDist_lt
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.freshWord_extend_injective
