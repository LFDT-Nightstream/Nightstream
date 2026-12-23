import ProtogaLattice.Proofs.Accumulation.Hash.PolyFn
import tests.Meta.AxiomAudit

/-! # Axiom audit for the round functions of the two sum-checks of hash-based accumulation -/

#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.mono
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.const
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.id
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.add
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.neg
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.sub
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.mul
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.const_mul
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.mul_const
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.sum
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.prod
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.prod_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.comp_affine
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.aeval
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.roundPoly_natDegree_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.roundPoly_eval
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.eq_of_agree
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.card_agree_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.density_agree_le
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.PolyFn.agree_eq_zeros
