import ProtogaLattice.Foundations.Ring.Rq.Basic
import ProtogaLattice.Spec.Parameters.Modulus
import ProtogaLattice.Spec.CCS.Encoding.Coeff
import ProtogaLattice.Proofs.Folding.Range.Nega
import ProtogaLattice.Spec.Folding.V1.Step
import tests.Meta.AxiomAudit

/-!
# DR-010: a CCS over `F_q`, its public columns and its fresh witnesses

Decision records: `paper/decisions/DR-010-field-circuits-ccs-linearization.md`,
`paper/decisions/DR-022-field-ring.md` and
`paper/decisions/DR-014-public-state-linked-runs.md`. Each `def … : Prop` states one claim, and
the `theorem` after it proves it from the library (`Spec/CCS/`, `Spec.CCS.Encoding.Public`,
`Spec.CCS.Encoding.Coeff`). v1's step reads the CCS through DR-015's merged front end
(`tests/V1/MergedFrontEnd.lean`).

* `NaiveEmbeddingUnsound` is ERR-PGL-018 at a toy size of v1's ring shape (`N = 2`). Over `ℤ_3`,
  `2` has no square root, but in `ℤ_3[X]/(X^2 + 1)` the element `X` squares to `2`;
  `#guard` checks it on the executable ring. So the constraint `x^2 − 2 = 0`, embedded naively as
  one ring element per value, has a ring solution and no field solution.
  `paper/checks/field_embedding.py` checks the same at v1's ring.
* `CCSPublicBridge`: the CCS without its public cells (`priv P`) and the CCS whose constant column
  absorbs them (`inst P x`) keep the terms; for `z_0 = 1`, `inst P x`'s evaluations are `priv P`'s
  plus the verifier's term `pubEval`, and `inst P x` holds for `z` exactly when the CCS holds for
  `z` with `z_P = x`. At `P = ∅` all three are the CCS itself.
* `CCSHonestWitness`: over `q = 2^64 − 59` with `X^64 + 1`, every solution of a CCS over `ℤ_q`
  with `z_0 = 1` and `z_P = x` is the decoding of a fresh input with bound `1`, its balanced
  ternary digits (`q/2 ≤ ∑_{i<64} 3^i`), so the relation the step extracts into is not vacuous.
-/

namespace ProtogaLattice.Tests.CCSStep

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Exec ProtogaLattice.Params
open scoped Matrix

/-- ERR-PGL-018 at a toy size: `x^2 = 2` has no solution in `ℤ_3`, while in `ℤ_3[X]/(X^2 + 1)`,
where `(a + bX)^2 = (a^2 − b^2) + 2ab X`, it has the solution `X`. -/
def NaiveEmbeddingUnsound : Prop :=
  (∀ c : ZMod 3, c * c ≠ 2) ∧ (0 * 0 - 1 * 1 : ZMod 3) = 2 ∧ (2 * 0 * 1 : ZMod 3) = 0

theorem naiveEmbeddingUnsound : NaiveEmbeddingUnsound :=
  ⟨by decide, by decide, by decide⟩

-- The executable ring agrees: `X^2 = 2` in `RqC 3 2`, that is `ℤ_3[X]/(X^2 + 1)`.
#guard (RqC.ofFn ![0, 1] : RqC 3 2) * RqC.ofFn ![0, 1] == RqC.ofFn ![2, 0]

/-- DR-014's public columns over any field `K` and extension `E`, for every set `P` of public
columns and values `x`. The CCS without its public cells (`priv P`) and the CCS whose constant
column absorbs them (`inst P x`) keep the CCS's terms, so its degree. For `z` with `z_0 = 1`,
`\widetilde{M^x_l z}(u) = \widetilde{M^{priv}_l z}(u) + pubEval P x l u`, and `inst P x` holds for
`z` exactly when the CCS holds for `z` with `z_P = x`. With no public column, `priv` and
`pubSubst` are the identity and `pubEval` is `0`. -/
def CCSPublicBridge : Prop :=
  ∀ (K E : Type) [Field K] [Field E] [Algebra K E] (ℓn ℓz s : ℕ) (C : FieldCCS K ℓn ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → K),
    (C.priv P).terms = C.terms ∧ (C.inst P x).terms = C.terms ∧
      (C.priv P).degree = C.degree ∧ (C.inst P x).degree = C.degree ∧
      (∀ z : (Fin ℓz → Bool) → K, z (fun _ => false) = 1 →
        (∀ (l : Fin s) (u : Fin ℓn → E), eval u (mle ((C.inst P x).mulVec l z)) =
          eval u (mle ((C.priv P).mulVec l z)) + C.pubEval P x l u) ∧
        ((C.inst P x).Sat z ↔ C.Sat (pubSubst P x z))) ∧
      C.priv ∅ = C ∧ (∀ z, pubSubst ∅ x z = z) ∧
      ∀ (l : Fin s) (u : Fin ℓn → E), C.pubEval ∅ x l u = 0

theorem ccsPublicBridge : CCSPublicBridge := fun _ _ _ _ _ _ _ _ C P x =>
  ⟨C.priv_terms P, C.inst_terms P x, C.degree_priv P, C.degree_inst P x,
    fun _ hz => ⟨fun l u => C.eval_mle_inst P x hz l u, C.inst_sat_iff P x hz⟩,
    C.priv_empty, fun z => pubSubst_empty x z, fun l u => C.pubEval_empty x l u⟩

/-- The relation is not vacuous over `2^64 − 59` and `X^64 + 1`: every solution of a CCS over
`ℤ_q` with `z_0 = 1` and `z_P = x` is the decoding of a fresh input of `CCSFreshRelCoeff` with
bound `1`, for any key `A`. -/
def CCSHonestWitness : Prop :=
  ∀ (ℓz n' : ℕ) (pos : (Fin ℓz → Bool) ≃ Fin n') (κ ℓn s : ℕ)
    (A : Matrix (Fin κ) (Fin n') (NegaQ v1Modulus 64))
    (cs : FieldCCS (ZMod v1Modulus) ℓn ℓz s) (P : Finset (Fin ℓz → Bool))
    (x z : (Fin ℓz → Bool) → ZMod v1Modulus),
    z (fun _ => false) = 1 → (∀ c ∈ P, z c = x c) → cs.Sat z →
    ∃ w, decodeCoeff (negaCoeffRep v1Modulus 64) pos w = z ∧
      CCSFreshRelCoeff (negaCoeffRep v1Modulus 64) pos (negaNorm v1Modulus 64) A cs P
        x 1 (A *ᵥ w) w

theorem ccsHonestWitness : CCSHonestWitness := by
  intro _ _ pos _ _ _ A cs P x _ hz hx hsat
  exact exists_ccsFreshCoeff _ pos negaNorm_norm_le_iff
    (by norm_num [v1Modulus, sum_range_succ]) A cs P x hz hx hsat

/-! ## Axiom audit: targets and every library theorem of `Spec/CCS/`, `Spec.CCS.Encoding.Public`
and `Spec.CCS.Encoding.Coeff` -/

#audit_axioms ProtogaLattice.Tests.CCSStep.naiveEmbeddingUnsound
#audit_axioms ProtogaLattice.Tests.CCSStep.ccsPublicBridge
#audit_axioms ProtogaLattice.Tests.CCSStep.ccsHonestWitness
-- Protocols.CCS
#audit_axioms ProtogaLattice.Protocols.degreeOf_list_prod_le
#audit_axioms ProtogaLattice.Protocols.degreeOf_list_sum_le
#audit_axioms ProtogaLattice.Protocols.le_foldr_max
#audit_axioms ProtogaLattice.Protocols.FieldCCS.eval_poly
#audit_axioms ProtogaLattice.Protocols.FieldCCS.eval_cube_poly
#audit_axioms ProtogaLattice.Protocols.FieldCCS.degreeOf_poly_le
#audit_axioms ProtogaLattice.Protocols.eval_eqCoordAt
#audit_axioms ProtogaLattice.Protocols.totalDegree_eqCoordAt_le
#audit_axioms ProtogaLattice.Protocols.step_complete_from
#audit_axioms ProtogaLattice.Protocols.step_sound_to
-- Spec.CCS.Encoding.Public
#audit_axioms ProtogaLattice.Protocols.pubSubst_empty
#audit_axioms ProtogaLattice.Protocols.pubSubst_of_eqOn
#audit_axioms ProtogaLattice.Protocols.FieldCCS.priv_terms
#audit_axioms ProtogaLattice.Protocols.FieldCCS.inst_terms
#audit_axioms ProtogaLattice.Protocols.FieldCCS.degree_priv
#audit_axioms ProtogaLattice.Protocols.FieldCCS.degree_inst
#audit_axioms ProtogaLattice.Protocols.FieldCCS.mulVec_pubSubst
#audit_axioms ProtogaLattice.Protocols.FieldCCS.mulVec_inst
#audit_axioms ProtogaLattice.Protocols.FieldCCS.eval_mle_inst
#audit_axioms ProtogaLattice.Protocols.FieldCCS.inst_sat_iff
#audit_axioms ProtogaLattice.Protocols.FieldCCS.priv_empty
#audit_axioms ProtogaLattice.Protocols.FieldCCS.pubEval_empty
-- Spec.CCS.Encoding.Coeff
#audit_axioms ProtogaLattice.Protocols.thetaCoeff_apply
#audit_axioms ProtogaLattice.Protocols.thetaCoeff_algebraMap_mul
#audit_axioms ProtogaLattice.Protocols.thetaCoeff_one
#audit_axioms ProtogaLattice.Protocols.decodeCoeff_zero
#audit_axioms ProtogaLattice.Protocols.decodeCoeff_of_ne
#audit_axioms ProtogaLattice.Protocols.thetaCoeff_eq_sum
#audit_axioms ProtogaLattice.Protocols.exists_encodeCoeff
#audit_axioms ProtogaLattice.Protocols.eval_ringValPolyCoeff
#audit_axioms ProtogaLattice.Protocols.totalDegree_ringValPolyCoeff_le
#audit_axioms ProtogaLattice.Protocols.exists_ccsFreshCoeff

end ProtogaLattice.Tests.CCSStep
