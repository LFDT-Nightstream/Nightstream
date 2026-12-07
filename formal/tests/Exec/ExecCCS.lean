import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# A CCS over `ℤ_q` as an executable reference: satisfaction, θ, the encoding and the public state

DR-010 (`paper/decisions/DR-010-field-circuits-ccs-linearization.md`) states the application as a
CCS over `ℤ_q` and encodes each value as one ring element of balanced ternary digits; DR-015's
merged sum-check reads it (`tests/Exec/ExecFiatShamir.lean`). Each `def … : Prop` states one claim
and the `theorem` after it proves it from the library (`Exec.CCS`). As in
`tests/Exec/ExecFold.lean`, the targets name the executable definitions they are about;
`tests/V1/CCSStep.lean` states the spec's.

* `SatCIff`: the executable CCS check is the spec's `FieldCCS.Sat`.
* `EncodeDecode`: the executable decoding is the spec's `decodeCoeff` over v1's ring
  `ℤ_q[X]/(X^μ + 1)`; the honest encoding of a solution with `z_0 = 1` decodes to it, and
  its coefficients are in `{−1, 0, 1}` when `q/2 ≤ ∑_{i<μ} 3^i`.
* `PublicStateIsSpec`: DR-014's public state through `toSpec`. The verifier's term `pubValC` is
  the spec's `pubEval` on the public columns and values, the private CCS (`privCCS`) is the spec's
  `priv`, and at state width `0` the private CCS is the CCS.

`#guard` runs over v1's field and ring (`q = 2^64 − 59`, `X^64 + 1`): θ on a monomial,
the encoding of values up to `q − 1` decodes back with ternary coefficients, the two values of
largest centred size, `±(q − 1)/2`, need 41 digits and leave the other 23 zero, and a CCS of two
values that asks each to be a bit holds exactly on bits.
-/

namespace ProtogaLattice.Tests.ExecCCS

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Exec
open scoped Matrix

/-! ## The CCS and the encoding -/

/-- The executable CCS check is the spec's, rows and columns read through `binEquiv`. -/
def SatCIff : Prop :=
  ∀ (q ℓn ℓz s : ℕ) [NeZero q] [Fact q.Prime] (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s)
    (z : Fin (2 ^ ℓz) → Fin q), C.satC z = true ↔ C.toSpec.Sat fun b => toZ (z (binEquiv ℓz b))

theorem satCIff : SatCIff := fun _ _ _ _ _ _ C z => FqCCS.satC_iff C z

/-- The executable decoding is the spec's `decodeCoeff`. The honest encoding of `z` with
`z_0 = 1` decodes to `z`, and when `q/2 ≤ ∑_{i<μ} 3^i` its coefficients are in `{−1, 0, 1}`. -/
def EncodeDecode : Prop :=
  (∀ (q μ ℓz : ℕ) [NeZero q] [Fact q.Prime] [NeZero μ] (w : Fin (2 ^ ℓz) → RqC q μ)
    (b : Fin ℓz → Bool),
    toZ (decodeC w (binEquiv ℓz b)) = Protocols.decodeCoeff (negaCoeffRep q μ) (binEquiv ℓz)
      (fun i => RqC.toRq (w i)) b) ∧
  ∀ (q μ ℓz : ℕ) [NeZero q] [NeZero μ] (z : Fin (2 ^ ℓz) → Fin q),
    (∀ b : Fin (2 ^ ℓz), b.val = 0 → z b = 1) →
    decodeC (encodeC (N := μ) z) = z ∧
      (q / 2 ≤ ∑ i ∈ Finset.range μ, 3 ^ i →
        ∀ i, RqC.infNorm (encodeC (N := μ) z i) ≤ 1)

theorem encodeDecode : EncodeDecode :=
  ⟨fun _ _ _ _ _ _ w b => toZ_decodeC w b,
    fun _ _ _ _ _ z hz => ⟨funext (decodeC_encodeC z hz), fun hq i => infNorm_encodeC_le hq z i⟩⟩

/-! ## The public state -/

/-- DR-014's public state through `toSpec`: the verifier's term `P_l(u)` is the spec's `pubEval` at
the CCS's public columns and values, the private CCS is the spec's `priv` at those columns, and at
state width `0` the private CCS is the CCS. -/
def PublicStateIsSpec : Prop :=
  (∀ (q r ℓn ℓz s : ℕ) [Fact q.Prime] [Fact (NonSquare q r)] (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s)
    (x : Fin (C.w + C.w) → Fin q) (u : Fin ℓn → Fq2 q r) (l : Fin s),
    pubValC C x u l = C.toSpec.pubEval C.pubSet (C.pubVals x) l u) ∧
  (∀ (q ℓn ℓz s : ℕ) [Fact q.Prime] (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s),
    (privCCS C).toSpec = C.toSpec.priv C.pubSet) ∧
  ∀ (q n M s : ℕ) [NeZero q] (C : FqCCS q n M s), C.w = 0 → privCCS C = C

theorem publicStateIsSpec : PublicStateIsSpec :=
  ⟨fun _ _ _ _ _ _ _ C x u l => pubValC_eq C x u l, fun _ _ _ _ _ C => toSpec_privCCS C,
    fun _ _ _ _ _ _ h => privCCS_eq_self h⟩

/-! ## Runs over v1's field -/

section V1

open ProtogaLattice.Params

instance : Fact (NonSquare v1Modulus 2) := ⟨nonSquare_v1⟩

instance : NeZero (64 : ℕ) := ⟨by decide⟩

/-- v1's ring `R_q = F_q[X]/(X^64 + 1)`. -/
abbrev R : Type := RqC v1Modulus 64

/-- `F_q`. -/
abbrev F : Type := Fin v1Modulus

/-- Four values: the constant, `q − 1`, `2^63` and `12345`. -/
def zs : Fin (2 ^ 2) → F := ![1, Fin.ofNat _ (v1Modulus - 1), Fin.ofNat _ (2 ^ 63), 12345]

/-- The application: both values are bits, `z_i^2 − z_i = 0`, as R1CS with `A = B = C = I`. Value
`0` is the constant. -/
def app : FqCCS v1Modulus (2 ^ 1) (2 ^ 1) 3 where
  mats _ := [⟨0, 0, 1⟩, ⟨1, 1, 1⟩]
  terms := [(1, [0, 1]), (-1, [2])]

/-- The coefficients of the encoding of `v`, as the value after the constant. -/
def digitsOf (v : F) : List F :=
  List.ofFn (encodeC (N := 64) ![1, v] (1 : Fin (2 ^ 1)) : R).coeff

#guard thetaC (RqC.ofFn fun t => if t.val = 3 then 1 else 0 : R) == 27
#guard List.ofFn (decodeC (encodeC (N := 64) zs : Fin (2 ^ 2) → R)) == List.ofFn zs
#guard (List.finRange (2 ^ 2)).all fun i =>
  RqC.infNorm (encodeC (N := 64) zs i : R) ≤ 1
#guard [Fin.ofNat _ (v1Modulus / 2), Fin.ofNat _ (v1Modulus / 2 + 1)].all fun v =>
  (digitsOf v).getD 40 0 != 0 && ((digitsOf v).drop 41).all (· == 0)
#guard app.satC ![1, 1] && app.satC ![1, 0] && !app.satC ![1, 2]

end V1

/-! ## Axiom audit: targets and every library theorem of `Exec.CCS` -/

#audit_axioms ProtogaLattice.Tests.ExecCCS.satCIff
#audit_axioms ProtogaLattice.Tests.ExecCCS.encodeDecode
#audit_axioms ProtogaLattice.Tests.ExecCCS.publicStateIsSpec

-- Implementation.CCS.Computation.Field
#audit_axioms ProtogaLattice.Exec.toZ_list_sum
#audit_axioms ProtogaLattice.Exec.toZ_list_prod
#audit_axioms ProtogaLattice.Exec.FqCCS.degree_toSpec
#audit_axioms ProtogaLattice.Exec.FqCCS.toZ_foldr_cells
#audit_axioms ProtogaLattice.Exec.FqCCS.toZ_mulVecC
#audit_axioms ProtogaLattice.Exec.FqCCS.toZ_rowValC
#audit_axioms ProtogaLattice.Exec.FqCCS.satC_iff
#audit_axioms ProtogaLattice.Exec.toZ_thetaC
#audit_axioms ProtogaLattice.Exec.binEquiv_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.toZ_decodeC
#audit_axioms ProtogaLattice.Exec.encodeC_of_ne
#audit_axioms ProtogaLattice.Exec.toZ_thetaC_ofFn
#audit_axioms ProtogaLattice.Exec.infNorm_encodeC_le
#audit_axioms ProtogaLattice.Exec.decodeC_encodeC
#audit_axioms ProtogaLattice.Exec.FqCCS.pubAt_pubOf
#audit_axioms ProtogaLattice.Exec.FqCCS.append_inOf_outOf
#audit_axioms ProtogaLattice.Exec.FqCCS.pubSubst_pubVals
#audit_axioms ProtogaLattice.Exec.privCCS_eq_self
#audit_axioms ProtogaLattice.Exec.toSpec_privCCS
-- Implementation.CCS.Computation.Prover
#audit_axioms ProtogaLattice.Exec.cubeGet_mulVecVec
#audit_axioms ProtogaLattice.Exec.ofBase_eq_algebraMap
#audit_axioms ProtogaLattice.Exec.toMv_mulVecTab
#audit_axioms ProtogaLattice.Exec.combineC_eq
#audit_axioms ProtogaLattice.Exec.claimValC_eq
#audit_axioms ProtogaLattice.Exec.foldr_pubCells
#audit_axioms ProtogaLattice.Exec.pubValC_eq
#audit_axioms ProtogaLattice.Exec.toRq_foldr_cells

end ProtogaLattice.Tests.ExecCCS
