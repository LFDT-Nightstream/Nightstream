import ProtogaLattice.Proofs.Folding.Range.Coeff

/-!
# The ring twist: a multiplier in `R ⊗ E` whose constant term is a coefficient functional

Decision records: `paper/decisions/DR-015-merged-sumcheck.md` and
`paper/decisions/DR-027-stacked-claims.md`, section 3 ("The ring twist").
Source: SuperNeo's Lemma 6 (`docs/SuperNeo.pdf.md`, lines 543–600), which `CtTwist`
(`Proofs.Folding.Range.Embed`) states in `E[X]`; here it is stated in `R` over `ℤ_q`.

Setting as in `Proofs.Folding.Range.Coeff`: a `ℤ_q`-algebra `R` with a coefficient representation
`cr : CoeffRep q R D`, and an extension `E` of `ℤ_q` with a basis `e_0, …, e_{ν−1}` (`bE`). An
element `y = ∑_a e_a y_a` of `R ⊗ E` is written by its coordinates `y : Fin ν → R`, and `ct(p)` is
the constant coefficient of `cr.rep p`.

* `RingTwist cr`: a twist `tw : ℤ_q^D → R` with `ct(tw(c) · p) = ∑_{t<D} c_t p_t` for every
  `p ∈ R`. v1's instance is `negaRingTwist` (`Implementation.Folding.Stack.Nega`).
* `ctR y = ∑_a ct(y_a) e_a ∈ E`, the constant coefficient of `liftECoeff y`.
* `twR C` is the multiplier `G_C = ∑_c e_c tw(coord_c ∘ C) ∈ R ⊗ E` of `C ∈ E^D`, and
  `mulCoord C y` is the product `G_C · y` in coordinates.
* `ctR_mulCoord`: `ct(G_C · y) = ∑_{t<D} C_t ŷ_t`, where `ŷ = liftECoeff y`.
  `ctR_sum_mulCoord` sums it over claims: `ct(∑_l G_{C_l} · Y_l) = ∑_l ∑_t C_{l,t} Ŷ_{l,t}`.
-/

namespace ProtogaLattice.Protocols

open Finset

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)

/-- SuperNeo's Lemma 6 in `R` over `ℤ_q`: a twist `tw(c) ∈ R` with `ct(tw(c) · p) = ∑_t c_t p_t`. -/
structure RingTwist where
  tw : (Fin D → ZMod q) → R
  ct_tw_mul : ∀ c p, (cr.rep (tw c * p)).coeff 0 = ∑ t, c t * (cr.rep p).coeff t

/-- The constant term `ct(y) = ∑_a ct(y_a) e_a ∈ E` of `y ∈ R ⊗ E`. -/
noncomputable def ctR (y : Fin ν → R) : E :=
  (liftECoeff cr bE y).coeff 0

variable {cr} (rt : RingTwist cr)

/-- Coordinate `c` of the multiplier `G_C = ∑_c e_c tw(coord_c ∘ C) ∈ R ⊗ E`. -/
noncomputable def twR (C : Fin D → E) (c : Fin ν) : R :=
  rt.tw fun t => bE.repr (C t) c

/-- Coordinate `a` of `G_C · y` for `y ∈ R ⊗ E`. -/
noncomputable def mulCoord (C : Fin D → E) (y : Fin ν → R) (a : Fin ν) : R :=
  ∑ c, ∑ b, algebraMap (ZMod q) R (bE.repr (bE c * bE b) a) * (twR bE rt C c * y b)

theorem ctR_mulCoord (C : Fin D → E) (y : Fin ν → R) :
    ctR cr bE (mulCoord bE rt C y) = ∑ t : Fin D, C t * (liftECoeff cr bE y).coeff t := by
  have h1 : ∀ a, (cr.rep (mulCoord bE rt C y a)).coeff 0 =
      ∑ c, ∑ b, bE.repr (bE c * bE b) a * ∑ t, bE.repr (C t) c * (cr.rep (y b)).coeff t :=
    fun a => by
      simp only [mulCoord, map_sum, cr.rep_algebraMap_mul, Polynomial.finsetSum_coeff,
        AddMonoidAlgebra.coeff_smul_apply, smul_eq_mul, twR, rt.ct_tw_mul]
  have h2 : ∀ c b, ∑ a, (bE.repr (bE c * bE b) a *
      ∑ t, bE.repr (C t) c * (cr.rep (y b)).coeff t) • bE a =
      ∑ t, (bE.repr (C t) c * (cr.rep (y b)).coeff t) • (bE c * bE b) := fun c b => by
    conv_rhs => rw [← sum_smul, ← bE.sum_repr (bE c * bE b), smul_sum]
    exact sum_congr rfl fun a _ => by rw [smul_smul, mul_comm]
  have h3 : ∀ t, C t = ∑ c, bE.repr (C t) c • bE c := fun t => (bE.sum_repr (C t)).symm
  simp only [ctR, coeff_liftECoeff, h1, sum_smul]
  calc _ = ∑ c, ∑ b, ∑ a, (bE.repr (bE c * bE b) a *
        ∑ t, bE.repr (C t) c * (cr.rep (y b)).coeff t) • bE a :=
        sum_comm.trans (sum_congr rfl fun c _ => sum_comm)
    _ = ∑ c, ∑ b, ∑ t, (bE.repr (C t) c * (cr.rep (y b)).coeff t) • (bE c * bE b) := by
        simp only [h2]
    _ = _ := by
        conv_rhs => enter [2, t]; rw [h3 t, sum_mul]; enter [2, c]; rw [mul_sum]
        conv_rhs => rw [sum_comm]; enter [2, c]; rw [sum_comm]
        exact sum_congr rfl fun c _ => sum_congr rfl fun b _ => sum_congr rfl fun t _ => by
          rw [smul_mul_smul_comm]

theorem ctR_sum_mulCoord {ι : Type*} (s : Finset ι) (C : ι → Fin D → E) (Y : ι → Fin ν → R) :
    ctR cr bE (∑ l ∈ s, mulCoord bE rt (C l) (Y l)) =
      ∑ l ∈ s, ∑ t : Fin D, C l t * (liftECoeff cr bE (Y l)).coeff t := by
  rw [← sum_congr rfl fun l _ => ctR_mulCoord bE rt (C l) (Y l)]
  simp only [ctR, coeff_liftECoeff, Finset.sum_apply (M := fun _ : Fin ν => R), map_sum,
    Polynomial.finsetSum_coeff, sum_smul]
  exact sum_comm

end ProtogaLattice.Protocols
