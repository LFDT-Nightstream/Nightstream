import ProtogaLattice.Proofs.Folding.Range.Coeff
import ProtogaLattice.Foundations.Ring.Nega.Norm
import ProtogaLattice.Foundations.Ring.Nega.Twist

/-!
# DR-003's range proof over `ℤ_q[X]/(X^N + 1)`

Decision records: `paper/decisions/DR-003-range-proof-embedding.md` and
`paper/decisions/DR-022-field-ring.md`.

This file instantiates `Proofs.Folding.Range.Coeff` at the ring of `Math.Nega`:

* `negaCoeffRep`: the representative of degree below `N`, `AdjoinRoot.modByMonicHom`;
* `negaNorm_norm_le_iff`: the norm of `Foundations.Ring.Nega.Norm` is the largest centred coefficient of it;
* `negaCtTwist`: the constant-term identity of `Foundations.Ring.Nega.Twist`;
* a layout `idx : {0,1}^{ℓ₀} ≃ Fin M` with `N ≤ M`. At `N = 64` the coefficients fill the 64
  slots exactly, `ℓ₀ = 6`.

`ncNegaRangeProof` is then Definition 7's folding range proof for `Ξ_{f,n,b−1}` over this ring.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

/-- The identity of `X^N + 1` (`Foundations.Ring.Nega.Twist`). -/
noncomputable def negaCtTwist (E : Type*) [Field E] (N : ℕ) [NeZero N] : CtTwist E N where
  ct := negaCt N
  tw := negaTwist N
  ct_tw_mul c _ ha := ct_negaTwist_mul c ha

variable {q N : ℕ} [Fact q.Prime] [NeZero N]

/-- The representative of `x ∈ ℤ_q[X]/(X^N + 1)` of degree below `N`. -/
noncomputable def negaCoeffRep (q N : ℕ) [Fact q.Prime] [NeZero N] :
    CoeffRep q (NegaQ q N) N where
  rep := AdjoinRoot.modByMonicHom (Nega.monic (ZMod q) N)
  injective := (AdjoinRoot.mk_leftInverse (Nega.monic (ZMod q) N)).injective
  natDegree_lt := Nega.natDegree_modByMonicHom_lt
  ofCoeffs := (Nega.cf (ZMod q) N).symm
  coeff_rep_ofCoeffs c t := by rw [← Nega.cf_apply, LinearEquiv.apply_symm_apply]
  rep_one := (Polynomial.modByMonic_eq_self_iff (p := (1 : Polynomial (ZMod q)))
    (Nega.monic (ZMod q) N)).mpr (by
      rw [Polynomial.degree_one, Polynomial.degree_eq_natDegree (Nega.monic (ZMod q) N).ne_zero,
        Nega.natDegree_eq]
      exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne N))

theorem negaCoeffRep_coeff (x : NegaQ q N) (t : Fin N) :
    ((negaCoeffRep q N).rep x).coeff t = Nega.cf (ZMod q) N x t :=
  (Nega.cf_apply x t).symm

/-- The norm of `Foundations.Ring.Nega.Norm` is the largest centred coefficient of the representative. -/
theorem negaNorm_norm_le_iff (x : NegaQ q N) (B : ℕ) :
    (negaNorm q N).norm x ≤ B ↔ ∀ t : Fin N, cabs (((negaCoeffRep q N).rep x).coeff t) ≤ B := by
  rw [negaNorm_norm, negaInfNorm_le_iff]
  simp only [negaCoeffRep_coeff]

theorem negaNorm_norm_eq (x : NegaQ q N) :
    (negaNorm q N).norm x =
      univ.sup fun t : Fin N => cabs (((negaCoeffRep q N).rep x).coeff t) := by
  rw [negaNorm_norm, negaInfNorm, basisInfNorm]
  simp only [← Nega.cf_eq_repr, negaCoeffRep_coeff]

variable {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  {ℓ₀ ℓ₁ n' M : ℕ}

/-- DR-003's range proof over `ℤ_q[X]/(X^N + 1)` as Definition 7's folding range proof for
`Ξ_{f,n,b−1}`, with a layout of `M ≥ N` slots, for every `A`, `f`, `B_ext` and `ϱ`. -/
noncomputable def ncNegaRangeProof (hM : N ≤ M) {κ n : ℕ} {b : ℕ} (hb : 1 ≤ b)
    {S : Finset E} (hcard : 2 * b < S.card) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (A : Matrix (Fin κ) (Fin n') (NegaQ q N))
    (f : Fin n → MvPolynomial (Fin n') (NegaQ q N)) (Bext ϱ : ℕ) :
    FoldingRangeProof (negaNorm q N) A f (b - 1) Bext ϱ (ℓ₁ * ν + ν) ν (NCPath E (ℓ₀ + ℓ₁))
      (NCCoeffProver (NegaQ q N) E (ℓ₀ + ℓ₁) ν) :=
  ncCoeffRangeProof (negaCoeffRep q N) bE (negaCtTwist E N)
    (Nat.pos_of_ne_zero (NeZero.ne N)) hM negaNorm_norm_le_iff hb hcard idx pos A f Bext ϱ

end ProtogaLattice.Protocols
