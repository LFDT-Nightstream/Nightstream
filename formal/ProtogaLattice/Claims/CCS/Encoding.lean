import ProtogaLattice.Spec.CCS.Encoding.Coeff

/-! # Encoding satisfying assignments -/

namespace ProtogaLattice.Claims.CCS

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m s κ t : ℕ}
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m) [Fact q.Prime]

/-- With enough ternary digits and the centered coefficient norm, every satisfying assignment
with the prescribed public columns and constant one has a committed opening of norm at most one. -/
theorem encode_satisfying {ℓn : ℕ} {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    (hq : q / 2 ≤ ∑ i ∈ range D, 3 ^ i) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓn ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    {z : (Fin ℓ₁ → Bool) → ZMod q}
    (hz : z (fun _ => false) = 1) (hx : ∀ c ∈ P, z c = x c) (hsat : cs.Sat z) :
    ∃ w, decodeCoeff cr pos w = z ∧ CCSFreshRelCoeff cr pos N A cs P x 1 (A *ᵥ w) w :=
  exists_ccsFreshCoeff cr pos hN hq A cs P x hz hx hsat

end ProtogaLattice.Claims.CCS
